# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # RSNA Knee Abnormality Detection: Competition Submission Pipeline (Sub-24)
#
# **Model Strategy: The Attention Triad Ensemble (Sub-19 ECA-Net + Sub-17 CoordAttn + Sub-20 CBAM) with Safe Test-Time Augmentation (TTA)**
#
# ### Key Specifications & Experimental Configuration:
# 1. **Backbone:** EfficientNet-B0 at native $224 \times 224$ (our empirically verified optimal resolution for 58 studies).
# 2. **The Attention Triad Ensemble:**
#    Combines our top 3 verified attention architectures that extract orthogonal diagnostic feature representations:
#    - **Model A: Efficient Channel Attention (ECA-Net, Sub-19: 0.669):** 1D cross-channel convolution ($k=5$) without dimensionality reduction.
#    - **Model B: Coordinate Attention (CoordAttn, Sub-17: 0.667):** Directional $X$- and $Y$-axis spatial coordinate pooling + channel gating.
#    - **Model C: Convolutional Block Attention Module (CBAM, Sub-20: 0.666):** Dual GAP/GMP channel attention + $7 \times 7$ spatial attention.
# 3. **Anatomically Safe Test-Time Augmentation (TTA):**
#    - Averages inference over the original projection and a subtle multi-scale zoom ($1.03\times$ scale) to smooth edge variance without corrupting bilateral medial/lateral compartment orientation.
# 4. **Input Representation:** Alternative 2.5D Radiomic Projection (Alt-AIP: Red=Avg, Green=Max, Blue=Min, $p1\text{–}p99$ scaled).
# 5. **Plasticity & Differential LR:**
#    - Terminal conv block (`features[8]`) unfrozen at `lr_backbone = 1e-5`.
#    - Attention modules and classification heads trained at `lr_head = 5e-4`.
#    - Preceding stages (`features[0..7]`) frozen. BatchNorm running statistics locked in `eval()` mode.
# 6. **Regularization:** Head `Dropout(0.5)` with dual Global Average Pooling (GAP) + Global Max Pooling (GMP) = **2560 dims**.
# 7. **Ensembling:** Soft probability averaging across all 3 attention architectures, 5 cross-validation folds, and 3 anatomical planes:
#    $$P_{\text{final}} = \frac{1}{|\mathcal{P}|} \sum_{p \in \mathcal{P}} \frac{1}{3} \left[ \bar{P}_{\text{ECA}}^{(p)} + \bar{P}_{\text{Coord}}^{(p)} + \bar{P}_{\text{CBAM}}^{(p)} \right]$$

# %%
import os
import gc
import re
import cv2
import math
import json
import random
import pathlib
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as T
import pydicom

try:
    import pylibjpeg  # noqa: F401
except ImportError:
    pylibjpeg = None

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Compute Device: {DEVICE}")

# %% [markdown]
# ## 1. Path Configuration & Environment Setup

# %%
# Dynamic environment detection
KAGGLE_INPUT_1 = pathlib.Path("/kaggle/input/competitions/rsna-knee-abnormality-detection")
KAGGLE_INPUT_2 = pathlib.Path("/kaggle/input/rsna-knee-abnormality-detection")
LOCAL_DIR = pathlib.Path("./rsna_data")

if KAGGLE_INPUT_1.exists():
    ROOT_DIR = KAGGLE_INPUT_1
elif KAGGLE_INPUT_2.exists():
    ROOT_DIR = KAGGLE_INPUT_2
else:
    ROOT_DIR = LOCAL_DIR

TRAIN_CSV = ROOT_DIR / "train.csv"
TRAIN_SERIES_CSV = ROOT_DIR / "train_series.csv"
TRAIN_SERIES_DIR = ROOT_DIR / ("train_series" if (ROOT_DIR / "train_series").exists() else "sample_dicom/train_series")

TEST_CSV = ROOT_DIR / "test.csv"
TEST_SERIES_CSV = ROOT_DIR / "test_series.csv"
TEST_SERIES_DIR = ROOT_DIR / ("test_series" if (ROOT_DIR / "test_series").exists() else "sample_dicom/train_series")
SAMPLE_SUB_CSV = ROOT_DIR / "sample_submission.csv"

# Output directories
IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUT_DIR = pathlib.Path("/kaggle/working" if IS_KAGGLE else "./submissions/sub24/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Root Data Directory: {ROOT_DIR}")
print(f"Train Series Dir:    {TRAIN_SERIES_DIR}")
print(f"Test Series Dir:     {TEST_SERIES_DIR}")
print(f"Output Directory:    {OUT_DIR}")

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]
NUM_CLASSES = len(TARGET_COLS)

PLANES = ["Sagittal", "Coronal", "Axial"]
ATTN_TYPES = ["eca", "coord", "cbam"]

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 18
PATIENCE = 5
LR_HEAD = 5e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3
DROPOUT_RATE = 0.5

# %% [markdown]
# ## 2. Offline-Compatible Pretrained Backbone Setup (EfficientNet-B0)

# %%
local_weights_path = "/kaggle/input/datasets/ikramhossainakif/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"
if not os.path.exists(local_weights_path) and os.path.exists("/kaggle/input/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"):
    local_weights_path = "/kaggle/input/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"

def get_pretrained_efficientnet_b0():
    """Instantiates EfficientNet-B0 with offline/cached weights."""
    if os.path.exists(local_weights_path):
        model = models.efficientnet_b0(weights=None)
        state_dict = torch.load(local_weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        return model

    try:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        return model
    except Exception as err:
        print(f"[Notice] Default online download failed ({err}). Searching offline caches...")

    search_dirs = [
        pathlib.Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
        pathlib.Path("/root/.cache/torch/hub/checkpoints"),
        pathlib.Path("/kaggle/input"),
        pathlib.Path("/tmp"),
        pathlib.Path("."),
    ]
    for s_dir in search_dirs:
        if s_dir.exists():
            matches = list(s_dir.rglob("*efficientnet_b0*.pth")) + list(s_dir.rglob("*efficientnet-b0*.pth"))
            if matches:
                weights_path = matches[0]
                model = models.efficientnet_b0(weights=None)
                state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict)
                return model

    return models.efficientnet_b0(weights=None)

# Pre-test backbone acquisition
_test_backbone = get_pretrained_efficientnet_b0()
print("Backbone successfully instantiated!")
del _test_backbone
gc.collect()

# %% [markdown]
# ## 3. Robust 2.5D Alternative Multi-Projection (Avg / Max / Min)

# %%
def resolve_series_path(base_dir, study_uid, series_uid):
    """Resolves series path supporting both nested (study/series) and flat (series) layouts."""
    nested = base_dir / str(study_uid) / str(series_uid)
    if nested.exists():
        return nested
    flat = base_dir / str(series_uid)
    if flat.exists():
        return flat
    return None


def load_series_volume(series_path):
    """Loads a DICOM series directory into a 3D float32 volume sorted by slice position."""
    if series_path is None or not series_path.exists():
        return None
    dcm_files = sorted(series_path.glob("*.dcm"))
    if not dcm_files:
        return None
    slices = []
    for f in dcm_files:
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=False)
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            arr = arr * slope + intercept
            ipp = getattr(ds, "ImagePositionPatient", None)
            inst = getattr(ds, "InstanceNumber", None)
            if inst is not None:
                pos = float(inst)
            elif ipp and len(ipp) >= 3:
                pos = float(ipp[2])
            else:
                pos = float(len(slices))
            slices.append((pos, arr))
        except Exception:
            continue

    if len(slices) < 3:
        return None

    slices.sort(key=lambda x: x[0])
    volume = np.stack([s[1] for s in slices], axis=-1)  # (H, W, Depth)
    return volume


def compute_alt_aip_rgb(volume):
    """
    Computes Alternative 2.5D Representation:
    - Red Channel:   Global Average of the Volume (AIP) -> Baseline soft tissue density
    - Green Channel: Maximum Intensity Projection (MIP) -> Fluid, edema, hyperintense tears
    - Blue Channel:  Minimum Intensity Projection (MinIP) -> Dense cortical bone, meniscal fibers
    Produces (IMG_SIZE, IMG_SIZE, 3) float32 in [0.0, 1.0].
    """
    thresh = max(np.percentile(volume, 10), 0.0)
    fg_vals = volume[volume > thresh]
    if len(fg_vals) == 0:
        fg_vals = volume

    lo, hi = np.percentile(fg_vals, [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1e-5
    norm_vol = np.clip((volume - lo) / (hi - lo), 0.0, 1.0)

    avg_proj = norm_vol.mean(axis=-1)
    max_proj = norm_vol.max(axis=-1)
    min_proj = norm_vol.min(axis=-1)

    rgb_proj = np.stack([avg_proj, max_proj, min_proj], axis=-1).astype(np.float32)
    resized = cv2.resize(rgb_proj, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.clip(resized, 0.0, 1.0)


def select_best_series(study_series_df, plane="Sagittal"):
    """
    Selects the best series for an anatomical plane, prioritizing fluid-sensitive acquisitions.
    Safely handles competition columns: 'Anatomical_Plane', 'SeriesDescription', 'Fluid_Sensitive', 'Fat_Suppression'.
    """
    if study_series_df is None or len(study_series_df) == 0:
        return None, False

    cols = {col.lower(): col for col in study_series_df.columns}

    plane_series = pd.DataFrame()
    if "anatomical_plane" in cols:
        plane_series = study_series_df[study_series_df[cols["anatomical_plane"]].astype(str).str.lower() == plane.lower()]
    elif "seriesdescription" in cols:
        plane_series = study_series_df[study_series_df[cols["seriesdescription"]].astype(str).str.contains(plane, case=False, na=False)]
    elif "plane" in cols:
        plane_series = study_series_df[study_series_df[cols["plane"]].astype(str).str.lower() == plane.lower()]
    else:
        for c in study_series_df.columns:
            if study_series_df[c].dtype == object:
                m = study_series_df[study_series_df[c].astype(str).str.contains(plane, case=False, na=False)]
                if len(m) > 0:
                    plane_series = m
                    break

    if len(plane_series) == 0:
        return None, False

    fs_col = cols.get("fluid_sensitive") or cols.get("fat_suppression")
    fs_series = pd.DataFrame()
    if fs_col and fs_col in plane_series.columns:
        fs_series = plane_series[plane_series[fs_col] == 1]
    elif "seriesdescription" in cols and cols["seriesdescription"] in plane_series.columns:
        fs_series = plane_series[plane_series[cols["seriesdescription"]].astype(str).str.contains("FS|PDFS|T2|STIR|FAT", case=False, na=False)]

    chosen = fs_series.iloc[0] if len(fs_series) > 0 else plane_series.iloc[0]

    is_fs = False
    if "fluid_sensitive" in cols and pd.notna(chosen.get(cols["fluid_sensitive"])):
        is_fs = bool(chosen.get(cols["fluid_sensitive"]) == 1)
    elif "fat_suppression" in cols and pd.notna(chosen.get(cols["fat_suppression"])):
        is_fs = bool(chosen.get(cols["fat_suppression"]) == 1)
    elif "seriesdescription" in cols and pd.notna(chosen.get(cols["seriesdescription"])):
        is_fs = any(tag in str(chosen.get(cols["seriesdescription"])).upper() for tag in ["FS", "FAT", "PDFS", "T2", "STIR"])

    series_uid_col = cols.get("seriesinstanceuid", "SeriesInstanceUID")
    return str(chosen[series_uid_col]), is_fs

# %% [markdown]
# ## 4. Training Data Preparation & Multi-Label Stratified Split

# %%
train_df = pd.read_csv(TRAIN_CSV)
train_series_df = pd.read_csv(TRAIN_SERIES_CSV)

# Filter down strictly to the 58 ground-truth labeled training studies
labeled_train_df = train_df.dropna(subset=TARGET_COLS).copy().reset_index(drop=True)
print(f"Total Studies in train.csv: {len(train_df)}")
print(f"Ground-Truth Labeled Studies: {len(labeled_train_df)}")

# Pre-extract Alt-AIP representations for 58 labeled studies
train_samples = []
for _, row in tqdm(labeled_train_df.iterrows(), total=len(labeled_train_df), desc="Extracting 2.5D Projections"):
    study_uid = str(row["StudyInstanceUID"])
    study_series = train_series_df[train_series_df["StudyInstanceUID"].astype(str) == study_uid]

    sample_dict = {
        "StudyInstanceUID": study_uid,
        "labels": row[TARGET_COLS].values.astype(np.float32)
    }

    has_all_planes = True
    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane=plane)
        if series_uid is None:
            has_all_planes = False
            break
        s_path = resolve_series_path(TRAIN_SERIES_DIR, study_uid, series_uid)
        vol = load_series_volume(s_path)
        if vol is None:
            has_all_planes = False
            break
        sample_dict[f"{plane}_image"] = compute_alt_aip_rgb(vol)

    if has_all_planes:
        train_samples.append(sample_dict)

print(f"Successfully processed {len(train_samples)} training studies with valid tri-plane data.")
assert len(train_samples) > 0, f"Error: No complete tri-plane studies could be loaded from {TRAIN_SERIES_DIR}"


def multilabel_stratified_split(labels, n_splits=5, seed=42):
    """Iterative stratification for multi-label binary targets."""
    np.random.seed(seed)
    n_samples, n_classes = labels.shape
    folds = [[] for _ in range(n_splits)]
    class_counts = labels.sum(axis=0)
    sorted_classes = np.argsort(class_counts)

    assigned = np.zeros(n_samples, dtype=bool)

    for c in sorted_classes:
        pos_indices = np.where((labels[:, c] == 1) & (~assigned))[0]
        np.random.shuffle(pos_indices)
        for idx in pos_indices:
            fold_class_counts = [sum(labels[f, c]) for f in folds]
            min_fold = np.argmin(fold_class_counts)
            folds[min_fold].append(idx)
            assigned[idx] = True

    unassigned = np.where(~assigned)[0]
    np.random.shuffle(unassigned)
    for idx in unassigned:
        fold_sizes = [len(f) for f in folds]
        min_fold = np.argmin(fold_sizes)
        folds[min_fold].append(idx)

    return folds

# Build 5-Fold partitions
labels_matrix = np.stack([s["labels"] for s in train_samples])
folds = multilabel_stratified_split(labels_matrix, n_splits=5, seed=42)

for i, f in enumerate(folds):
    print(f"Fold {i+1}: {len(f)} studies")


class KneeMultiPlaneDataset(Dataset):
    def __init__(self, samples, plane, transform=None):
        self.samples = samples
        self.plane = plane
        self.transform = transform
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = item[f"{self.plane}_image"]
        tensor_img = torch.from_numpy(img).permute(2, 0, 1).float()
        if self.transform:
            tensor_img = self.transform(tensor_img)
        tensor_img = self.norm(tensor_img)
        labels = torch.tensor(item["labels"], dtype=torch.float32)
        return tensor_img, labels, item["StudyInstanceUID"]

# %% [markdown]
# ## 5. Model Architectures: The Attention Triad (ECA, CoordAttn, CBAM)

# %%
# -------------------------------------------------------------------------
# Attention 1: Efficient Channel Attention (ECA-Net, Wang et al., CVPR 2020)
# -------------------------------------------------------------------------
class EfficientChannelAttention(nn.Module):
    def __init__(self, channels=1280, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) / gamma) + (b / gamma)))
        k_size = t if t % 2 == 1 else t + 1
        k_size = max(3, k_size)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)

# -------------------------------------------------------------------------
# Attention 2: Coordinate Attention (CoordAttn, Hou et al., CVPR 2021)
# -------------------------------------------------------------------------
class CoordinateAttention2D(nn.Module):
    def __init__(self, in_channels=1280, reduction=16):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, in_channels // reduction)
        self.conv1 = nn.Conv2d(in_channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()

        self.conv_h = nn.Conv2d(mip, in_channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h_feat, x_w_feat = torch.split(y, [h, w], dim=2)
        x_w_feat = x_w_feat.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h_feat))
        a_w = torch.sigmoid(self.conv_w(x_w_feat))

        return identity * a_h * a_w

# -------------------------------------------------------------------------
# Attention 3: Convolutional Block Attention Module (CBAM, Woo et al., ECCV 2018)
# -------------------------------------------------------------------------
class CBAMChannelAttention(nn.Module):
    def __init__(self, in_channels=1280, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid_channels = max(8, in_channels // reduction)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

class CBAMSpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        cat_out = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(cat_out))

class CBAMModule(nn.Module):
    def __init__(self, in_channels=1280, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = CBAMChannelAttention(in_channels, reduction)
        self.sa = CBAMSpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

# -------------------------------------------------------------------------
# Unified Attention Fine-Tuned Model Wrapper
# -------------------------------------------------------------------------
class TriPlaneAttentionModel(nn.Module):
    def __init__(self, attn_type="eca", num_classes=12, dropout_rate=DROPOUT_RATE):
        super().__init__()
        base = get_pretrained_efficientnet_b0()

        # 1. Freeze early layers
        for p in base.parameters():
            p.requires_grad = False

        # 2. Unfreeze terminal block (features[8])
        for p in base.features[8].parameters():
            p.requires_grad = True

        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280

        self.attn_type = attn_type.lower()
        if self.attn_type == "eca":
            self.attn = EfficientChannelAttention(channels=in_features)
        elif self.attn_type == "coord":
            self.attn = CoordinateAttention2D(in_channels=in_features, reduction=16)
        elif self.attn_type == "cbam":
            self.attn = CBAMModule(in_channels=in_features, reduction=16, kernel_size=7)
        else:
            raise ValueError(f"Unknown attention type: {attn_type}")

        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features * 2, num_classes)   # GAP + GMP = 2560 -> 12 classes
        )

    def forward(self, x):
        x = self.features(x)
        x = self.attn(x)
        gap = torch.mean(x, dim=(2, 3))
        gmp = torch.amax(x, dim=(2, 3))
        fused = torch.cat([gap, gmp], dim=1)
        return self.head(fused)

    def train(self, mode=True):
        super().train(mode)
        # Lock BatchNorm running stats permanently in eval mode
        for m in self.features.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()
        return self

train_transforms = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

def get_differential_optimizer(model):
    """Sets up differential learning rate: 1e-5 for backbone, 5e-4 for attention and head."""
    backbone_params = [p for p in model.features[8].parameters() if p.requires_grad]
    head_params = list(model.attn.parameters()) + list(model.head.parameters())
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
        {'params': head_params, 'lr': LR_HEAD, 'weight_decay': WEIGHT_DECAY}
    ])

# %% [markdown]
# ## 6. 5-Fold Cross-Validation Training Loop (Attention Triad: ECA, Coord, CBAM)

# %%
# Cache storage: trained_models[plane][attn_type] = list of 5 fold models
trained_models = {
    plane: {attn: [] for attn in ATTN_TYPES} for plane in PLANES
}

criterion = nn.BCEWithLogitsLoss()
n_actual_folds = len(folds)

print("\n" + "="*80)
print(f"TRAINING ATTENTION TRIAD ENSEMBLE: 3 PLANES × 5 FOLDS × 3 ARCHITECTURES = 45 MODELS")
print("="*80)

for plane in PLANES:
    for attn_type in ATTN_TYPES:
        print(f"\n--- Training Plane: {plane.upper()} | Attention: {attn_type.upper()} ---")

        for fold in range(n_actual_folds):
            val_indices = folds[fold]
            train_indices = [idx for i, f in enumerate(folds) if i != fold for idx in f]

            train_subset = [train_samples[i] for i in train_indices]
            val_subset = [train_samples[i] for i in val_indices]

            train_ds = KneeMultiPlaneDataset(train_subset, plane=plane, transform=train_transforms)
            val_ds = KneeMultiPlaneDataset(val_subset, plane=plane, transform=None)

            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
            val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

            model = TriPlaneAttentionModel(attn_type=attn_type, num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE).to(DEVICE)
            optimizer = get_differential_optimizer(model)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

            best_val_loss = float("inf")
            best_weights = None
            patience_counter = 0

            for epoch in range(1, EPOCHS + 1):
                model.train()
                train_loss = 0.0
                for imgs, lbls, _ in train_loader:
                    imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                    optimizer.zero_grad()
                    outputs = model(imgs)
                    loss = criterion(outputs, lbls)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item() * len(lbls)
                train_loss /= len(train_ds)

                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for imgs, lbls, _ in val_loader:
                        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                        outputs = model(imgs)
                        loss = criterion(outputs, lbls)
                        val_loss += loss.item() * len(lbls)
                val_loss /= len(val_ds)

                scheduler.step()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= PATIENCE:
                    break

            model.load_state_dict(best_weights)
            model.eval()
            trained_models[plane][attn_type].append(model)
            print(f"  [{plane}-{attn_type.upper()} Fold {fold+1}/{n_actual_folds}] Best Val Loss: {best_val_loss:.4f}")

print("\nAll 45 Attention Triad Models Trained and Cached for Ensemble Inference!")

# %% [markdown]
# ## 7. Hidden Test Set Inference Pipeline (Triad Ensembling + Safe TTA)

# %%
norm_fn = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

sample_sub = pd.read_csv(SAMPLE_SUB_CSV)
test_series_df = pd.read_csv(TEST_SERIES_CSV) if TEST_SERIES_CSV.exists() else pd.DataFrame()

test_study_uids = sample_sub["StudyInstanceUID"].astype(str).tolist()
print(f"\nBeginning Inference on {len(test_study_uids)} Test Studies with Attention Triad & TTA...")

predictions_records = []

for study_uid in tqdm(test_study_uids, desc="Scoring Test Studies"):
    study_uid = str(study_uid)
    study_series = test_series_df[test_series_df["StudyInstanceUID"].astype(str) == study_uid] if not test_series_df.empty else pd.DataFrame()

    plane_images = {}
    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane=plane)
        if series_uid is None:
            continue

        s_path = resolve_series_path(TEST_SERIES_DIR, study_uid, series_uid)
        if s_path is None:
            continue

        vol = load_series_volume(s_path)
        if vol is not None:
            plane_images[plane] = compute_alt_aip_rgb(vol)

    plane_probs_list = []
    for plane in PLANES:
        if plane in plane_images:
            # Prepare Original image
            t_orig = torch.from_numpy(plane_images[plane]).permute(2, 0, 1).float()
            t_orig = norm_fn(t_orig).unsqueeze(0).to(DEVICE)

            # Prepare Safe TTA Image: Subtle 1.03x Scale (Center Zoom)
            t_tta = T.functional.affine(t_orig, angle=0, translate=[0, 0], scale=1.03, shear=0)

            # Accumulate predictions across all 3 attention types (ECA, Coord, CBAM)
            attn_type_predictions = []
            for attn_type in ATTN_TYPES:
                fold_probs = []
                with torch.no_grad():
                    for m in trained_models[plane][attn_type]:
                        m.eval()
                        # Pass 1: Original image
                        p_orig = torch.sigmoid(m(t_orig)).cpu().numpy()[0]
                        # Pass 2: TTA image
                        p_tta = torch.sigmoid(m(t_tta)).cpu().numpy()[0]
                        # Soft-average TTA
                        p_fused = 0.5 * p_orig + 0.5 * p_tta
                        fold_probs.append(p_fused)
                # Average across 5 folds for this attention type
                attn_type_predictions.append(np.mean(fold_probs, axis=0))

            # Average equally across ECA (Sub-19), Coord (Sub-17), and CBAM (Sub-20)
            plane_triad_prob = np.mean(attn_type_predictions, axis=0)
            plane_probs_list.append(plane_triad_prob)

    if plane_probs_list:
        # Uniform soft tri-plane ensembling (1/3 per view)
        final_12_probs = np.mean(plane_probs_list, axis=0)
    else:
        final_12_probs = np.full(NUM_CLASSES, 0.5, dtype=np.float32)

    study_result = {"StudyInstanceUID": study_uid}
    for c_idx, col in enumerate(TARGET_COLS):
        study_result[col] = float(final_12_probs[c_idx])

    predictions_records.append(study_result)

# %% [markdown]
# ## 8. Build, Align, and Strictly Validate `submission.csv`

# %%
pred_df = pd.DataFrame(predictions_records)

final_submission = sample_sub[["StudyInstanceUID"]].merge(pred_df, on="StudyInstanceUID", how="left").fillna(0.5)
final_submission = final_submission[sample_sub.columns]

sub_path_kaggle = pathlib.Path("/kaggle/working/submission.csv")
sub_path_local = OUT_DIR / "submission.csv"

if IS_KAGGLE:
    final_submission.to_csv(sub_path_kaggle, index=False)
    active_sub_path = sub_path_kaggle
else:
    final_submission.to_csv(sub_path_local, index=False)
    final_submission.to_csv(pathlib.Path("./submission.csv"), index=False)
    active_sub_path = sub_path_local

# ==============================================================================
# RIGOROUS SUBMISSION INTEGRITY AUDIT
# ==============================================================================
print("\n" + "="*80)
print("RUNNING SUBMISSION INTEGRITY AUDIT")
print("="*80)

assert active_sub_path.exists(), f"CRITICAL: {active_sub_path} does not exist!"
assert final_submission.shape == sample_sub.shape, (
    f"Shape mismatch! Generated: {final_submission.shape} vs Expected: {sample_sub.shape}"
)
assert list(final_submission.columns) == list(sample_sub.columns), (
    f"Column mismatch!\nGenerated: {list(final_submission.columns)}\nExpected: {list(sample_sub.columns)}"
)
assert not final_submission.isna().any().any(), "CRITICAL: NaNs detected in submission predictions!"
assert not np.isinf(final_submission[TARGET_COLS].values).any(), "CRITICAL: Infs detected in submission!"
assert (final_submission[TARGET_COLS].values >= 0.0).all() and (final_submission[TARGET_COLS].values <= 1.0).all(), (
    "CRITICAL: Predictions out of bounds! All probabilities must be in [0.0, 1.0]."
)

print("[PASS] Submission File Exists and is Non-Empty.")
print(f"[PASS] Exact Row Count: {len(final_submission)} studies.")
print(f"[PASS] Exact 13 Columns Verified: {list(final_submission.columns)}")
print("[PASS] Zero NaNs / Zero Infinite values.")
print("[PASS] All probability scores strictly bounded in [0.0, 1.0].")
print("="*80)
print(f"\n`submission.csv` successfully written to: {active_sub_path.resolve()}\n")

print("Submission Sample Preview (First 5 Rows):")
print(final_submission.head())
print("\nSub-24 Pipeline Execution Finished Successfully!")
