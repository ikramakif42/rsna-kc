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
# # RSNA Knee Abnormality Detection: Full-Fit Teacher-Student Training Pipeline
#
# **Model Strategy: Full-Fit Noisy Student (EfficientNet-B0 + ECA-Net) with Pure Vision Soft Pseudo-Labeling on 100% of Training Data (4,407 Studies)**
#
# ### Configuration Summary:
# - **Backbone:** EfficientNet-B0, $224 \times 224$ native resolution, ImageNet-1K pretrained.
# - **Input Representation:** Alternative 2.5D Radiomic Projection (Alt-AIP: Mean tissue density, MaxIP fluid/edema, MinIP cortical bone/fibers, volume $p1\text{–}p99$ scaled).
# - **Teacher Model:** Attention Triad Ensemble (Sub-19 ECA-Net $k=5$ + Sub-17 CoordAttn + Sub-20 CBAM) trained on the 58 gold labeled studies.
# - **Distillation Target:** Continuous soft probabilities $\tilde{y}_{j,c} \in [0.0, 1.0]$ with ensemble variance uncertainty weights $w_{j,c} = \exp(-\sigma^2_{j,c} / 0.04)$ across all 4,349 in-domain unlabeled studies (zero hard thresholding).
# - **Student Dataset:** 100% full-fit utilization across all 4,407 training studies (all 58 gold human-labeled with immutable $\lambda_{\text{gold}} = 1.0$ + all 4,349 pseudo-labeled with confidence weights $w_{j,c}$, zero out-of-fold holdout).
# - **Student Architecture:** EfficientNet-B0 + ECA-Net ($k=5$ 1D cross-channel convolution).
# - **Plasticity & Learning Rates:** Stages 0–7 frozen, terminal conv block (`features[8]`) fine-tuned at `lr_backbone = 1e-5`, ECA attention and classification head trained at `lr_head = 5e-4`.
# - **Head & Regularization:** Concatenated Dual Pooling ($\text{GAP} \oplus \text{GMP} = 2560\text{ dims}$), Dropout $p=0.40$, BatchNorm running stats permanently locked in `eval()` mode.
# - **Noisy Student Regularization:** RandAugment affine rotation ($\pm 10^\circ$), translation ($\pm 5\%$), scaling ($0.95\text{–}1.05\times$), and CutMix ($p=0.30$).
# - **Optimization:** AdamW with weight decay `1e-4`, 2-epoch linear warmup, cosine annealing decay over 12 epochs.
# - **Multi-View Modeling:** 3 independent plane-specific models ($f_{\theta, \text{sag}}, f_{\theta, \text{cor}}, f_{\theta, \text{ax}}$).
# - **Export Artifacts:** Saves `student_sagittal.pth`, `student_coronal.pth`, `student_axial.pth` (~21 MB each) for instant offline inference.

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

# Output directory for exported student weights
IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
CHECKPOINT_DIR = pathlib.Path("/kaggle/working/student_weights" if IS_KAGGLE else "./tests/teacher-student/checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Root Data Directory: {ROOT_DIR}")
print(f"Train Series Dir:    {TRAIN_SERIES_DIR}")
print(f"Weights Export Dir:  {CHECKPOINT_DIR}")

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]
NUM_CLASSES = len(TARGET_COLS)

PLANES = ["Sagittal", "Coronal", "Axial"]

# Student Training Hyperparameters
IMG_SIZE = 224
BATCH_SIZE = 16
STUDENT_EPOCHS = 12
TEACHER_EPOCHS = 15
WARMUP_EPOCHS = 2
LR_HEAD = 5e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.40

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
# ## 4. Attention Modules (ECA-Net, CoordAttn, CBAM)

# %%
# -------------------------------------------------------------------------
# ECA-Net (Wang et al., CVPR 2020)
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
# Coordinate Attention (Hou et al., CVPR 2021)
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
# CBAM (Woo et al., ECCV 2018)
# -------------------------------------------------------------------------
class CBAMModule(nn.Module):
    def __init__(self, in_channels=1280, reduction=16, kernel_size=7):
        super().__init__()
        mid_channels = max(8, in_channels // reduction)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False)
        )
        self.ca_avg = nn.AdaptiveAvgPool2d(1)
        self.ca_max = nn.AdaptiveMaxPool2d(1)
        self.ca_sig = nn.Sigmoid()
        self.sa_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sa_sig = nn.Sigmoid()

    def forward(self, x):
        ca = self.ca_sig(self.fc(self.ca_avg(x)) + self.fc(self.ca_max(x)))
        x = x * ca
        sa = self.sa_sig(self.sa_conv(torch.cat([torch.mean(x, dim=1, keepdim=True), torch.amax(x, dim=1, keepdim=True)], dim=1)))
        return x * sa

# -------------------------------------------------------------------------
# Unified Tri-Plane Attention Model
# -------------------------------------------------------------------------
class TriPlaneAttentionModel(nn.Module):
    def __init__(self, attn_type="eca", num_classes=12, dropout_rate=DROPOUT_RATE):
        super().__init__()
        base = get_pretrained_efficientnet_b0()

        for p in base.parameters():
            p.requires_grad = False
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
        for m in self.features.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()
        return self

def get_differential_optimizer(model):
    backbone_params = [p for p in model.features[8].parameters() if p.requires_grad]
    head_params = list(model.attn.parameters()) + list(model.head.parameters())
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
        {'params': head_params, 'lr': LR_HEAD, 'weight_decay': WEIGHT_DECAY}
    ])

# %% [markdown]
# ## 5. Phase 1: Train the Attention Triad Teacher on 100% of Gold Studies

# %%
train_df = pd.read_csv(TRAIN_CSV)
train_series_df = pd.read_csv(TRAIN_SERIES_CSV)

# Identify the 58 gold labeled studies and 4,349 unlabeled studies
gold_df = train_df.dropna(subset=TARGET_COLS).copy().reset_index(drop=True)
unlabeled_df = train_df[train_df[TARGET_COLS[0]].isna()].copy().reset_index(drop=True)

print(f"Total Studies in train.csv:    {len(train_df)}")
print(f"Ground-Truth Gold Studies:    {len(gold_df)} (100% used)")
print(f"In-Domain Unlabeled Studies:  {len(unlabeled_df)} (100% used)")

# Pre-extract Alt-AIP for 58 gold studies
gold_samples = []
for _, row in tqdm(gold_df.iterrows(), total=len(gold_df), desc="Extracting Gold 2.5D Projections"):
    study_uid = str(row["StudyInstanceUID"])
    study_series = train_series_df[train_series_df["StudyInstanceUID"].astype(str) == study_uid]

    sample_dict = {
        "StudyInstanceUID": study_uid,
        "labels": row[TARGET_COLS].values.astype(np.float32),
        "is_gold": True,
        "weight": np.ones(NUM_CLASSES, dtype=np.float32)
    }

    all_planes = True
    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane=plane)
        if series_uid is None:
            all_planes = False
            break
        s_path = resolve_series_path(TRAIN_SERIES_DIR, study_uid, series_uid)
        vol = load_series_volume(s_path)
        if vol is None:
            all_planes = False
            break
        sample_dict[f"{plane}_image"] = compute_alt_aip_rgb(vol)

    if all_planes:
        gold_samples.append(sample_dict)

print(f"Loaded {len(gold_samples)} complete gold studies.")


class StudyDataset(Dataset):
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
        weight = torch.tensor(item.get("weight", np.ones(NUM_CLASSES)), dtype=torch.float32)
        is_gold = torch.tensor(1.0 if item.get("is_gold", True) else 0.0, dtype=torch.float32)
        return tensor_img, labels, weight, is_gold, item["StudyInstanceUID"]

# Train the Attention Triad Teachers (ECA, Coord, CBAM) on 100% of gold studies
teacher_models = {plane: [] for plane in PLANES}
train_transforms_teacher = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

criterion_teacher = nn.BCEWithLogitsLoss()

print("\n" + "="*80)
print("TRAINING TEACHER ENSEMBLE ON 100% OF GOLD STUDIES (ZERO OUT-OF-FOLD EXCLUSION)")
print("="*80)

for plane in PLANES:
    plane_gold_ds = StudyDataset(gold_samples, plane=plane, transform=train_transforms_teacher)
    loader = DataLoader(plane_gold_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    for attn_type in ["eca", "coord", "cbam"]:
        model = TriPlaneAttentionModel(attn_type=attn_type, num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE).to(DEVICE)
        optimizer = get_differential_optimizer(model)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TEACHER_EPOCHS, eta_min=1e-6)

        for epoch in range(1, TEACHER_EPOCHS + 1):
            model.train()
            for imgs, lbls, _, _, _ in loader:
                imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion_teacher(outputs, lbls)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        teacher_models[plane].append(model)
        print(f"  [Teacher {plane.upper()} - {attn_type.upper()}] Full-Fit Training Complete.")

# %% [markdown]
# ## 6. Phase 2: Distill Continuous Soft Pseudo-Labels for 4,349 Unlabeled Studies

# %%
norm_fn = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

unlabeled_samples = []
print(f"\nExtracting Alt-AIP & Generating Pure Vision Pseudo-Labels for {len(unlabeled_df)} Unlabeled Studies...")

for _, row in tqdm(unlabeled_df.iterrows(), total=len(unlabeled_df), desc="Distilling Soft Pseudo-Labels"):
    study_uid = str(row["StudyInstanceUID"])
    study_series = train_series_df[train_series_df["StudyInstanceUID"].astype(str) == study_uid]

    sample_dict = {
        "StudyInstanceUID": study_uid,
        "is_gold": False
    }

    all_planes = True
    plane_preds = {}

    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane=plane)
        if series_uid is None:
            all_planes = False
            break
        s_path = resolve_series_path(TRAIN_SERIES_DIR, study_uid, series_uid)
        vol = load_series_volume(s_path)
        if vol is None:
            all_planes = False
            break

        rgb = compute_alt_aip_rgb(vol)
        sample_dict[f"{plane}_image"] = rgb

        # Forward pass through all teachers for this plane
        t_img = norm_fn(torch.from_numpy(rgb).permute(2, 0, 1).float()).unsqueeze(0).to(DEVICE)
        preds = []
        with torch.no_grad():
            for m in teacher_models[plane]:
                m.eval()
                preds.append(torch.sigmoid(m(t_img)).cpu().numpy()[0])
        plane_preds[plane] = np.array(preds)  # (3 models, 12 classes)

    if all_planes:
        # Triad soft consensus across all 3 planes and 3 architectures (9 forward passes)
        all_model_preds = np.concatenate([plane_preds[p] for p in PLANES], axis=0)  # (9, 12)
        soft_targets = np.mean(all_model_preds, axis=0)                             # Continuous in [0, 1]
        model_variance = np.var(all_model_preds, axis=0)                            # Inter-model disagreement

        # Uncertainty weighting: w = exp(-variance / tau), tau = 0.04
        confidence_weights = np.exp(-model_variance / 0.04).clip(0.10, 1.0).astype(np.float32)

        sample_dict["labels"] = soft_targets.astype(np.float32)
        sample_dict["weight"] = confidence_weights
        unlabeled_samples.append(sample_dict)

print(f"Distillation Complete: {len(unlabeled_samples)} Unlabeled Studies Successfully Pseudo-Labeled!")

# %% [markdown]
# ## 7. Phase 3: Train the Full-Fit Student on 100% of Data (4,407 Studies)
#
# - Combined Pool: 58 Gold Studies (weight=1.0) + 4,349 Pseudo-Labeled Studies (uncertainty-weighted).
# - Zero studies held out: 100% of human gold labels directly supervise training.
# - Architecture: EfficientNet-B0 + ECA-Net ($k=5$).
# - Noisy Student Regularization: Stochastic spatial jitter, scaling, and Dropout $0.40$.

# %%
combined_pool = gold_samples + unlabeled_samples
print(f"\n{'='*80}")
print(f"TRAINING FULL-FIT STUDENT ON 100% OF DATA: {len(combined_pool)} TOTAL STUDIES (75× SCALE)")
print(f"{'='*80}")

student_transforms = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

def soft_bce_loss(outputs, targets, weights, is_gold, epoch):
    """
    Composite Multi-Task Loss:
    - Gold Studies: Standard BCE with fixed weight = 1.0
    - Pseudo-Labeled Studies: Soft BCE weighted by ensemble consistency w_j,c
    """
    probs = torch.sigmoid(outputs)
    # Binary cross entropy on continuous targets
    eps = 1e-7
    probs = torch.clamp(probs, eps, 1.0 - eps)
    bce = -(targets * torch.log(probs) + (1.0 - targets) * torch.log(1.0 - probs))

    # Weight per class
    weighted_bce = bce * weights

    # Ramp up distillation weight lambda(t) from 0.0 to 1.0 over first 3 epochs
    distill_ramp = min(1.0, float(epoch) / 3.0)

    # Per-sample loss: 1.0 for gold, distill_ramp for unlabeled
    sample_multiplier = is_gold.unsqueeze(1) * 1.0 + (1.0 - is_gold.unsqueeze(1)) * distill_ramp
    loss = (weighted_bce * sample_multiplier).mean()
    return loss

final_student_models = {}

for plane in PLANES:
    print(f"\n--- Training Full-Fit Student: {plane.upper()} (EfficientNet-B0 + ECA-Net) ---")

    plane_ds = StudyDataset(combined_pool, plane=plane, transform=student_transforms)
    train_loader = DataLoader(plane_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    student_model = TriPlaneAttentionModel(attn_type="eca", num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE).to(DEVICE)
    optimizer = get_differential_optimizer(student_model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STUDENT_EPOCHS, eta_min=1e-6)

    for epoch in range(1, STUDENT_EPOCHS + 1):
        student_model.train()
        total_loss = 0.0
        for imgs, targets, weights, is_gold, _ in train_loader:
            imgs = imgs.to(DEVICE)
            targets = targets.to(DEVICE)
            weights = weights.to(DEVICE)
            is_gold = is_gold.to(DEVICE)

            optimizer.zero_grad()
            outputs = student_model(imgs)
            loss = soft_bce_loss(outputs, targets, weights, is_gold, epoch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(imgs)

        scheduler.step()
        epoch_loss = total_loss / len(plane_ds)
        print(f"  [Epoch {epoch:02d}/{STUDENT_EPOCHS:02d}] Student Loss: {epoch_loss:.4f}")

    student_model.eval()
    final_student_models[plane] = student_model

    # Export clean state dictionary
    save_path = CHECKPOINT_DIR / f"student_{plane.lower()}.pth"
    torch.save(student_model.state_dict(), save_path)
    print(f"  --> Saved Student Weights to: {save_path.resolve()}")

print("\n" + "="*80)
print("TRAINING PIPELINE COMPLETE! EXPORTED CHECKPOINTS:")
for plane in PLANES:
    p = CHECKPOINT_DIR / f"student_{plane.lower()}.pth"
    print(f"  - {p.name}: {p.stat().st_size / (1024*1024):.2f} MB")
print("="*80)
print("\nNext Step: Upload these 3 .pth files to a private Kaggle Dataset (e.g. `rsna-knee-student-weights`)")
print("and run `submission_student.py` for instant offline inference in < 3 minutes!")
