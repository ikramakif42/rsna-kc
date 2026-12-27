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
# # RSNA Knee Abnormality Detection: Competition Submission Pipeline (Sub-18)
#
# **Model Strategy: End-to-End Tri-Plane Architecture with Cross-Plane Gated Attention Fusion**
#
# ### Key Specifications & Experimental Configuration:
# 1. **Backbone:** EfficientNet-B0 (pretrained on ImageNet-1k).
# 2. **Attention Mechanism:** **Pathology-Conditioned Cross-Plane Gated Attention Fusion**.
#    - Replaces naive uniform view averaging ($\frac{1}{3} \text{Sag} + \frac{1}{3} \text{Cor} + \frac{1}{3} \text{Ax}$) with learned, disease-dependent gating weights across the 3 anatomical planes.
#    - Allows the network to learn clinical view authority (e.g. upweighting Sagittal for ACL/Meniscus tears, Coronal for MCL/OA, Axial for PF OA/Effusion).
#    - Includes dynamic availability masking so missing views in test studies are gracefully handled via masked softmax.
# 3. **Input Resolution:** `IMG_SIZE = 224` (Native EfficientNet-B0 resolution).
# 4. **Batch Size & Optimization:** `BATCH_SIZE = 4`, `GRAD_ACCUM_STEPS = 2` (Effective batch size = 8), `EPOCHS = 18`, `PATIENCE = 5`.
# 5. **Plasticity & Differential LR:**
#    - Terminal convolutional block (`features[8]`) unfrozen at `lr = 1e-5`.
#    - Multi-view classification heads and cross-plane gating network trained at `lr = 5e-4`.
#    - AdamW optimizer with weight decay `1e-4` and cosine learning rate schedule with warmup.
# 6. **Regularization:** Head `Dropout(0.5)` with dual Global Average Pooling (GAP) + Global Max Pooling (GMP).
# 7. **Representation:** Alternative 2.5D Radiomic Projection (Alt-AIP: Red=Avg, Green=Max, Blue=Min, $p1\text{–}p99$ scaled).
# 8. **Ensembling:** 5-fold cross-validated ensemble of joint tri-plane gated fusion networks.

# %%
import os
import gc
import re
import cv2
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
OUT_DIR = pathlib.Path("/kaggle/working" if IS_KAGGLE else "./submissions/sub18/outputs")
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

IMG_SIZE = 224
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 2  # Effective batch size = 8
EPOCHS = 18
PATIENCE = 5
LR_HEAD = 5e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3
DROPOUT_RATE = 0.5

# %% [markdown]
# ## 2. Offline-Compatible Pretrained Backbone Setup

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
        print(f"[Success] Loaded offline weights from: {local_weights_path}")
        return model

    try:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        print("[Success] Loaded weights from torchvision default/cache.")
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
                print(f"[Success] Found offline weights at: {weights_path}")
                model = models.efficientnet_b0(weights=None)
                state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict)
                return model

    print("[Notice] Initializing EfficientNet-B0 with default random weights.")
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

    avg_proj = norm_vol.mean(axis=-1)       # Red: Mean tissue density
    max_proj = norm_vol.max(axis=-1)        # Green: Fluid, edema, hyperintense tears
    min_proj = norm_vol.min(axis=-1)        # Blue: Dense cortical bone, meniscal fibers

    rgb = np.stack([avg_proj, max_proj, min_proj], axis=-1)
    rgb_resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    rgb_resized = np.clip(rgb_resized, 0.0, 1.0).astype(np.float32)
    return rgb_resized


def select_best_series(study_series_df, plane="Sagittal"):
    """
    Selects the best series for an anatomical plane, prioritizing fluid-sensitive acquisitions.
    Safely handles competition columns: 'Anatomical_Plane', 'Fluid_Sensitive', 'Fat_Suppression'.
    """
    if study_series_df is None or len(study_series_df) == 0:
        return None, False

    if "Anatomical_Plane" in study_series_df.columns:
        plane_series = study_series_df[study_series_df["Anatomical_Plane"].astype(str).str.lower() == plane.lower()]
    elif "SeriesDescription" in study_series_df.columns:
        plane_series = study_series_df[study_series_df["SeriesDescription"].astype(str).str.contains(plane, case=False, na=False)]
    else:
        return None, False

    if len(plane_series) == 0:
        return None, False

    fs_series = pd.DataFrame()
    if "Fluid_Sensitive" in plane_series.columns:
        fs_series = plane_series[plane_series["Fluid_Sensitive"] == 1]
    elif "Fat_Suppression" in plane_series.columns:
        fs_series = plane_series[plane_series["Fat_Suppression"] == 1]
    elif "SeriesDescription" in plane_series.columns:
        fs_series = plane_series[plane_series["SeriesDescription"].astype(str).str.contains("FS|PDFS|T2|STIR|FAT", case=False, na=False)]

    chosen = fs_series.iloc[0] if len(fs_series) > 0 else plane_series.iloc[0]

    is_fs = False
    if "Fluid_Sensitive" in chosen and pd.notna(chosen["Fluid_Sensitive"]):
        is_fs = bool(chosen["Fluid_Sensitive"] == 1)
    elif "Fat_Suppression" in chosen and pd.notna(chosen["Fat_Suppression"]):
        is_fs = bool(chosen["Fat_Suppression"] == 1)
    elif "SeriesDescription" in chosen and pd.notna(chosen["SeriesDescription"]):
        is_fs = any(tag in str(chosen["SeriesDescription"]).upper() for tag in ["FS", "FAT", "PDFS", "T2", "STIR"])

    return str(chosen["SeriesInstanceUID"]), is_fs

# %% [markdown]
# ## 4. Multi-Label Stratification & Synchronized Tri-Plane Dataset

# %%
def multilabel_stratified_split(labels, n_splits=5, seed=42):
    """Stratifies multi-label binary targets evenly across n folds."""
    np.random.seed(seed)
    n_samples, n_labels = labels.shape
    n_splits = min(n_splits, n_samples)
    if n_splits < 2:
        return [np.arange(n_samples), np.arange(n_samples)]
    fold_indices = [[] for _ in range(n_splits)]
    fold_label_counts = np.zeros((n_splits, n_labels))

    label_frequencies = labels.sum(axis=0)
    sample_scores = labels @ (1.0 / (label_frequencies + 1e-5))
    sorted_sample_indices = np.argsort(-sample_scores)

    for idx in sorted_sample_indices:
        sample_labels = labels[idx]
        scores = []
        for f in range(n_splits):
            count_sum = np.sum(fold_label_counts[f] * sample_labels)
            size_penalty = len(fold_indices[f]) / (n_samples / n_splits)
            scores.append(count_sum + size_penalty)
        best_fold = int(np.argmin(scores))
        fold_indices[best_fold].append(idx)
        fold_label_counts[best_fold] += sample_labels

    return [np.array(f) for f in fold_indices]


class TriPlaneDataset(Dataset):
    """Supplies synchronized Sagittal, Coronal, and Axial 2.5D images for each study."""
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        imgs = {}
        for plane in ["sagittal", "coronal", "axial"]:
            arr = item[f"{plane}_image"]
            t = torch.from_numpy(arr).permute(2, 0, 1).float()
            if self.transform:
                t = self.transform(t)
            imgs[plane] = self.norm(t)
        labels = torch.tensor(item["labels"], dtype=torch.float32)
        return imgs["sagittal"], imgs["coronal"], imgs["axial"], labels, item["StudyInstanceUID"]

# %% [markdown]
# ## 5. Model Architecture: Joint Tri-Plane Gated Attention Fusion
#
# **Cross-Plane Gated Attention** replaces uniform unweighted averaging with a learned gating
# network that predicts pathology-specific view authority across the 3 planes.

# %%
class TriPlaneGatedAttentionModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE):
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
        self.fused_dim = in_features * 2              # GAP + GMP = 2560

        # View-specific classification heads (2560 -> 12)
        self.plane_heads = nn.ModuleDict({
            'sagittal': nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(self.fused_dim, num_classes)),
            'coronal': nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(self.fused_dim, num_classes)),
            'axial': nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(self.fused_dim, num_classes))
        })

        # Cross-plane gating network: predicts (12 classes, 3 planes) attention matrix
        self.gate_fc = nn.Sequential(
            nn.Linear(self.fused_dim * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes * 3)
        )

    def extract_view_embedding(self, x):
        feat = self.features(x)
        gap = torch.mean(feat, dim=(2, 3))
        gmp = torch.amax(feat, dim=(2, 3))
        return torch.cat([gap, gmp], dim=1)

    def forward(self, x_sag, x_cor, x_ax, available_mask=None):
        b = x_sag.shape[0]

        # 1. Extract pooled representation for each anatomical view
        emb_sag = self.extract_view_embedding(x_sag)
        emb_cor = self.extract_view_embedding(x_cor)
        emb_ax  = self.extract_view_embedding(x_ax)

        # 2. View-specific class logit predictions: each (B, 12)
        logits_sag = self.plane_heads['sagittal'](emb_sag)
        logits_cor = self.plane_heads['coronal'](emb_cor)
        logits_ax  = self.plane_heads['axial'](emb_ax)
        plane_logits = torch.stack([logits_sag, logits_cor, logits_ax], dim=-1)  # (B, 12, 3)

        # 3. Predict gating attention matrix conditioned on tri-plane features: (B, 12, 3)
        tri_emb = torch.cat([emb_sag, emb_cor, emb_ax], dim=1)  # (B, 2560 * 3)
        raw_gates = self.gate_fc(tri_emb).view(b, NUM_CLASSES, 3)

        # 4. Mask missing views if present
        if available_mask is not None:
            mask = available_mask.unsqueeze(1).expand(-1, NUM_CLASSES, -1)
            raw_gates = raw_gates.masked_fill(~mask.bool(), -1e9)

        gate_weights = F.softmax(raw_gates, dim=-1)  # (B, 12, 3)

        # 5. Fused pathology logits
        fused_logits = (plane_logits * gate_weights).sum(dim=-1)  # (B, 12)
        return fused_logits, gate_weights

    def train(self, mode=True):
        super().train(mode)
        for m in self.features.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()
        return self

train_transforms = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

def get_differential_optimizer(model):
    """Sets up differential learning rate: 1e-5 for backbone, 5e-4 for heads and gate."""
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = list(model.plane_heads.parameters()) + list(model.gate_fc.parameters())
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
        {'params': head_params, 'lr': LR_HEAD, 'weight_decay': WEIGHT_DECAY}
    ])

# %% [markdown]
# ## 6. Training Phase: 5-Fold Cross-Plane Gated Attention Ensemble

# %%
def train_one_epoch(model, dataloader, criterion, optimizer, device, grad_accum_steps=GRAD_ACCUM_STEPS):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    for step, (x_sag, x_cor, x_ax, labels, _) in enumerate(dataloader):
        x_sag, x_cor, x_ax, labels = x_sag.to(device), x_cor.to(device), x_ax.to(device), labels.to(device)
        logits, _ = model(x_sag, x_cor, x_ax)
        loss = criterion(logits, labels)
        loss_scaled = loss / grad_accum_steps
        loss_scaled.backward()
        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(dataloader):
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss.item() * x_sag.size(0)
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets, all_logits, all_probs = [], [], []
    for x_sag, x_cor, x_ax, labels, _ in dataloader:
        x_sag, x_cor, x_ax, labels = x_sag.to(device), x_cor.to(device), x_ax.to(device), labels.to(device)
        logits, _ = model(x_sag, x_cor, x_ax)
        loss = criterion(logits, labels)
        total_loss += loss.item() * x_sag.size(0)
        probs = torch.sigmoid(logits)
        all_logits.append(logits.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_targets.append(labels.cpu().numpy())
    return total_loss / len(dataloader.dataset), np.vstack(all_targets), np.vstack(all_logits), np.vstack(all_probs)

# Pre-load labeled training studies
train_df = pd.read_csv(TRAIN_CSV)
series_df = pd.read_csv(TRAIN_SERIES_CSV)
labeled_train_df = train_df.dropna(subset=TARGET_COLS).copy().reset_index(drop=True)
print(f"Loaded {len(labeled_train_df)} ground-truth labeled training studies.")

gold_samples = []
for _, row in tqdm(labeled_train_df.iterrows(), total=len(labeled_train_df), desc="Loading Tri-Plane Gold Studies (Alt-AIP)"):
    study_uid = str(row["StudyInstanceUID"])
    study_series = series_df[series_df["StudyInstanceUID"].astype(str) == study_uid]
    sample = {
        "StudyInstanceUID": study_uid,
        "labels": row[TARGET_COLS].values.astype(np.float32)
    }

    all_planes_ok = True
    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane=plane)
        if series_uid is None:
            all_planes_ok = False
            break

        s_dir = resolve_series_path(TRAIN_SERIES_DIR, study_uid, series_uid)
        if s_dir is None:
            all_planes_ok = False
            break

        vol = load_series_volume(s_dir)
        if vol is None:
            all_planes_ok = False
            break

        rgb_img = compute_alt_aip_rgb(vol)
        sample[f"{plane.lower()}_image"] = rgb_img

    if all_planes_ok:
        gold_samples.append(sample)

print(f"Successfully processed {len(gold_samples)} complete tri-plane gold studies with Alt-AIP (Avg/Max/Min).")
assert len(gold_samples) > 0, f"Error: No complete tri-plane studies could be loaded from {TRAIN_SERIES_DIR}"

all_labels = np.array([s["labels"] for s in gold_samples])
cv_fold_indices = multilabel_stratified_split(all_labels, n_splits=5, seed=42)
n_actual_folds = len(cv_fold_indices)

trained_fold_models = []

def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(max(1, WARMUP_EPOCHS))
    progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
    return max(1e-3, 0.5 * (1.0 + np.cos(np.pi * progress)))

print("\n" + "="*80)
print(f"TRAINING 5-FOLD JOINT TRI-PLANE GATED ATTENTION MODELS")
print("="*80)

for fold in range(n_actual_folds):
    print(f"\n--- Training Fold {fold+1}/{n_actual_folds} ---")
    val_idx = cv_fold_indices[fold]
    train_idx = np.concatenate([cv_fold_indices[f] for f in range(n_actual_folds) if f != fold])

    train_samples = [gold_samples[i] for i in train_idx]
    val_samples = [gold_samples[i] for i in val_idx]

    train_ds = TriPlaneDataset(train_samples, transform=train_transforms)
    val_ds = TriPlaneDataset(val_samples, transform=None)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TriPlaneGatedAttentionModel(num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = get_differential_optimizer(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, grad_accum_steps=GRAD_ACCUM_STEPS)
        val_loss, _, _, _ = evaluate_model(model, val_loader, criterion, DEVICE)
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
    trained_fold_models.append(model)
    print(f"  [Fold {fold+1}/{n_actual_folds}] Completed. Best Val Loss: {best_val_loss:.4f}")

print("\nAll 5 Fine-Tuned Tri-Plane Gated Attention Models Trained and Cached for Inference!")

# %% [markdown]
# ## 7. Hidden Test Set Inference Pipeline (Dynamic Gated Fusion)

# %%
norm_fn = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

sample_sub = pd.read_csv(SAMPLE_SUB_CSV)
test_series_df = pd.read_csv(TEST_SERIES_CSV) if TEST_SERIES_CSV.exists() else pd.DataFrame()

test_study_uids = sample_sub["StudyInstanceUID"].astype(str).tolist()
print(f"\nBeginning Inference on {len(test_study_uids)} Test Studies...")

predictions_records = []

for study_uid in tqdm(test_study_uids, desc="Scoring Test Studies"):
    study_uid = str(study_uid)
    study_series = test_series_df[test_series_df["StudyInstanceUID"].astype(str) == study_uid] if not test_series_df.empty else pd.DataFrame()

    plane_tensors = {}
    available_mask = []
    for plane in ["Sagittal", "Coronal", "Axial"]:
        series_uid, is_fs = select_best_series(study_series, plane=plane)
        vol = None
        if series_uid is not None:
            s_path = resolve_series_path(TEST_SERIES_DIR, study_uid, series_uid)
            if s_path is not None:
                vol = load_series_volume(s_path)
        if vol is not None:
            rgb_arr = compute_alt_aip_rgb(vol)
            t = torch.from_numpy(rgb_arr).permute(2, 0, 1).float()
            plane_tensors[plane.lower()] = norm_fn(t).unsqueeze(0).to(DEVICE)
            available_mask.append(True)
        else:
            plane_tensors[plane.lower()] = torch.zeros((1, 3, IMG_SIZE, IMG_SIZE), device=DEVICE)
            available_mask.append(False)

    mask_tensor = torch.tensor([available_mask], device=DEVICE)  # (1, 3)

    if any(available_mask):
        fold_probs = []
        with torch.no_grad():
            for m in trained_fold_models:
                m.eval()
                logits, gates = m(plane_tensors["sagittal"], plane_tensors["coronal"], plane_tensors["axial"], available_mask=mask_tensor)
                probs = torch.sigmoid(logits).cpu().numpy()[0]
                fold_probs.append(probs)
        final_12_probs = np.mean(fold_probs, axis=0)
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

# Left-join onto sample_submission to guarantee exact row order and column names
final_submission = sample_sub[["StudyInstanceUID"]].merge(pred_df, on="StudyInstanceUID", how="left").fillna(0.5)

# Ensure column order matches sample_submission exactly
final_submission = final_submission[sample_sub.columns]

# Write submission file to /kaggle/working and local paths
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
print("\nSub-18 Pipeline Execution Finished Successfully!")
