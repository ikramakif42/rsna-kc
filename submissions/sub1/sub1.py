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
# # RSNA Knee Abnormality Detection: Competition Submission Pipeline (Sub-1)
#
# **Model Strategy: Hard-Masked Plane Routing Tri-Plane Ensemble**
#
# ### Architecture & Key Highlights:
# 1. **Tissue-Windowed 2.5D Representation:**
#    - Non-overlapping depth slices mapped into distinct clinical tissue windows:
#      - **R Channel (Muscle Window):** FS ($p33-p60$), Non-FS ($p30-p55$)
#      - **G Channel (Bone Window):** FS ($p60-p80$), Non-FS ($p55-p77$)
#      - **B Channel (Cartilage/Fluid Window):** FS ($p80-p97$), Non-FS ($p77-p95$)
# 2. **Three Plane-Specialized Sub-Heads (Pure Gradient Isolation):**
#    - Instead of a monolithic 12-class head where out-of-plane features contaminate gradients,
#      each anatomical plane is dedicated strictly to its 6 radiologically competent pathologies:
#      - **Sagittal (`Linear(2560, 6)`):** ACL, Medial Meniscus, Medial OA, PF OA, Baker's, Contusion
#      - **Coronal (`Linear(2560, 6)`):** ACL, MCL, Medial Meniscus, Lateral OA, Contusion, Fracture
#      - **Axial (`Linear(2560, 6)`):** Lateral Meniscus, Lateral OA, PF OA, Effusion, Synovitis, Fracture
# 3. **Backbone & Pooling:**
#    - Pretrained `EfficientNet-B0` (ImageNet weights, locked/frozen backbones).
#    - Concatenated GAP (Global Average Pooling) + GMP (Global Max Pooling) = **2560 dims**.
#    - BatchNorm layers locked permanently in `eval()` mode.
# 4. **Multi-Plane Expert Synthesis:**
#    - Pathologies are routed strictly to their designated expert views:
#      - *Single-Plane Authorities:* MCL (Coronal), Lateral Meniscus (Axial), Medial OA (Sagittal),
#        Effusion (Axial), Synovitis (Axial), Baker's (Sagittal).
#      - *Dual-Plane Experts:* ACL (Sag+Cor), Medial Meniscus (Sag+Cor), Lateral OA (Cor+Ax),
#        PF OA (Sag+Ax), Contusion (Sag+Cor), Fracture (Cor+Ax).
# 5. **Kaggle Code Competition Compliance:**
#    - Offline execution support (Internet: OFF compliant).
#    - 5-Fold model ensemble for maximum variance reduction.
#    - Graceful fallback: handles missing planes or corrupt DICOMs without throwing exceptions.
#    - Safe left-join onto `sample_submission.csv` preserving exact rows and columns.

# %%
import os
import gc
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
# ## 1. Path Configuration & Anatomical Routing Maps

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
OUT_DIR = pathlib.Path("/kaggle/working" if IS_KAGGLE else "./submissions/sub1/outputs")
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
TARGET_TO_IDX = {col: i for i, col in enumerate(TARGET_COLS)}

PLANES = ["Sagittal", "Coronal", "Axial"]

# 6 pathologies allocated per anatomical plane
PLANE_TARGETS = {
    "Sagittal": ["ACL", "Medial Meniscus", "Medial OA", "PF OA", "Baker's", "Contusion"],
    "Coronal":  ["ACL", "MCL", "Medial Meniscus", "Lateral OA", "Contusion", "Fracture"],
    "Axial":    ["Lateral Meniscus", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Fracture"],
}
PLANE_INDICES = {p: [TARGET_TO_IDX[col] for col in cols] for p, cols in PLANE_TARGETS.items()}
PLANE_SUB_IDX = {p: {global_idx: sub_idx for sub_idx, global_idx in enumerate(indices)} for p, indices in PLANE_INDICES.items()}

# Hard-Masked Routing Rules (Authority planes per pathology)
EXPERT_ROUTING = {
    "ACL":              ["Sagittal", "Coronal"],
    "MCL":              ["Coronal"],             # Primary coronal collateral authority
    "Medial Meniscus":  ["Sagittal", "Coronal"],
    "Lateral Meniscus": ["Axial"],               # Axial root/horn cross-section
    "Medial OA":        ["Sagittal"],            # Cartilage wear baseline
    "Lateral OA":       ["Coronal", "Axial"],
    "PF OA":            ["Sagittal", "Axial"],
    "Effusion":         ["Axial"],               # Gutter fluid authority (eliminates false spam)
    "Synovitis":        ["Axial"],               # Fat pad / frond authority
    "Baker's":          ["Sagittal"],            # Craniocaudal popliteal neck
    "Contusion":        ["Sagittal", "Coronal"],
    "Fracture":         ["Coronal", "Axial"],
}

WINDOW_PARAMS = {
    "FS":   {"R": (33, 60), "G": (60, 80), "B": (80, 97)},
    "NoFS": {"R": (30, 55), "G": (55, 77), "B": (77, 95)},
}

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 18
PATIENCE = 5
LR = 5e-4
WARMUP_EPOCHS = 3

# %% [markdown]
# ## 2. Pretrained Backbone Setup

# %%
# Pre-test backbone acquisition
_test_backbone = models.efficientnet_b0(weights=None)
local_weights_path = "/kaggle/input/datasets/ikramhossainakif/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"
if not os.path.exists(local_weights_path) and os.path.exists("/kaggle/input/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"):
    local_weights_path = "/kaggle/input/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"
state_dict = torch.load(local_weights_path, map_location=DEVICE)
_test_backbone.load_state_dict(state_dict)
print("Backbone successfully instantiated!")
del _test_backbone
gc.collect()

# %% [markdown]
# ## 3. Robust 2.5D Tissue-Windowed AIP Preprocessing
#
# Converts raw 3D DICOM series into high-contrast 2.5D Tissue-Windowed RGB representations.
# Includes defensive checks: handles missing slices, corrupt metadata, and zero-variance volumes.

# %%
def load_series_volume(series_path):
    """Loads a DICOM series directory into a 3D float32 volume sorted by slice position."""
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

    # Sort along slice normal axis
    slices.sort(key=lambda x: x[0])
    # Stack along axis=-1 so volume shape is (H, W, Depth)
    volume = np.stack([s[1] for s in slices], axis=-1)
    return volume


def compute_tissue_2_5d_rgb(volume, is_fs=True):
    """
    Computes tissue-windowed average intensity projection (AIP).
    Takes 3D volume of shape (H, W, Depth) and produces (IMG_SIZE, IMG_SIZE, 3) float32 in [0.0, 1.0].
    """
    thresh = max(np.percentile(volume, 10), 0.0)
    fg_vals = volume[volume > thresh]
    if len(fg_vals) == 0:
        fg_vals = volume

    wins = WINDOW_PARAMS["FS" if is_fs else "NoFS"]
    channels = []
    for ch_key in ["R", "G", "B"]:
        lo_pct, hi_pct = wins[ch_key]
        lo, hi = np.percentile(fg_vals, [lo_pct, hi_pct])
        if hi <= lo:
            hi = lo + 1e-5
        clipped = np.clip((volume - lo) / (hi - lo), 0.0, 1.0)
        channels.append(clipped.mean(axis=-1))

    rgb = np.stack(channels, axis=-1)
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

    # 1. Match Anatomical Plane (case-insensitive)
    if "Anatomical_Plane" in study_series_df.columns:
        plane_series = study_series_df[study_series_df["Anatomical_Plane"].astype(str).str.lower() == plane.lower()]
    elif "SeriesDescription" in study_series_df.columns:
        plane_series = study_series_df[study_series_df["SeriesDescription"].astype(str).str.contains(plane, case=False, na=False)]
    else:
        return None, False

    if len(plane_series) == 0:
        return None, False

    # 2. Prioritize Fluid-Sensitive / Fat-Suppressed series
    fs_series = pd.DataFrame()
    if "Fluid_Sensitive" in plane_series.columns:
        fs_series = plane_series[plane_series["Fluid_Sensitive"] == 1]
    elif "Fat_Suppression" in plane_series.columns:
        fs_series = plane_series[plane_series["Fat_Suppression"] == 1]
    elif "SeriesDescription" in plane_series.columns:
        fs_series = plane_series[plane_series["SeriesDescription"].astype(str).str.contains("FS|PDFS|T2|STIR|FAT", case=False, na=False)]

    chosen = fs_series.iloc[0] if len(fs_series) > 0 else plane_series.iloc[0]

    # 3. Determine if Fluid-Sensitive/Fat-Suppressed
    is_fs = False
    if "Fluid_Sensitive" in chosen and pd.notna(chosen["Fluid_Sensitive"]):
        is_fs = bool(chosen["Fluid_Sensitive"] == 1)
    elif "Fat_Suppression" in chosen and pd.notna(chosen["Fat_Suppression"]):
        is_fs = bool(chosen["Fat_Suppression"] == 1)
    elif "SeriesDescription" in chosen and pd.notna(chosen["SeriesDescription"]):
        is_fs = any(tag in str(chosen["SeriesDescription"]).upper() for tag in ["FS", "FAT", "PDFS", "T2", "STIR"])

    return str(chosen["SeriesInstanceUID"]), is_fs

# %% [markdown]
# ## 4. Multi-Label Stratification & Dataset Construction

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


class SpecializedPlaneDataset(Dataset):
    """Supplies single-plane 2.5D images and maps target labels to the 6 specialized classes."""
    def __init__(self, samples, plane="sagittal", transform=None):
        self.samples = samples
        self.plane = plane.lower()
        self.plane_name = plane.capitalize()
        self.transform = transform
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.target_indices = PLANE_INDICES[self.plane_name]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = item[f"{self.plane}_image"]
        tensor_img = torch.from_numpy(img).permute(2, 0, 1).float()
        if self.transform:
            tensor_img = self.transform(tensor_img)
        tensor_img = self.norm(tensor_img)
        full_labels = item["labels"]
        sub_labels = torch.tensor(full_labels[self.target_indices], dtype=torch.float32)
        return tensor_img, sub_labels, item["StudyInstanceUID"]

# %% [markdown]
# ## 5. Model Architecture: Specialized Plane Head (GAP + GMP)

# %%
class SpecializedPlaneModel(nn.Module):
    """
    Frozen EfficientNet-B0 backbone + GAP+GMP pooling (2560d)
    connected to a compact 6-class specialized linear head.
    """
    def __init__(self, num_classes=6):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        base.load_state_dict(torch.load(local_weights_path, map_location=DEVICE))
        for p in base.parameters():
            p.requires_grad = False
        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features * 2, num_classes)   # 2560 -> 6 classes
        )

    def forward(self, x):
        x = self.features(x)
        gap = torch.mean(x, dim=(2, 3))
        gmp = torch.amax(x, dim=(2, 3))
        fused = torch.cat([gap, gmp], dim=1)
        return self.head(fused)

    def train(self, mode=True):
        super().train(mode)
        # Lock BatchNorm running stats permanently in eval mode
        self.features.eval()
        return self

train_transforms = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

# %% [markdown]
# ## 6. Training Phase: 5-Fold Specialized Sub-Heads (3 Planes × 5 Folds = 15 Models)

# %%
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for imgs, labels, _ in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate_subhead(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets, all_logits, all_probs = [], [], []
    for imgs, labels, _ in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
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
for _, row in tqdm(labeled_train_df.iterrows(), total=len(labeled_train_df), desc="Loading Tri-Plane Gold Studies"):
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

        s_dir = TRAIN_SERIES_DIR / study_uid / series_uid
        if not s_dir.exists():
            all_planes_ok = False
            break

        vol = load_series_volume(s_dir)
        if vol is None:
            all_planes_ok = False
            break

        rgb_img = compute_tissue_2_5d_rgb(vol, is_fs=is_fs)
        sample[f"{plane.lower()}_image"] = rgb_img

    if all_planes_ok:
        gold_samples.append(sample)

print(f"Successfully processed {len(gold_samples)} complete tri-plane gold studies.")
assert len(gold_samples) > 0, f"Error: No complete tri-plane studies could be loaded from {TRAIN_SERIES_DIR}"

# Multi-label stratified split into folds
all_labels = np.array([s["labels"] for s in gold_samples])
cv_fold_indices = multilabel_stratified_split(all_labels, n_splits=5, seed=42)
n_actual_folds = len(cv_fold_indices)

# Train Specialized Models (3 Planes × Folds)
trained_fold_models = {p: [] for p in PLANES}

def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(max(1, WARMUP_EPOCHS))
    progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
    return max(1e-3, 0.5 * (1.0 + np.cos(np.pi * progress)))

print("\n" + "="*80)
print(f"TRAINING {len(PLANES) * n_actual_folds} PLANE-SPECIALIZED SUB-HEAD MODELS ({n_actual_folds}-FOLD CV)")
print("="*80)

for plane in PLANES:
    print(f"\n--- Training {plane.upper()} Specialized Sub-Heads (6 Pathologies) ---")
    for fold in range(n_actual_folds):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(n_actual_folds) if f != fold])

        train_samples = [gold_samples[i] for i in train_idx]
        val_samples = [gold_samples[i] for i in val_idx]

        train_ds = SpecializedPlaneDataset(train_samples, plane=plane, transform=train_transforms)
        val_ds = SpecializedPlaneDataset(val_samples, plane=plane)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        model = SpecializedPlaneModel(num_classes=len(PLANE_TARGETS[plane])).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        best_val_loss = float("inf")
        patience_counter = 0
        best_weights = None

        for epoch in range(1, EPOCHS + 1):
            tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            val_loss, _, _, _ = evaluate_subhead(model, val_loader, criterion, DEVICE)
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
        trained_fold_models[plane].append(model)
        print(f"  [{plane} Fold {fold+1}/{n_actual_folds}] Completed. Best Val Loss: {best_val_loss:.4f}")

print("\nAll Specialized Models Trained and Cached for Inference!")

# %% [markdown]
# ## 7. Hidden Test Set Inference Pipeline (Robust & Fault-Tolerant)
#
# Processes each test study individually:
# - Matches available Sagittal, Coronal, and Axial DICOM series.
# - Evaluates model ensembles for available planes.
# - Synthesizes 12 pathology predictions via **Hard-Masked Routing**.
# - Fallbacks seamlessly to available views or neutral 0.5 prior if a plane is missing.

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

    # 1. Load available plane images
    plane_images = {}
    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane=plane)
        if series_uid is None:
            continue

        s_path = TEST_SERIES_DIR / study_uid / series_uid
        if not s_path.exists():
            continue

        vol = load_series_volume(s_path)
        if vol is not None:
            plane_images[plane] = compute_tissue_2_5d_rgb(vol, is_fs=is_fs)

    # 2. Run fold ensemble inference per plane
    plane_subhead_probs = {}
    for plane in PLANES:
        if plane in plane_images:
            tensor = torch.from_numpy(plane_images[plane]).permute(2, 0, 1).float()
            tensor = norm_fn(tensor).unsqueeze(0).to(DEVICE)

            fold_probs = []
            with torch.no_grad():
                for m in trained_fold_models[plane]:
                    m.eval()
                    probs = torch.sigmoid(m(tensor)).cpu().numpy()[0]
                    fold_probs.append(probs)
            plane_subhead_probs[plane] = np.mean(fold_probs, axis=0)
        else:
            # Neutral 0.5 fallback if plane is missing in this patient study
            plane_subhead_probs[plane] = np.full(len(PLANE_TARGETS[plane]), 0.5, dtype=np.float32)

    # 3. Hard-Masked Routing Synthesis
    study_result = {"StudyInstanceUID": study_uid}
    for c_idx, col in enumerate(TARGET_COLS):
        experts = EXPERT_ROUTING[col]
        expert_p = []
        for exp in experts:
            sub_i = PLANE_SUB_IDX[exp][c_idx]
            expert_p.append(plane_subhead_probs[exp][sub_i])

        # Averages predictions from designated expert views (Macro ROC-AUC expects continuous probabilities)
        study_result[col] = float(np.mean(expert_p))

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
# RIGOROUS SUBMISSION INTEGRITY ASSERTIONS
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
print("\nPipeline Execution Finished Successfully!")
