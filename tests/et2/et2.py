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
# # Ensemble Test 2 (`et2.py`): Tri-Plane Routing & Backbone Fine-Tuning Study
#
# **Scientific Objectives:**
# Following the first submission benchmark (Macro ROC-AUC = 0.591), this study systematically benchmarks
# two pivotal architectural questions across a clean 2×3 factorial design:
# 1. **Routing Strategy:** Hard-Masked Routing (specialized 6-class sub-heads) vs. No Hard Routing (12-class soft tri-plane ensembling).
#    - *Hypothesis:* Removing hard-coded single-plane masking eliminates blind spots on multi-view pathologies
#      (e.g., Meniscal tears on Sagittal+Coronal, Effusion on Sagittal, Baker's on Axial).
# 2. **Backbone Plasticity:** 100% Frozen vs. Unfreezing Last Block vs. Unfreezing Last 2 Blocks.
#    - *Hypothesis:* Allowing the top convolutional feature maps of EfficientNet-B0 to adapt to knee MRI
#      tissue contrasts via differential learning rates (`lr_backbone = 1e-5`, `lr_head = 5e-4`) bridges the natural-image to MRI domain gap.
#
# ### 6 Configurations Benchmarked:
# - **Baseline:** Hard Routing (100% Frozen Backbone)
# - **Config 1:** No Hard Routing (100% Frozen Backbone, 12-Class Soft Tri-Plane Ensemble)
# - **Config 2:** Hard Routing + Unfreeze Last Block (`features[8]`)
# - **Config 3:** Hard Routing + Unfreeze Last 2 Blocks (`features[7]` + `features[8]`)
# - **Config 4:** Both 1 & 2: No Hard Routing + Unfreeze Last Block
# - **Config 5:** Both 1 & 3: No Hard Routing + Unfreeze Last 2 Blocks

# %%
import os
import gc
import cv2
import json
import random
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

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

# Dark mode visual styling
plt.rcParams['figure.facecolor'] = '#121212'
plt.rcParams['axes.facecolor'] = '#181818'
plt.rcParams['text.color'] = 'white'
plt.rcParams['axes.labelcolor'] = 'white'
plt.rcParams['xtick.color'] = 'white'
plt.rcParams['ytick.color'] = 'white'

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
# ## 1. Configuration & Data Setup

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

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUT_DIR = pathlib.Path("/kaggle/working/et2_outputs" if IS_KAGGLE else "./tests/et2/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Root Data Directory: {ROOT_DIR}")
print(f"Train Series Dir:    {TRAIN_SERIES_DIR}")
print(f"Output Directory:    {OUT_DIR}")

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]
TARGET_TO_IDX = {col: i for i, col in enumerate(TARGET_COLS)}

PLANES = ["Sagittal", "Coronal", "Axial"]

# 6 Pathologies allocated per plane for Hard-Routing variants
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
    "Effusion":         ["Axial"],               # Gutter fluid authority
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
LR_HEAD = 5e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3

# %% [markdown]
# ## 2. Offline-Compatible Pretrained Backbone Setup

# %%
def get_pretrained_efficientnet_b0():
    """
    Instantiates EfficientNet-B0 with weights, supporting offline Kaggle environments.
    Checks:
    1. Attached Kaggle dataset paths
    2. Standard torchvision download (if internet is enabled or pre-cached)
    3. Local PyTorch Hub checkpoint cache
    """
    # 1. Check user-attached offline weights paths
    user_paths = [
        pathlib.Path("/kaggle/input/datasets/ikramhossainakif/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"),
        pathlib.Path("/kaggle/input/tv-enb0/efficientnet_b0_rwightman-7f5810bc.pth"),
        pathlib.Path("./efficientnet_b0_rwightman-7f5810bc.pth"),
    ]
    for upath in user_paths:
        if upath.exists():
            print(f"[Success] Found offline weights at: {upath}")
            model = models.efficientnet_b0(weights=None)
            state_dict = torch.load(str(upath), map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            return model

    # 2. Try standard torchvision default
    try:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        return model
    except Exception as err:
        print(f"[Notice] Default online download failed ({err}). Searching local checkpoints...")

    # 3. Search cache directories
    search_dirs = [
        pathlib.Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
        pathlib.Path("/root/.cache/torch/hub/checkpoints"),
        pathlib.Path("/kaggle/input"),
        pathlib.Path("/tmp"),
        pathlib.Path("."),
    ]
    cached_files = []
    for s_dir in search_dirs:
        if s_dir.exists():
            cached_files.extend(list(s_dir.rglob("*efficientnet_b0*.pth")))
            cached_files.extend(list(s_dir.rglob("*efficientnet-b0*.pth")))

    if cached_files:
        weights_path = cached_files[0]
        print(f"[Success] Found cached weights at: {weights_path}")
        model = models.efficientnet_b0(weights=None)
        state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        return model

    print("[Warning] No offline weights found! Instantiating randomly initialized backbone.")
    return models.efficientnet_b0(weights=None)

# Pre-test backbone acquisition
_test_backbone = get_pretrained_efficientnet_b0()
print("Backbone successfully instantiated!")
del _test_backbone
gc.collect()

# %% [markdown]
# ## 3. Robust 2.5D Tissue-Windowed AIP Preprocessing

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

# Precompute gold studies once in memory
train_df = pd.read_csv(TRAIN_CSV)
series_df = pd.read_csv(TRAIN_SERIES_CSV)
labeled_train_df = train_df.dropna(subset=TARGET_COLS).copy().reset_index(drop=True)
print(f"Loaded {len(labeled_train_df)} ground-truth labeled training studies.")

gold_samples = []
for _, row in tqdm(labeled_train_df.iterrows(), total=len(labeled_train_df), desc="Precomputing Gold Tri-Plane Volumes"):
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

# %% [markdown]
# ## 4. Stratified Split (Identical Folds Across All Configs)

# %%
def multilabel_stratified_split(labels, n_splits=5, seed=42):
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

all_labels = np.array([s["labels"] for s in gold_samples])
initial_splits = multilabel_stratified_split(all_labels, n_splits=6, seed=42)
test_idx = initial_splits[0]
cv_idx = np.concatenate(initial_splits[1:])

test_samples = [gold_samples[i] for i in test_idx]
cv_samples = [gold_samples[i] for i in cv_idx]
cv_labels = np.array([s["labels"] for s in cv_samples])

cv_fold_indices = multilabel_stratified_split(cv_labels, n_splits=5, seed=42)
assert len(set(test_idx).intersection(set(cv_idx))) == 0, "DATA LEAKAGE DETECTED!"
print(f"Stratification complete: {len(cv_samples)} CV studies | {len(test_samples)} Holdout Test studies.")

cv_targets = np.array([s["labels"] for s in cv_samples])
test_targets = np.array([s["labels"] for s in test_samples])

# %% [markdown]
# ## 5. Model Architecture & Unified Dataset
#
# Supports:
# - `num_classes`: 6 (for hard routing) or 12 (for no hard routing)
# - `unfreeze_blocks`: 0 (frozen), 1 (last block: `features[8]`), 2 (last 2 blocks: `features[7]` + `features[8]`)

# %%
class PlaneDataset(Dataset):
    """
    Supplies single-plane 2.5D images.
    If target_indices is provided, slices to specific sub-targets (Hard Routing).
    If target_indices is None, supplies all 12 pathologies (No Hard Routing).
    """
    def __init__(self, samples, plane="sagittal", target_indices=None, transform=None):
        self.samples = samples
        self.plane = plane.lower()
        self.transform = transform
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.target_indices = target_indices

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
        if self.target_indices is not None:
            labels = torch.tensor(full_labels[self.target_indices], dtype=torch.float32)
        else:
            labels = torch.tensor(full_labels, dtype=torch.float32)
        return tensor_img, labels, item["StudyInstanceUID"]


class ConfigurablePlaneModel(nn.Module):
    """
    EfficientNet-B0 backbone with GAP+GMP pooling (2560d)
    and configurable head size (6 for hard routing, 12 for soft ensemble).
    Supports unfreezing last block (stage 8) or last 2 blocks (stages 7 and 8).
    """
    def __init__(self, num_classes=6, unfreeze_blocks=0):
        super().__init__()
        base = get_pretrained_efficientnet_b0()

        # 1. Freeze all features first
        for p in base.parameters():
            p.requires_grad = False

        # 2. Unfreeze top stages if requested
        if unfreeze_blocks >= 1:
            for p in base.features[8].parameters():
                p.requires_grad = True
        if unfreeze_blocks >= 2:
            for p in base.features[7].parameters():
                p.requires_grad = True

        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features * 2, num_classes)
        )
        self.unfreeze_blocks = unfreeze_blocks

    def forward(self, x):
        x = self.features(x)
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

def get_optimizer(model, unfreeze_blocks=0):
    if unfreeze_blocks == 0:
        return torch.optim.AdamW(model.head.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    else:
        backbone_params = [p for p in model.features.parameters() if p.requires_grad]
        head_params = list(model.head.parameters())
        return torch.optim.AdamW([
            {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
            {'params': head_params, 'lr': LR_HEAD, 'weight_decay': WEIGHT_DECAY}
        ])

# %% [markdown]
# ## 6. Training & Evaluation Engine

# %%
def compute_macro_auc(targets, preds):
    aucs = []
    for c in range(targets.shape[1]):
        y_true = targets[:, c]
        y_pred = preds[:, c]
        if len(np.unique(y_true)) > 1:
            try:
                aucs.append(roc_auc_score(y_true, y_pred))
            except ValueError:
                aucs.append(0.5)
        else:
            aucs.append(0.5)
    return float(np.mean(aucs)), aucs


def compute_macro_pr_auc(targets, preds):
    from sklearn.metrics import precision_recall_curve, auc
    pr_aucs = []
    for c in range(targets.shape[1]):
        y_true = targets[:, c]
        y_pred = preds[:, c]
        if len(np.unique(y_true)) > 1:
            try:
                p, r, _ = precision_recall_curve(y_true, y_pred)
                pr_aucs.append(auc(r, p))
            except Exception:
                pr_aucs.append(0.0)
        else:
            pr_aucs.append(0.0)
    return float(np.mean(pr_aucs))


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
def evaluate_model(model, dataloader, criterion, device):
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

    targets = np.vstack(all_targets)
    logits = np.vstack(all_logits)
    probs = np.vstack(all_probs)
    macro_auc, per_class_auc = compute_macro_auc(targets, probs)
    return total_loss / len(dataloader.dataset), macro_auc, per_class_auc, targets, logits, probs


def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(max(1, WARMUP_EPOCHS))
    progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
    return max(1e-3, 0.5 * (1.0 + np.cos(np.pi * progress)))

# %% [markdown]
# ## 7. Definition of the 6 Benchmark Experiments

# %%
EXPERIMENT_CONFIGS = [
    {
        "id": "baseline_hard_frozen",
        "name": "Baseline: Hard Routing (Frozen)",
        "hard_routing": True,
        "unfreeze_blocks": 0,
        "color": "#78909C",
    },
    {
        "id": "config1_no_hard_frozen",
        "name": "Config 1: No Hard Routing (Frozen)",
        "hard_routing": False,
        "unfreeze_blocks": 0,
        "color": "#42A5F5",
    },
    {
        "id": "config2_hard_unfreeze1",
        "name": "Config 2: Hard Routing (Unfreeze Last Block)",
        "hard_routing": True,
        "unfreeze_blocks": 1,
        "color": "#AB47BC",
    },
    {
        "id": "config3_hard_unfreeze2",
        "name": "Config 3: Hard Routing (Unfreeze Last 2 Blocks)",
        "hard_routing": True,
        "unfreeze_blocks": 2,
        "color": "#EC407A",
    },
    {
        "id": "config4_no_hard_unfreeze1",
        "name": "Config 4: No Hard Routing (Unfreeze Last Block)",
        "hard_routing": False,
        "unfreeze_blocks": 1,
        "color": "#26A69A",
    },
    {
        "id": "config5_no_hard_unfreeze2",
        "name": "Config 5: No Hard Routing (Unfreeze Last 2 Blocks)",
        "hard_routing": False,
        "unfreeze_blocks": 2,
        "color": "#66BB6A",
    },
]

# %% [markdown]
# ## 8. Execution of the 6-Experiment Benchmark Suite

# %%
benchmark_results = []
oof_predictions_by_cfg = {}
test_predictions_by_cfg = {}
per_class_auc_records = []

print("="*90)
print(f"STARTING 6-CONFIGURATION BENCHMARK SUITE ON {DEVICE}")
print("="*90)

for cfg in EXPERIMENT_CONFIGS:
    cfg_id = cfg["id"]
    cfg_name = cfg["name"]
    is_hard = cfg["hard_routing"]
    unfreeze = cfg["unfreeze_blocks"]

    print(f"\n{'#'*90}\nRUNNING: {cfg_name} | Hard Routing={is_hard} | Unfreeze Blocks={unfreeze}\n{'#'*90}")

    plane_oof_probs = {}
    plane_test_probs = {}

    for plane in PLANES:
        target_indices = PLANE_INDICES[plane] if is_hard else None
        num_classes = len(PLANE_TARGETS[plane]) if is_hard else 12

        fold_oof_probs = np.zeros((len(cv_samples), num_classes))
        fold_test_preds_list = []

        for fold in range(len(cv_fold_indices)):
            val_idx = cv_fold_indices[fold]
            train_idx = np.concatenate([cv_fold_indices[f] for f in range(len(cv_fold_indices)) if f != fold])

            train_fold = [cv_samples[i] for i in train_idx]
            val_fold = [cv_samples[i] for i in val_idx]

            train_ds = PlaneDataset(train_fold, plane=plane, target_indices=target_indices, transform=train_transforms)
            val_ds = PlaneDataset(val_fold, plane=plane, target_indices=target_indices)
            test_ds = PlaneDataset(test_samples, plane=plane, target_indices=target_indices)

            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

            model = ConfigurablePlaneModel(num_classes=num_classes, unfreeze_blocks=unfreeze).to(DEVICE)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = get_optimizer(model, unfreeze_blocks=unfreeze)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

            best_val_loss = float("inf")
            patience_counter = 0
            best_weights = None

            for epoch in range(1, EPOCHS + 1):
                tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
                val_loss, val_auc, _, _, _, _ = evaluate_model(model, val_loader, criterion, DEVICE)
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
            _, fold_auc, _, _, _, val_probs = evaluate_model(model, val_loader, criterion, DEVICE)
            fold_oof_probs[val_idx] = val_probs

            _, _, _, _, _, t_probs = evaluate_model(model, test_loader, criterion, DEVICE)
            fold_test_preds_list.append(t_probs)

        plane_oof_probs[plane] = fold_oof_probs
        plane_test_probs[plane] = np.mean(fold_test_preds_list, axis=0)

    # Multi-Plane Synthesis
    if is_hard:
        # Synthesize via Hard-Masked Routing
        synthesized_oof = np.zeros((len(cv_samples), len(TARGET_COLS)))
        synthesized_test = np.zeros((len(test_samples), len(TARGET_COLS)))

        for c_idx, col in enumerate(TARGET_COLS):
            experts = EXPERT_ROUTING[col]
            oof_exp = [plane_oof_probs[exp][:, PLANE_SUB_IDX[exp][c_idx]] for exp in experts]
            test_exp = [plane_test_probs[exp][:, PLANE_SUB_IDX[exp][c_idx]] for exp in experts]
            synthesized_oof[:, c_idx] = np.mean(oof_exp, axis=0)
            synthesized_test[:, c_idx] = np.mean(test_exp, axis=0)
    else:
        # Synthesize via Soft Tri-Plane Average across all 3 planes
        synthesized_oof = np.mean([plane_oof_probs[p] for p in PLANES], axis=0)
        synthesized_test = np.mean([plane_test_probs[p] for p in PLANES], axis=0)

    oof_predictions_by_cfg[cfg_id] = synthesized_oof
    test_predictions_by_cfg[cfg_id] = synthesized_test

    # Compute Metrics
    oof_macro_auc, oof_per_class = compute_macro_auc(cv_targets, synthesized_oof)
    test_macro_auc, test_per_class = compute_macro_auc(test_targets, synthesized_test)
    oof_pr_auc = compute_macro_pr_auc(cv_targets, synthesized_oof)
    test_pr_auc = compute_macro_pr_auc(test_targets, synthesized_test)

    oof_f1_050 = f1_score(cv_targets, (synthesized_oof >= 0.5).astype(int), average="macro", zero_division=0)
    test_f1_050 = f1_score(test_targets, (synthesized_test >= 0.5).astype(int), average="macro", zero_division=0)

    record = {
        "Config_ID": cfg_id,
        "Config_Name": cfg_name,
        "Hard_Routing": is_hard,
        "Unfreeze_Blocks": unfreeze,
        "OOF_Macro_AUC": oof_macro_auc,
        "OOF_PR_AUC": oof_pr_auc,
        "OOF_F1_0.50": oof_f1_050,
        "Test_Macro_AUC": test_macro_auc,
        "Test_PR_AUC": test_pr_auc,
        "Test_F1_0.50": test_f1_050,
    }
    benchmark_results.append(record)

    # Record per-pathology breakdown
    for c_idx, col in enumerate(TARGET_COLS):
        per_class_auc_records.append({
            "Config_ID": cfg_id,
            "Config_Name": cfg_name,
            "Pathology": col,
            "OOF_AUC": oof_per_class[c_idx],
            "Test_AUC": test_per_class[c_idx],
        })

    print(f"\n>> {cfg_name} Results:")
    print(f"   5-Fold OOF Macro-AUC = {oof_macro_auc:.4f} | PR-AUC = {oof_pr_auc:.4f} | F1@0.50 = {oof_f1_050:.4f}")
    print(f"   Holdout Test Macro-AUC = {test_macro_auc:.4f} | PR-AUC = {test_pr_auc:.4f} | F1@0.50 = {test_f1_050:.4f}")

# %% [markdown]
# ## 9. Comparative Executive Summary & Leaderboard

# %%
results_df = pd.DataFrame(benchmark_results).sort_values(by="OOF_Macro_AUC", ascending=False).reset_index(drop=True)
results_df["Rank"] = range(1, len(results_df) + 1)
cols_order = ["Rank", "Config_Name", "Hard_Routing", "Unfreeze_Blocks",
              "OOF_Macro_AUC", "OOF_PR_AUC", "OOF_F1_0.50", "Test_Macro_AUC", "Test_PR_AUC", "Test_F1_0.50"]
results_df = results_df[cols_order]

print("\n" + "="*115)
print("EXECUTIVE BENCHMARK LEADERBOARD: 6 CONFIGURATIONS (SORTED BY 5-FOLD OOF MACRO-AUC)")
print("="*115)
print(results_df.to_string(index=False, formatters={
    "OOF_Macro_AUC": "{:.4f}".format,
    "OOF_PR_AUC": "{:.4f}".format,
    "OOF_F1_0.50": "{:.4f}".format,
    "Test_Macro_AUC": "{:.4f}".format,
    "Test_PR_AUC": "{:.4f}".format,
    "Test_F1_0.50": "{:.4f}".format,
}))

summary_csv_path = OUT_DIR / "et2_benchmark_summary.csv"
results_df.to_csv(summary_csv_path, index=False)
print(f"\nLeaderboard summary saved to: {summary_csv_path.resolve()}")

# Per pathology table
per_class_df = pd.DataFrame(per_class_auc_records)
per_class_csv_path = OUT_DIR / "et2_per_pathology_auc.csv"
per_class_df.to_csv(per_class_csv_path, index=False)

# %% [markdown]
# ## 10. Visualisation 1: 6-Configuration Leaderboard Bar Chart

# %%
fig, ax = plt.subplots(figsize=(14, 7), facecolor="#121212")
ax.set_facecolor("#181818")

names = [r["Config_Name"].replace(": ", "\n") for _, r in results_df.iterrows()]
oofs = results_df["OOF_Macro_AUC"].values
tests = results_df["Test_Macro_AUC"].values
x = np.arange(len(names))
w = 0.35

rects1 = ax.bar(x - w/2, oofs, w, label="5-Fold OOF Macro-AUC", color="#00E676", edgecolor="none")
rects2 = ax.bar(x + w/2, tests, w, label="Holdout Test Macro-AUC", color="#FFB300", edgecolor="none")

ax.set_ylabel("Macro ROC-AUC", fontsize=12, fontweight="bold", color="white")
ax.set_title("Tri-Plane Routing & Backbone Plasticity Leaderboard (ET-2)\n(Comparing Hard vs. Soft Routing and Frozen vs. Unfrozen Blocks)",
             fontsize=14, fontweight="bold", color="white", pad=15)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9.5, fontweight="bold")
ax.set_ylim(0.45, max(max(oofs), max(tests)) + 0.08)
ax.grid(axis="y", linestyle="--", alpha=0.2, color="white")
ax.legend(loc="upper right", facecolor="#242424", edgecolor="#444444")

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom',
                fontsize=9.5, fontweight='bold', color='#00E676')

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom',
                fontsize=9.5, fontweight='bold', color='#FFB300')

plt.tight_layout()
chart_path = OUT_DIR / "et2_leaderboard.png"
plt.savefig(chart_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 11. Visualisation 2: Per-Pathology Head-to-Head Comparison

# %%
pivot_oof = per_class_df.pivot(index="Pathology", columns="Config_Name", values="OOF_AUC")[results_df["Config_Name"].tolist()]

fig, ax = plt.subplots(figsize=(16, 8), facecolor="#121212")
ax.set_facecolor("#181818")

sns.heatmap(pivot_oof, annot=True, fmt=".3f", cmap="magma", cbar=True, ax=ax,
            cbar_kws={"label": "5-Fold OOF Macro ROC-AUC"},
            annot_kws={"size": 9.5, "weight": "bold"})
ax.set_title("Per-Pathology 5-Fold OOF ROC-AUC Across All 6 Configurations",
             fontsize=14, fontweight="bold", color="white", pad=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right", fontsize=9.5, fontweight="bold", color="white")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10, fontweight="bold", color="white")
ax.set_xlabel("Configuration", fontsize=11, fontweight="bold", color="white", labelpad=10)
ax.set_ylabel("Pathology", fontsize=11, fontweight="bold", color="white", labelpad=10)

plt.tight_layout()
heatmap_path = OUT_DIR / "et2_per_pathology_heatmap.png"
plt.savefig(heatmap_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 12. Dynamic F1-Threshold Optimization for the Champion Configuration

# %%
champ_cfg = results_df.iloc[0]
champ_id = champ_cfg["Config_Name"]
champ_raw_id = [c["id"] for c in EXPERIMENT_CONFIGS if c["name"] == champ_id][0]
champ_oof_probs = oof_predictions_by_cfg[champ_raw_id]
champ_test_probs = test_predictions_by_cfg[champ_raw_id]

def calibrate_thresholds(y_true, y_probs, num_steps=91):
    thresholds = np.linspace(0.05, 0.95, num_steps)
    optimal_th = np.zeros(y_true.shape[1])
    optimal_f1 = np.zeros(y_true.shape[1])
    f1_curves = np.zeros((y_true.shape[1], num_steps))

    for c in range(y_true.shape[1]):
        y_t = y_true[:, c]
        y_p = y_probs[:, c]
        best_f1 = -1.0
        best_th = 0.50

        for s_idx, th in enumerate(thresholds):
            y_pred = (y_p >= th).astype(float)
            tp = np.sum((y_t == 1) & (y_pred == 1))
            fp = np.sum((y_t == 0) & (y_pred == 1))
            fn = np.sum((y_t == 1) & (y_pred == 0))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            f1_curves[c, s_idx] = f1

            if f1 > best_f1:
                best_f1 = f1
                best_th = th

        optimal_th[c] = best_th
        optimal_f1[c] = best_f1

    return optimal_th, optimal_f1, thresholds, f1_curves

optimal_th, oof_opt_f1, th_grid, f1_curves = calibrate_thresholds(cv_targets, champ_oof_probs)

pred_oof_flat = (champ_oof_probs >= 0.50).astype(float)
pred_oof_calib = (champ_oof_probs >= optimal_th).astype(float)
pred_test_flat = (champ_test_probs >= 0.50).astype(float)
pred_test_calib = (champ_test_probs >= optimal_th).astype(float)

macro_f1_flat_oof = f1_score(cv_targets, pred_oof_flat, average="macro", zero_division=0)
macro_f1_calib_oof = f1_score(cv_targets, pred_oof_calib, average="macro", zero_division=0)
macro_f1_flat_test = f1_score(test_targets, pred_test_flat, average="macro", zero_division=0)
macro_f1_calib_test = f1_score(test_targets, pred_test_calib, average="macro", zero_division=0)

print("\n" + "="*80)
print(f"CHAMPION MODEL OPERATING POINT ANALYSIS: {champ_id}")
print("="*80)
print(f"Overall 5-Fold OOF Macro-F1   : Flat 0.50 = {macro_f1_flat_oof:.4f}  ──>  Calibrated = {macro_f1_calib_oof:.4f}  (Δ = {macro_f1_calib_oof - macro_f1_flat_oof:+.4f})")
print(f"Holdout Test Macro-F1 (Frozen) : Flat 0.50 = {macro_f1_flat_test:.4f}  ──>  Calibrated = {macro_f1_calib_test:.4f}  (Δ = {macro_f1_calib_test - macro_f1_flat_test:+.4f})")
print("="*80)

# F1 threshold tuning curves plot
fig, axes = plt.subplots(3, 4, figsize=(20, 12), facecolor="#121212")
fig.suptitle(f"Out-Of-Fold F1 vs. Decision Threshold Tuning Curves for Champion:\n{champ_id}",
             fontsize=15, fontweight="bold", color="white", y=0.99)

for c_idx, col in enumerate(TARGET_COLS):
    r, c = divmod(c_idx, 4)
    ax = axes[r, c]
    ax.set_facecolor("#181818")

    ax.plot(th_grid, f1_curves[c_idx], color="#00E5FF", linewidth=2.5, label="F1 Curve")
    opt_t = optimal_th[c_idx]
    opt_f = oof_opt_f1[c_idx]

    ax.axvline(0.50, color="#888888", linestyle="--", linewidth=1.5, alpha=0.7, label="Default 0.50")
    ax.axvline(opt_t, color="#FF1744", linestyle="-", linewidth=2.0, label=f"Optimal $\\theta^*$={opt_t:.2f}")
    ax.scatter([opt_t], [opt_f], color="#FF1744", s=60, zorder=5)

    ax.set_title(f"{col} (Max F1: {opt_f:.3f})", fontsize=11, fontweight="bold", color="white")
    ax.set_xlabel("Decision Threshold $\\theta$", fontsize=9, color="#AAAAAA")
    ax.set_ylabel("F1 Score", fontsize=9, color="#AAAAAA")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.25, color="white")
    if c_idx == 0:
        ax.legend(loc="upper right", fontsize=8, facecolor="#242424", edgecolor="#444444")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUT_DIR / "et2_f1_threshold_curves.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

print("\nET-2 Benchmark Suite Completed Successfully!")
print(f"All tables and high-resolution plots saved to: {OUT_DIR.resolve()}")
