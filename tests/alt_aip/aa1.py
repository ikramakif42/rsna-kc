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
# # Alternative 2.5D Projection Study (`aa1.py`): Average / Max / Min Intensity Projections
#
# **Scientific Objectives & Architecture:**
# This study explores a novel, radiomically grounded 2.5D multi-projection strategy on the **Sagittal plane**:
# - **Red Channel:** Global Average of the Volume (Average Intensity Projection / AIP) $\rightarrow$ Captures baseline soft tissue anatomical density.
# - **Green Channel:** Maximum Intensity Projection (MIP) $\rightarrow$ Highlights hyperintense fluid, joint effusion, marrow edema, and high-signal ligament tears.
# - **Blue Channel:** Minimum Intensity Projection (MinIP) $\rightarrow$ Highlights hypointense dense cortical bone borders and intact meniscal fibrocartilage.
#
# ### Two Experimental Configurations Benchmarked:
# 1. **Experiment 1 (Frozen Backbone):**
#    - Pretrained `EfficientNet-B0` with all backbone feature stages frozen.
#    - Classifier head: `Dropout(0.5)` + `Linear(2560, 12)` (GAP+GMP pooling).
# 2. **Experiment 2 (Unfreeze Last One Layer):**
#    - Pretrained `EfficientNet-B0` with the final convolutional stage (`features[8]`: 320 $\rightarrow$ 1280) unfrozen.
#    - Differential learning rate: `lr_backbone = 1e-5`, `lr_head = 5e-4`.
#    - Classifier head: `Dropout(0.5)` + `Linear(2560, 12)`.
#
# ### Comprehensive Evaluation & Visualizations:
# - Full 5-Fold Stratified Cross-Validation on gold studies (49 CV / 9 Holdout Test).
# - Decomposition visualization: Central raw slice (grayscale) + Avg (grayscale) + Max (grayscale) + Min (grayscale) + Full combined RGB color composite.
# - Head-to-Head Overplot of ROC curves comparing Experiment 1 vs. Experiment 2 across all 12 pathologies and Macro-average.
# - 12×12 Multi-label confusion matrices for both experiments.
# - Complete CSV export of executive leaderboard and per-pathology metrics.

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
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score, f1_score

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
# ## 1. Configuration & Path Setup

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
OUT_DIR = pathlib.Path("/kaggle/working/alt_aip_outputs" if IS_KAGGLE else "./tests/alt_aip/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Root Data Directory: {ROOT_DIR}")
print(f"Train Series Dir:    {TRAIN_SERIES_DIR}")
print(f"Output Directory:    {OUT_DIR}")

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]
NUM_CLASSES = len(TARGET_COLS)  # 12 classes

PLANE = "Sagittal"  # Study restricted to Sagittal plane as requested

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 18
PATIENCE = 5
LR_HEAD = 5e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3
DROPOUT_RATE = 0.5  # Explicitly requested dropout 0.5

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
                print(f"[Success] Found offline weights at: {weights_path}")
                model = models.efficientnet_b0(weights=None)
                state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict)
                return model

    print("[Warning] No offline weights found! Instantiating randomly initialized backbone.")
    return models.efficientnet_b0(weights=None)

_test_backbone = get_pretrained_efficientnet_b0()
print("Backbone successfully instantiated!")
del _test_backbone
gc.collect()

# %% [markdown]
# ## 3. Novel 2.5D Projection: Red = Global Average, Green = Max, Blue = Min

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
    volume = np.stack([s[1] for s in slices], axis=-1)  # (H, W, Depth)
    return volume


def compute_alt_aip_rgb(volume):
    """
    Computes Alternative 2.5D Representation:
    - Red Channel:   Global Average of the Volume (AIP)
    - Green Channel: Maximum Intensity Projection (MIP)
    - Blue Channel:  Minimum Intensity Projection (MinIP)
    Returns: (central_slice, avg_proj, max_proj, min_proj, rgb_resized)
    """
    # Robust percentile normalization across foreground voxels
    thresh = max(np.percentile(volume, 10), 0.0)
    fg_vals = volume[volume > thresh]
    if len(fg_vals) == 0:
        fg_vals = volume

    lo, hi = np.percentile(fg_vals, [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1e-5
    norm_vol = np.clip((volume - lo) / (hi - lo), 0.0, 1.0)

    # 1. Central raw slice (reference anatomical slice)
    mid_idx = volume.shape[-1] // 2
    central_slice = norm_vol[:, :, mid_idx]

    # 2. Three Projections across the entire sagittal depth
    avg_proj = norm_vol.mean(axis=-1)       # Red: Mean tissue density
    max_proj = norm_vol.max(axis=-1)        # Green: Fluid, edema, hyperintense tears
    min_proj = norm_vol.min(axis=-1)        # Blue: Dense cortical bone, meniscal fibers

    # 3. Full combined RGB composite
    rgb = np.stack([avg_proj, max_proj, min_proj], axis=-1)
    rgb_resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    rgb_resized = np.clip(rgb_resized, 0.0, 1.0).astype(np.float32)

    return central_slice, avg_proj, max_proj, min_proj, rgb_resized


def select_best_series(study_series_df, plane="Sagittal"):
    """Selects the best series for an anatomical plane, prioritizing fluid-sensitive acquisitions."""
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
# ## 4. Precomputing Sagittal Data & Visualizing Channel Decomposition
#
# Generates the 5-panel figure requested:
# - Panel 1: Central Raw Sagittal Slice (Grayscale)
# - Panel 2: Red Channel = Global Average Projection (Grayscale)
# - Panel 3: Green Channel = Maximum Intensity Projection (Grayscale)
# - Panel 4: Blue Channel = Minimum Intensity Projection (Grayscale)
# - Panel 5: Full Combined Color Composite (RGB)

# %%
train_df = pd.read_csv(TRAIN_CSV)
series_df = pd.read_csv(TRAIN_SERIES_CSV)
labeled_train_df = train_df.dropna(subset=TARGET_COLS).copy().reset_index(drop=True)
print(f"Loaded {len(labeled_train_df)} ground-truth labeled training studies.")

gold_samples = []
demo_viz_data = None

for idx, row in tqdm(labeled_train_df.iterrows(), total=len(labeled_train_df), desc="Precomputing Sagittal Alt-AIP"):
    study_uid = str(row["StudyInstanceUID"])
    study_series = series_df[series_df["StudyInstanceUID"].astype(str) == study_uid]

    series_uid, is_fs = select_best_series(study_series, plane=PLANE)
    if series_uid is None:
        continue

    s_dir = TRAIN_SERIES_DIR / study_uid / series_uid
    if not s_dir.exists():
        continue

    vol = load_series_volume(s_dir)
    if vol is None:
        continue

    central_slice, avg_proj, max_proj, min_proj, rgb_img = compute_alt_aip_rgb(vol)

    sample = {
        "StudyInstanceUID": study_uid,
        "image": rgb_img,
        "labels": row[TARGET_COLS].values.astype(np.float32)
    }
    gold_samples.append(sample)

    if demo_viz_data is None:
        demo_viz_data = (central_slice, avg_proj, max_proj, min_proj, rgb_img, study_uid)

print(f"Successfully processed {len(gold_samples)} Sagittal gold studies.")
assert len(gold_samples) > 0, f"Error: No Sagittal studies could be loaded from {TRAIN_SERIES_DIR}"

# Visualise channel decomposition
def plot_alt_aip_decomposition(central_slice, avg_proj, max_proj, min_proj, rgb_img, study_uid, save_path=None):
    fig, axes = plt.subplots(1, 5, figsize=(24, 5.5), facecolor="#121212")
    fig.suptitle(f"Alternative 2.5D Sagittal Projection Decomposition (Study: {study_uid[:18]}...)\n"
                 f"Red Channel: Global Avg | Green Channel: Max (MIP) | Blue Channel: Min (MinIP)",
                 fontsize=14, fontweight="bold", color="white", y=1.02)

    panels = [
        ("1. Central Raw Slice\n(Grayscale Reference)", central_slice, "gray"),
        ("2. Red: Global Average (AIP)\n(Mean Density / Soft Tissue)", avg_proj, "gray"),
        ("3. Green: Maximum (MIP)\n(Fluid / Edema / Tears)", max_proj, "gray"),
        ("4. Blue: Minimum (MinIP)\n(Cortical Bone / Meniscal Fibers)", min_proj, "gray"),
    ]

    for i, (title, img, cmap) in enumerate(panels):
        ax = axes[i]
        ax.set_facecolor("#181818")
        im = ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="white", pad=8)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 5: Full Combined RGB
    ax5 = axes[4]
    ax5.set_facecolor("#181818")
    ax5.imshow(rgb_img)
    ax5.set_title("5. Full Combined Color Composite\n(RGB: R=Avg, G=Max, B=Min)",
                  fontsize=10.5, fontweight="bold", color="#00E676", pad=8)
    ax5.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

decomp_save_path = OUT_DIR / "aa1_channel_decomposition_visualisation.png"
plot_alt_aip_decomposition(*demo_viz_data, save_path=decomp_save_path)
print(f"Channel decomposition figure saved to: {decomp_save_path.resolve()}")

# %% [markdown]
# ## 5. Stratified Cross-Validation & Holdout Test Split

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
# ## 6. Dataset & Model Architecture (Dropout 0.5)

# %%
class SagittalDataset(Dataset):
    """Supplies single-plane 2.5D Sagittal RGB images with all 12 pathology labels."""
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = item["image"]
        tensor_img = torch.from_numpy(img).permute(2, 0, 1).float()
        if self.transform:
            tensor_img = self.transform(tensor_img)
        tensor_img = self.norm(tensor_img)
        labels = torch.tensor(item["labels"], dtype=torch.float32)
        return tensor_img, labels, item["StudyInstanceUID"]


class AltAIPModel(nn.Module):
    """
    EfficientNet-B0 backbone with GAP+GMP pooling (2560d)
    and 12-class linear classifier with Dropout(0.5).
    Supports all-frozen vs. unfreezing last layer (features[8]).
    """
    def __init__(self, num_classes=12, unfreeze_last_layer=False, dropout=0.5):
        super().__init__()
        base = get_pretrained_efficientnet_b0()

        # 1. Freeze all features first
        for p in base.parameters():
            p.requires_grad = False

        # 2. Unfreeze last layer if requested
        if unfreeze_last_layer:
            for p in base.features[8].parameters():
                p.requires_grad = True

        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features * 2, num_classes)  # 2560 -> 12 classes
        )
        self.unfreeze_last_layer = unfreeze_last_layer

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

def get_optimizer(model, unfreeze_last_layer=False):
    if not unfreeze_last_layer:
        return torch.optim.AdamW(model.head.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    else:
        backbone_params = [p for p in model.features.parameters() if p.requires_grad]
        head_params = list(model.head.parameters())
        return torch.optim.AdamW([
            {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
            {'params': head_params, 'lr': LR_HEAD, 'weight_decay': WEIGHT_DECAY}
        ])

# %% [markdown]
# ## 7. Training & Evaluation Engine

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
# ## 8. Execution of the Two Experiments

# %%
EXPERIMENTS = [
    {
        "id": "exp1_frozen_drop05",
        "name": "Experiment 1: All Frozen (Dropout 0.5)",
        "unfreeze": False,
        "color": "#29B6F6",
    },
    {
        "id": "exp2_unfreeze_last_layer",
        "name": "Experiment 2: Unfreeze Last Layer (Dropout 0.5)",
        "unfreeze": True,
        "color": "#00E676",
    },
]

experiment_results = []
oof_predictions = {}
test_predictions = {}
per_class_metrics = []

for exp in EXPERIMENTS:
    exp_id = exp["id"]
    exp_name = exp["name"]
    unfreeze = exp["unfreeze"]

    print("\n" + "="*80)
    print(f"RUNNING: {exp_name} (Unfreeze Last Layer: {unfreeze})")
    print("="*80)

    fold_oof_probs = np.zeros((len(cv_samples), NUM_CLASSES))
    fold_test_preds_list = []

    for fold in range(len(cv_fold_indices)):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(len(cv_fold_indices)) if f != fold])

        train_fold = [cv_samples[i] for i in train_idx]
        val_fold = [cv_samples[i] for i in val_idx]

        train_ds = SagittalDataset(train_fold, transform=train_transforms)
        val_ds = SagittalDataset(val_fold)
        test_ds = SagittalDataset(test_samples)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

        model = AltAIPModel(num_classes=NUM_CLASSES, unfreeze_last_layer=unfreeze, dropout=DROPOUT_RATE).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = get_optimizer(model, unfreeze_last_layer=unfreeze)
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
        print(f"  [Fold {fold+1}/5] Best Val Loss: {best_val_loss:.4f} | Val Macro-AUC: {fold_auc:.4f}")

    oof_predictions[exp_id] = fold_oof_probs
    test_predictions[exp_id] = np.mean(fold_test_preds_list, axis=0)

    # Compute overall metrics
    oof_macro_auc, oof_per_class = compute_macro_auc(cv_targets, oof_predictions[exp_id])
    test_macro_auc, test_per_class = compute_macro_auc(test_targets, test_predictions[exp_id])
    oof_pr_auc = compute_macro_pr_auc(cv_targets, oof_predictions[exp_id])
    test_pr_auc = compute_macro_pr_auc(test_targets, test_predictions[exp_id])

    oof_f1_050 = f1_score(cv_targets, (oof_predictions[exp_id] >= 0.50).astype(int), average="macro", zero_division=0)
    test_f1_050 = f1_score(test_targets, (test_predictions[exp_id] >= 0.50).astype(int), average="macro", zero_division=0)

    exp_summary = {
        "Experiment_ID": exp_id,
        "Experiment_Name": exp_name,
        "Unfreeze_Last_Layer": unfreeze,
        "Dropout": DROPOUT_RATE,
        "OOF_Macro_AUC": oof_macro_auc,
        "OOF_PR_AUC": oof_pr_auc,
        "OOF_F1_0.50": oof_f1_050,
        "Test_Macro_AUC": test_macro_auc,
        "Test_PR_AUC": test_pr_auc,
        "Test_F1_0.50": test_f1_050,
    }
    experiment_results.append(exp_summary)

    for c_idx, col in enumerate(TARGET_COLS):
        per_class_metrics.append({
            "Experiment_ID": exp_id,
            "Experiment_Name": exp_name,
            "Pathology": col,
            "OOF_AUC": oof_per_class[c_idx],
            "Test_AUC": test_per_class[c_idx],
        })

    print(f"\n>> {exp_name} Summary:")
    print(f"   5-Fold OOF Macro-AUC   = {oof_macro_auc:.4f} | PR-AUC = {oof_pr_auc:.4f} | F1@0.50 = {oof_f1_050:.4f}")
    print(f"   Holdout Test Macro-AUC = {test_macro_auc:.4f} | PR-AUC = {test_pr_auc:.4f} | F1@0.50 = {test_f1_050:.4f}")

# %% [markdown]
# ## 9. Executive Leaderboard Table

# %%
results_df = pd.DataFrame(experiment_results).sort_values(by="OOF_Macro_AUC", ascending=False).reset_index(drop=True)
results_df["Rank"] = range(1, len(results_df) + 1)
col_order = ["Rank", "Experiment_ID", "Experiment_Name", "Unfreeze_Last_Layer", "Dropout",
             "OOF_Macro_AUC", "OOF_PR_AUC", "OOF_F1_0.50", "Test_Macro_AUC", "Test_PR_AUC", "Test_F1_0.50"]
results_df = results_df[col_order]

print("\n" + "="*110)
print("EXECUTIVE BENCHMARK: ALTERNATIVE 2.5D PROJECTION (AVG / MAX / MIN) ON SAGITTAL PLANE")
print("="*110)
print(results_df.to_string(index=False, formatters={
    "OOF_Macro_AUC": "{:.4f}".format,
    "OOF_PR_AUC": "{:.4f}".format,
    "OOF_F1_0.50": "{:.4f}".format,
    "Test_Macro_AUC": "{:.4f}".format,
    "Test_PR_AUC": "{:.4f}".format,
    "Test_F1_0.50": "{:.4f}".format,
}))

summary_csv = OUT_DIR / "aa1_benchmark_summary.csv"
results_df.to_csv(summary_csv, index=False)
print(f"\nLeaderboard summary saved to: {summary_csv.resolve()}")

per_class_df = pd.DataFrame(per_class_metrics)
per_class_csv = OUT_DIR / "aa1_per_pathology_metrics.csv"
per_class_df.to_csv(per_class_csv, index=False)

# %% [markdown]
# ## 10. Head-to-Head Overplot of ROC Curves (Experiment 1 vs. Experiment 2)
#
# Overplots the ROC curves of both experiments on the exact same axes:
# - Panel 1: Overall Macro-Averaged ROC Curve Overplot
# - Panels 2–13: Per-Pathology ROC Curve Overplot for each of the 12 pathologies

# %%
# Macro ROC computation
def compute_macro_roc_curves(targets, probs, n_points=200):
    mean_fpr = np.linspace(0, 1, n_points)
    tprs = []
    for c in range(targets.shape[1]):
        y_true = targets[:, c]
        y_pred = probs[:, c]
        if len(np.unique(y_true)) > 1:
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            tpr_interp = np.interp(mean_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    macro_auc = np.trapz(mean_tpr, mean_fpr)
    return mean_fpr, mean_tpr, macro_auc

fpr1, tpr1, macro_auc1 = compute_macro_roc_curves(cv_targets, oof_predictions["exp1_frozen_drop05"])
fpr2, tpr2, macro_auc2 = compute_macro_roc_curves(cv_targets, oof_predictions["exp2_unfreeze_last_layer"])

# 1. Macro-ROC Overplot
fig, ax = plt.subplots(figsize=(8, 7), facecolor="#121212")
ax.set_facecolor("#181818")

ax.plot(fpr1, tpr1, color="#29B6F6", linewidth=2.5,
        label=f"Exp 1: Frozen Backbone (Macro-AUC = {macro_auc1:.4f})")
ax.plot(fpr2, tpr2, color="#00E676", linewidth=2.5,
        label=f"Exp 2: Unfreeze Last Layer (Macro-AUC = {macro_auc2:.4f})")
ax.plot([0, 1], [0, 1], color="#757575", linestyle="--", linewidth=1.5, label="Random Guess (AUC = 0.500)")

ax.set_title("Head-to-Head Macro-Averaged ROC Curve Overplot\nAlternative 2.5D Sagittal Projection (Avg / Max / Min)",
             fontsize=13, fontweight="bold", color="white", pad=12)
ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold", color="white")
ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold", color="white")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.04)
ax.grid(True, linestyle=":", alpha=0.3, color="white")
ax.legend(loc="lower right", facecolor="#242424", edgecolor="#444444", fontsize=10)

plt.tight_layout()
macro_roc_path = OUT_DIR / "aa1_macro_roc_overplot.png"
plt.savefig(macro_roc_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# 2. Per-Pathology 12-Subplot Overplot
fig, axes = plt.subplots(3, 4, figsize=(22, 14), facecolor="#121212")
fig.suptitle("Per-Pathology 5-Fold OOF ROC Curve Overplot (Exp 1: Frozen vs. Exp 2: Unfreeze Last Layer)\n"
             "Blue = Exp 1 (Frozen Backbone) | Green = Exp 2 (Unfreeze Last Layer)",
             fontsize=15, fontweight="bold", color="white", y=0.99)

for c_idx, col in enumerate(TARGET_COLS):
    r, c = divmod(c_idx, 4)
    ax = axes[r, c]
    ax.set_facecolor("#181818")

    y_true = cv_targets[:, c_idx]
    y_pred1 = oof_predictions["exp1_frozen_drop05"][:, c_idx]
    y_pred2 = oof_predictions["exp2_unfreeze_last_layer"][:, c_idx]

    if len(np.unique(y_true)) > 1:
        f_1, t_1, _ = roc_curve(y_true, y_pred1)
        auc_1 = roc_auc_score(y_true, y_pred1)
        ax.plot(f_1, t_1, color="#29B6F6", linewidth=2.0, label=f"Exp 1: {auc_1:.3f}")

        f_2, t_2, _ = roc_curve(y_true, y_pred2)
        auc_2 = roc_auc_score(y_true, y_pred2)
        ax.plot(f_2, t_2, color="#00E676", linewidth=2.0, label=f"Exp 2: {auc_2:.3f}")
    else:
        ax.plot([0, 1], [0.5, 0.5], color="#29B6F6", label="Exp 1: N/A")
        ax.plot([0, 1], [0.5, 0.5], color="#00E676", label="Exp 2: N/A")

    ax.plot([0, 1], [0, 1], color="#555555", linestyle="--", linewidth=1.0)
    ax.set_title(f"{col}", fontsize=11.5, fontweight="bold", color="white")
    ax.set_xlabel("FPR", fontsize=9, color="#AAAAAA")
    ax.set_ylabel("TPR", fontsize=9, color="#AAAAAA")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True, linestyle=":", alpha=0.25, color="white")
    ax.legend(loc="lower right", fontsize=8.5, facecolor="#242424", edgecolor="#444444")

plt.tight_layout(rect=[0, 0, 1, 0.96])
per_class_roc_path = OUT_DIR / "aa1_per_pathology_roc_overplot.png"
plt.savefig(per_class_roc_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 11. Side-by-Side 12×12 Multi-Label Confusion Matrix Heatmaps

# %%
def build_cm_data(y_pred_binary, y_true_binary):
    cm = y_pred_binary.T @ y_true_binary
    col_totals = y_true_binary.sum(axis=0, keepdims=True)
    norm = cm / np.maximum(col_totals, 1.0)
    annot = np.empty((len(TARGET_COLS), len(TARGET_COLS)), dtype=object)
    for i in range(len(TARGET_COLS)):
        for j in range(len(TARGET_COLS)):
            cnt = int(cm[i, j])
            pct = norm[i, j]
            annot[i, j] = f"{cnt}\n({pct:.0%})" if cnt > 0 else "0"
    return norm, annot

cm_norm_1, cm_annot_1 = build_cm_data((oof_predictions["exp1_frozen_drop05"] >= 0.50).astype(int), cv_targets)
cm_norm_2, cm_annot_2 = build_cm_data((oof_predictions["exp2_unfreeze_last_layer"] >= 0.50).astype(int), cv_targets)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(26, 12), facecolor="#121212")

sns.heatmap(cm_norm_1, annot=cm_annot_1, fmt="", cmap="Blues", cbar=True, ax=ax1, vmin=0.0, vmax=1.0,
            cbar_kws={"label": "Fraction of True Positives per Class"},
            annot_kws={"size": 7.5, "weight": "bold"})
ax1.set_title("Experiment 1: All Frozen (Dropout 0.5) — 12×12 Confusion Matrix (@ 0.50 Threshold)",
              fontsize=12, fontweight="bold", color="#29B6F6", pad=12)
ax1.set_xticklabels(TARGET_COLS, rotation=45, ha="right", fontsize=9, fontweight="bold", color="white")
ax1.set_yticklabels(TARGET_COLS, rotation=0, fontsize=9, fontweight="bold", color="white")
ax1.set_xlabel("TRUE LABELS", fontsize=11, fontweight="bold", color="white", labelpad=10)
ax1.set_ylabel("PREDICTED LABELS", fontsize=11, fontweight="bold", color="white", labelpad=10)

sns.heatmap(cm_norm_2, annot=cm_annot_2, fmt="", cmap="Greens", cbar=True, ax=ax2, vmin=0.0, vmax=1.0,
            cbar_kws={"label": "Fraction of True Positives per Class"},
            annot_kws={"size": 7.5, "weight": "bold"})
ax2.set_title("Experiment 2: Unfreeze Last Layer (Dropout 0.5) — 12×12 Confusion Matrix (@ 0.50 Threshold)",
              fontsize=12, fontweight="bold", color="#00E676", pad=12)
ax2.set_xticklabels(TARGET_COLS, rotation=45, ha="right", fontsize=9, fontweight="bold", color="white")
ax2.set_yticklabels(TARGET_COLS, rotation=0, fontsize=9, fontweight="bold", color="white")
ax2.set_xlabel("TRUE LABELS", fontsize=11, fontweight="bold", color="white", labelpad=10)
ax2.set_ylabel("PREDICTED LABELS", fontsize=11, fontweight="bold", color="white", labelpad=10)

plt.tight_layout()
cm_path = OUT_DIR / "aa1_confusion_matrices_comparison.png"
plt.savefig(cm_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 12. Dynamic F1-Threshold Optimization & Sensitivity Recovery

# %%
def calibrate_thresholds(y_true, y_probs, num_steps=91):
    thresholds = np.linspace(0.05, 0.95, num_steps)
    optimal_th = np.zeros(y_true.shape[1])
    optimal_f1 = np.zeros(y_true.shape[1])
    for c in range(y_true.shape[1]):
        y_t = y_true[:, c]
        y_p = y_probs[:, c]
        best_f1, best_th = -1.0, 0.50
        for th in thresholds:
            y_pred = (y_p >= th).astype(float)
            tp = np.sum((y_t == 1) & (y_pred == 1))
            fp = np.sum((y_t == 0) & (y_pred == 1))
            fn = np.sum((y_t == 1) & (y_pred == 0))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
        optimal_th[c] = best_th
        optimal_f1[c] = best_f1
    return optimal_th, optimal_f1

opt_th_1, opt_f1_1 = calibrate_thresholds(cv_targets, oof_predictions["exp1_frozen_drop05"])
opt_th_2, opt_f1_2 = calibrate_thresholds(cv_targets, oof_predictions["exp2_unfreeze_last_layer"])

calib_oof_f1_1 = f1_score(cv_targets, (oof_predictions["exp1_frozen_drop05"] >= opt_th_1).astype(int), average="macro", zero_division=0)
calib_oof_f1_2 = f1_score(cv_targets, (oof_predictions["exp2_unfreeze_last_layer"] >= opt_th_2).astype(int), average="macro", zero_division=0)

calib_test_f1_1 = f1_score(test_targets, (test_predictions["exp1_frozen_drop05"] >= opt_th_1).astype(int), average="macro", zero_division=0)
calib_test_f1_2 = f1_score(test_targets, (test_predictions["exp2_unfreeze_last_layer"] >= opt_th_2).astype(int), average="macro", zero_division=0)

print("\n" + "="*85)
print("F1 OPERATING POINT RESTORATION: STATIC 0.50 vs. CALIBRATED THRESHOLDS")
print("="*85)
oof_f1_050_1 = results_df.loc[results_df['Experiment_Name'].str.contains('Frozen'), 'OOF_F1_0.50'].values[0]
oof_f1_050_2 = results_df.loc[results_df['Experiment_Name'].str.contains('Unfreeze'), 'OOF_F1_0.50'].values[0]
test_f1_050_1 = results_df.loc[results_df['Experiment_Name'].str.contains('Frozen'), 'Test_F1_0.50'].values[0]
test_f1_050_2 = results_df.loc[results_df['Experiment_Name'].str.contains('Unfreeze'), 'Test_F1_0.50'].values[0]

print(f"Exp 1 (Frozen)        : OOF F1@0.50 = {oof_f1_050_1:.4f}  ──>  Calibrated F1 = {calib_oof_f1_1:.4f}")
print(f"Exp 2 (Unfreeze Layer): OOF F1@0.50 = {oof_f1_050_2:.4f}  ──>  Calibrated F1 = {calib_oof_f1_2:.4f}")
print(f"Holdout Test Exp 1    : Test F1@0.50 = {test_f1_050_1:.4f}  ──>  Calibrated F1 = {calib_test_f1_1:.4f}")
print(f"Holdout Test Exp 2    : Test F1@0.50 = {test_f1_050_2:.4f}  ──>  Calibrated F1 = {calib_test_f1_2:.4f}")
print("="*85)

print("\nAA-1 Alternative AIP Benchmark Suite Completed Successfully!")
print(f"All summary tables and visualization plots saved to: {OUT_DIR.resolve()}")
