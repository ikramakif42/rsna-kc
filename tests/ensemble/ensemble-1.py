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
# # Tri-Plane Late-Fusion Ensemble: 3× Frozen EfficientNet-B0
#
# **Architecture:** Three independent frozen EfficientNet-B0 backbones — one per anatomical
# plane (Sagittal, Coronal, Axial). Each backbone receives a tissue-windowed 2.5D RGB AIP
# from its designated plane. Features are concatenated and classified via a shared linear head.
#
# **Plane-to-Disease Rationale** (see `rsna_data/summary/disease_plane.md`):
# - **Sagittal Backbone:** ACL, Meniscal Horns, Effusion (suprapatellar)
# - **Coronal Backbone:** Medial OA, Lateral OA, MCL, Plateau Fractures, Meniscal Body
# - **Axial Backbone:** PF OA, Baker's Cyst, Synovitis, Effusion (gutters)
#
# **Key Design Decisions:**
# - All three backbones are frozen (`requires_grad=False`). BN stays in `eval()` mode.
# - Each backbone outputs GAP + GMP pooled features = 2560 dims × 3 = **7680-dim** fused vector.
# - Fusion head: Dropout(0.5) → Linear(7680, 12). Naive concatenation baseline.
# - 3-epoch linear warmup + cosine decay, `val_loss` early stopping (patience=5).
# - No `RandomHorizontalFlip` on any plane (Medial ↔ Lateral corruption risk).
# - Standard unweighted `BCEWithLogitsLoss` — no class weighting.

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
from sklearn.metrics import roc_auc_score, roc_curve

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

# Dark mode visual theme
plt.rcParams['figure.facecolor'] = '#121212'
plt.rcParams['axes.facecolor'] = '#121212'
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
KAGGLE_DIR = pathlib.Path("/kaggle/input/competitions/rsna-knee-abnormality-detection")
LOCAL_DIR = pathlib.Path("./rsna_data")
ROOT_DIR = KAGGLE_DIR if KAGGLE_DIR.exists() else LOCAL_DIR

TRAIN_CSV = ROOT_DIR / "train.csv"
SERIES_CSV = ROOT_DIR / "train_series.csv"
SERIES_DIR = ROOT_DIR / ("train_series" if (ROOT_DIR / "train_series").exists() else "sample_dicom/train_series")
OUT_DIR = pathlib.Path("/kaggle/working" if KAGGLE_DIR.exists() else "./tests/ensemble/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]

# Anatomical planes for the three backbones
PLANES = ["Sagittal", "Coronal", "Axial"]

# Tissue-Windowed (Non-Overlapping Thirds) Windowing Parameters
WINDOW_PARAMS = {
    "FS":   {"R": (33, 60), "G": (60, 80), "B": (80, 97)},   # Muscle, Bone, Cartilage/Fluid
    "NoFS": {"R": (30, 55), "G": (55, 77), "B": (77, 95)},   # Muscle, Bone, Cartilage/Fat
}

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 20
PATIENCE = 5
LR = 5e-4

# %% [markdown]
# ## 2. Volume Loading & Tissue-Windowed 2.5D RGB Preprocessing

# %%
def load_series_volume(series_path):
    """Loads a DICOM series directory into a 3D float32 volume sorted by slice position."""
    dcm_files = sorted(series_path.glob("*.dcm"))
    if not dcm_files:
        return None
    slices = []
    for f in dcm_files:
        try:
            ds = pydicom.dcmread(str(f))
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            arr = arr * slope + intercept
            ipp = getattr(ds, "ImagePositionPatient", None)
            pos = float(ipp[0]) if ipp else float(getattr(ds, "InstanceNumber", len(slices)))
            slices.append((pos, arr))
        except Exception:
            continue
    if not slices:
        return None
    slices.sort(key=lambda x: x[0])
    return np.stack([s[1] for s in slices], axis=-1)


def compute_tissue_2_5d_rgb(volume, is_fs=True):
    """Computes tissue-windowed AIP channels and combined RGB for a single volume."""
    thresh = max(np.percentile(volume, 10), 0.0)
    fg_vals = volume[volume > thresh]
    if len(fg_vals) == 0:
        fg_vals = volume

    wins = WINDOW_PARAMS["FS"] if is_fs else WINDOW_PARAMS["NoFS"]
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
    return channels[0], channels[1], channels[2], rgb_resized


def select_best_series(study_series_df, plane):
    """Select the best series for a given anatomical plane.
    Priority: Fluid-Sensitive > any series of the target plane > fallback.
    Returns (SeriesInstanceUID, is_fs) or (None, None) if unavailable.
    """
    plane_series = study_series_df[study_series_df["Anatomical_Plane"] == plane]
    if len(plane_series) == 0:
        return None, None

    fs_series = plane_series[plane_series["Fluid_Sensitive"] == 1]
    if len(fs_series) > 0:
        return fs_series.iloc[0]["SeriesInstanceUID"], True
    else:
        return plane_series.iloc[0]["SeriesInstanceUID"], bool(plane_series.iloc[0]["Fluid_Sensitive"])

# %% [markdown]
# ## 3. Tri-Plane Precomputation for All Gold Studies

# %%
train_df = pd.read_csv(TRAIN_CSV)
series_df = pd.read_csv(SERIES_CSV)
gold_df = train_df[train_df[TARGET_COLS[0]].notna()].copy().reset_index(drop=True)

gold_samples = []
skipped_no_plane = {p: 0 for p in PLANES}

for _, row in tqdm(gold_df.iterrows(), total=len(gold_df), desc="Precomputing Tri-Plane 2.5D RGB"):
    study_uid = row["StudyInstanceUID"]
    study_series = series_df[series_df["StudyInstanceUID"] == study_uid]
    labels = row[TARGET_COLS].values.astype(np.float32)

    sample = {
        "StudyInstanceUID": study_uid,
        "labels": labels,
    }

    all_planes_ok = True
    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane)
        if series_uid is None:
            skipped_no_plane[plane] += 1
            all_planes_ok = False
            break

        s_path = SERIES_DIR / study_uid / series_uid
        if not s_path.exists():
            all_planes_ok = False
            break

        vol = load_series_volume(s_path)
        if vol is None:
            all_planes_ok = False
            break

        r_ch, g_ch, b_ch, rgb_img = compute_tissue_2_5d_rgb(vol, is_fs=is_fs)
        plane_key = plane.lower()  # "sagittal", "coronal", "axial"
        sample[f"{plane_key}_image"] = rgb_img
        sample[f"{plane_key}_r"] = r_ch
        sample[f"{plane_key}_g"] = g_ch
        sample[f"{plane_key}_b"] = b_ch
        sample[f"{plane_key}_is_fs"] = is_fs
        sample[f"{plane_key}_series"] = series_uid

    if all_planes_ok:
        gold_samples.append(sample)

print(f"\nPreprocessed {len(gold_samples)} gold studies with complete tri-plane coverage.")
for plane in PLANES:
    print(f"  Studies missing {plane} series: {skipped_no_plane[plane]}")

# %% [markdown]
# ## 4. Tri-Plane 2.5D Tissue-Windowed Visualisation (FS & Non-FS × 3 Planes × 2 Patients)

# %%
# Select two patients for visualisation: one FS-dominant and one Non-FS-dominant
vis_patient_1 = gold_samples[0]
vis_patient_2 = gold_samples[min(1, len(gold_samples) - 1)]

# Try to find contrasting FS status for patient 2
for s in gold_samples[1:]:
    if s.get("sagittal_is_fs") != vis_patient_1.get("sagittal_is_fs"):
        vis_patient_2 = s
        break

vis_patients = [
    ("Patient 1", vis_patient_1),
    ("Patient 2", vis_patient_2),
]

for patient_label, sample in vis_patients:
    fs_status = "FS" if sample.get("sagittal_is_fs", True) else "Non-FS"

    fig, axes = plt.subplots(3, 5, figsize=(25, 14), facecolor="#121212")
    fig.suptitle(
        f"{patient_label} ({fs_status}) — Tri-Plane Tissue-Windowed 2.5D\n"
        f"UID: {sample['StudyInstanceUID'][:32]}...",
        fontsize=14, color="white", fontweight="bold", y=0.99,
    )

    col_titles = [
        "R — Muscle\n[Grayscale]",
        "G — Bone\n[Grayscale]",
        "B — Cart./Fluid\n[Grayscale]",
        "Combined RGB\n(Composite)",
        "Central Slice\n(Raw Grayscale)",
    ]

    for row_idx, plane in enumerate(["sagittal", "coronal", "axial"]):
        plane_rgb = sample.get(f"{plane}_image")
        r_ch = sample.get(f"{plane}_r")
        g_ch = sample.get(f"{plane}_g")
        b_ch = sample.get(f"{plane}_b")

        if plane_rgb is None:
            for c in range(5):
                axes[row_idx, c].text(0.5, 0.5, "MISSING", ha="center", va="center",
                                      color="red", fontsize=14, transform=axes[row_idx, c].transAxes)
                axes[row_idx, c].set_facecolor("#121212")
            continue

        # Grayscale channels
        axes[row_idx, 0].imshow(r_ch, cmap="gray")
        axes[row_idx, 1].imshow(g_ch, cmap="gray")
        axes[row_idx, 2].imshow(b_ch, cmap="gray")
        # Combined RGB
        axes[row_idx, 3].imshow(plane_rgb)
        # Central raw slice as grayscale: reconstruct from the middle of the AIP
        # Use the R channel as a representative central-slice proxy
        raw_proxy = r_ch  # AIP R is the lowest-window, most anatomical
        raw_norm = np.clip((raw_proxy - raw_proxy.min()) / (raw_proxy.max() - raw_proxy.min() + 1e-5), 0, 1)
        axes[row_idx, 4].imshow(raw_norm, cmap="gray")

        plane_label = plane.capitalize()
        plane_fs = "FS" if sample.get(f"{plane}_is_fs", True) else "Non-FS"
        axes[row_idx, 0].set_ylabel(
            f"{plane_label} ({plane_fs})", color="white", fontsize=12, fontweight="bold", labelpad=10
        )

        for c in range(5):
            if row_idx == 0:
                axes[row_idx, c].set_title(col_titles[c], color="white", fontsize=10.5, pad=6, fontweight="bold")
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])
            for sp in axes[row_idx, c].spines.values():
                sp.set_color("#444444")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    safe_label = patient_label.replace(" ", "_").lower()
    plt.savefig(OUT_DIR / f"triplane_vis_{safe_label}.png", dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()

print("Tri-plane visualisation complete.")

# %% [markdown]
# ## 5. Multi-Label Stratified Partitioning (Zero Data Leakage)

# %%
def multilabel_stratified_split(labels, n_splits=5, seed=42):
    """Greedy iterative multi-label stratification (Sechidis et al.)."""
    np.random.seed(seed)
    n_samples, n_labels = labels.shape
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

# Split 1: Isolate Holdout Test Studies strictly
initial_splits = multilabel_stratified_split(all_labels, n_splits=6, seed=42)
test_idx = initial_splits[0]
cv_idx = np.concatenate(initial_splits[1:])

test_samples = [gold_samples[i] for i in test_idx]
cv_samples = [gold_samples[i] for i in cv_idx]
cv_labels = np.array([s["labels"] for s in cv_samples])

print(f"Holdout Test Studies (Strictly Isolated): {len(test_samples)}")
print(f"Cross-Validation Studies: {len(cv_samples)}")

# Split 2: Create 5 Stratified Folds on the CV studies
cv_fold_indices = multilabel_stratified_split(cv_labels, n_splits=5, seed=42)
assert len(set(test_idx).intersection(set(cv_idx))) == 0, "DATA LEAKAGE DETECTED!"
print("Data Leakage Check Passed: 0% overlap between Holdout Test and Training Folds.")

# %% [markdown]
# ## 6. Tri-Plane Dataset & Augmentations

# %%
class TriPlaneDataset(Dataset):
    """Returns three independently normalised plane images per study."""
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
            img = item[f"{plane}_image"]
            tensor_img = torch.from_numpy(img).permute(2, 0, 1).float()
            if self.transform:
                tensor_img = self.transform(tensor_img)
            tensor_img = self.norm(tensor_img)
            imgs[plane] = tensor_img

        labels = torch.tensor(item["labels"], dtype=torch.float32)
        return imgs, labels, item["StudyInstanceUID"]


# NOTE: RandomHorizontalFlip is intentionally excluded for ALL planes.
# On sagittal: flips swap Medial <-> Lateral anatomy.
# On coronal: flips swap Left <-> Right knee orientation.
# On axial: flips swap Anterior <-> Posterior or Left <-> Right.
# All can corrupt lateralised labels (Medial/Lateral OA, Meniscus, MCL).
train_transforms = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

# %% [markdown]
# ## 7. Tri-Plane Late-Fusion Model Architecture

# %%
class FrozenBackbone(nn.Module):
    """Single frozen EfficientNet-B0 feature extractor with GAP+GMP pooling.

    Returns a 2560-dim feature vector (1280 GAP + 1280 GMP).
    BN permanently in eval() mode to protect running statistics.
    """
    def __init__(self):
        super().__init__()
        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        for p in base.parameters():
            p.requires_grad = False
        self.features = base.features
        self.out_dim = base.classifier[1].in_features * 2  # 1280 * 2 = 2560

    def forward(self, x):
        x = self.features(x)
        gap = torch.mean(x, dim=(2, 3))
        gmp = torch.amax(x, dim=(2, 3))
        return torch.cat([gap, gmp], dim=1)  # (B, 2560)

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()  # BN always eval
        return self


class TriPlaneEnsemble(nn.Module):
    """Three independent frozen EfficientNet-B0 backbones fused via concatenation.

    Architecture:
        Sagittal Backbone  → 2560-d ─┐
        Coronal  Backbone  → 2560-d ─┼─ concat → 7680-d → Dropout(0.5) → Linear(7680, 12)
        Axial    Backbone  → 2560-d ─┘

    Fusion: Naive concatenation (baseline). See fusion-strats.md for alternatives.
    """
    def __init__(self, num_classes=12):
        super().__init__()
        self.backbone_sagittal = FrozenBackbone()
        self.backbone_coronal = FrozenBackbone()
        self.backbone_axial = FrozenBackbone()

        fused_dim = self.backbone_sagittal.out_dim * 3  # 2560 * 3 = 7680
        self.head = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, imgs_dict):
        f_sag = self.backbone_sagittal(imgs_dict["sagittal"])
        f_cor = self.backbone_coronal(imgs_dict["coronal"])
        f_axi = self.backbone_axial(imgs_dict["axial"])
        fused = torch.cat([f_sag, f_cor, f_axi], dim=1)  # (B, 7680)
        return self.head(fused)

    def train(self, mode=True):
        super().train(mode)
        self.backbone_sagittal.features.eval()
        self.backbone_coronal.features.eval()
        self.backbone_axial.features.eval()
        return self


def build_triplane_model(num_classes=12):
    return TriPlaneEnsemble(num_classes=num_classes)

# %% [markdown]
# ## 8. Evaluation & Training Utilities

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


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for imgs_dict, labels, _ in dataloader:
        # Move all plane images to device
        imgs_device = {k: v.to(device) for k, v in imgs_dict.items()}
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs_device)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets, all_preds = [], []
    for imgs_dict, labels, _ in dataloader:
        imgs_device = {k: v.to(device) for k, v in imgs_dict.items()}
        labels = labels.to(device)
        logits = model(imgs_device)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(probs)
        all_targets.append(labels.cpu().numpy())

    targets = np.vstack(all_targets)
    preds = np.vstack(all_preds)
    macro_auc, per_class_auc = compute_macro_auc(targets, preds)
    return total_loss / len(dataloader.dataset), macro_auc, per_class_auc, targets, preds

# %% [markdown]
# ## 9. 5-Fold Cross Validation (Tri-Plane Late Fusion, Unweighted BCE)

# %%
oof_preds = np.zeros((len(cv_samples), len(TARGET_COLS)))
oof_targets = np.zeros((len(cv_samples), len(TARGET_COLS)))
fold_models = []
fold_histories = []

print("\n" + "="*70)
print("STARTING 5-FOLD CV — TRI-PLANE LATE-FUSION ENSEMBLE (UNWEIGHTED BCE)")
print("="*70)

for fold in range(5):
    val_idx = cv_fold_indices[fold]
    train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])

    print(f"\n>>> Fold {fold+1}/5: {len(train_idx)} Train | {len(val_idx)} Validation")

    train_fold = [cv_samples[i] for i in train_idx]
    val_fold = [cv_samples[i] for i in val_idx]

    train_loader = DataLoader(TriPlaneDataset(train_fold, transform=train_transforms),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TriPlaneDataset(val_fold), batch_size=BATCH_SIZE, shuffle=False)

    model = build_triplane_model(len(TARGET_COLS)).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    # Only the fusion head is trainable — all three backbones are frozen
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=LR, weight_decay=1e-4)

    # 3-epoch linear warmup + cosine decay
    warmup_epochs = 3
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, EPOCHS - warmup_epochs))
        return max(1e-3, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_loss = float("inf")
    best_macro_auc = 0.0
    patience_counter = 0
    best_weights = None

    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_macro_auc, _, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_macro_auc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_macro_auc = val_macro_auc
            patience_counter = 0
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"  Early stop at Epoch {epoch} | Best Val Loss: {best_val_loss:.4f} | Val Macro-AUC: {best_macro_auc:.4f}")
            break

    model.load_state_dict(best_weights)
    _, fold_auc, _, val_targets, val_preds = evaluate(model, val_loader, criterion, DEVICE)
    oof_preds[val_idx] = val_preds
    oof_targets[val_idx] = val_targets
    fold_models.append(model)
    fold_histories.append(history)
    print(f"  [Fold {fold+1} Done] Final OOF Macro ROC-AUC: {fold_auc:.4f}")

oof_macro_auc, oof_per_class = compute_macro_auc(oof_targets, oof_preds)
print("\n" + "="*70)
print(f"OVERALL 5-FOLD OOF MACRO ROC-AUC (Tri-Plane Late Fusion, UNWEIGHTED BCE): {oof_macro_auc:.4f}")
print("="*70)

# Training & Validation Curves
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), facecolor="#121212")
for fold_idx, h in enumerate(fold_histories):
    axes[0].plot(h["val_loss"], label=f"Fold {fold_idx+1} Val Loss", alpha=0.85)
    axes[1].plot(h["val_auc"], label=f"Fold {fold_idx+1} Val AUC", alpha=0.85)

axes[0].set_title("Validation Loss across Epochs (Tri-Plane Ensemble)", color="white", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Epoch", color="white")
axes[0].set_ylabel("BCE Loss", color="white")
axes[0].legend(facecolor="#222222", edgecolor="#444444", labelcolor="white")
axes[0].grid(True, alpha=0.2)

axes[1].set_title("Validation Macro ROC-AUC across Epochs (Tri-Plane Ensemble)", color="white", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Epoch", color="white")
axes[1].set_ylabel("Macro ROC-AUC", color="white")
axes[1].legend(facecolor="#222222", edgecolor="#444444", labelcolor="white")
axes[1].grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig(OUT_DIR / "triplane_learning_curves.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 10. Holdout Test Evaluation & Dual-Panel ROC Curves

# %%
test_loader = DataLoader(TriPlaneDataset(test_samples), batch_size=BATCH_SIZE, shuffle=False)
test_targets = np.array([s["labels"] for s in test_samples])

# 5-Fold Ensemble Prediction on untouched test studies
ensemble_preds = np.zeros((len(test_samples), len(TARGET_COLS)))
for model in fold_models:
    model.eval()
    with torch.no_grad():
        preds = []
        for imgs_dict, _, _ in test_loader:
            imgs_device = {k: v.to(DEVICE) for k, v in imgs_dict.items()}
            probs = torch.sigmoid(model(imgs_device)).cpu().numpy()
            preds.append(probs)
        ensemble_preds += np.vstack(preds) / len(fold_models)

test_macro_auc, test_per_class = compute_macro_auc(test_targets, ensemble_preds)

# Summary Metrics Table
summary_data = []
for i, col in enumerate(TARGET_COLS):
    summary_data.append({
        "Pathology": col,
        "OOF Positives": f"{int(oof_targets[:, i].sum())}/{len(cv_samples)}",
        "OOF ROC-AUC": round(oof_per_class[i], 4),
        "Test Positives": f"{int(test_targets[:, i].sum())}/{len(test_samples)}",
        "Test ROC-AUC": round(test_per_class[i], 4),
    })

df_metrics = pd.DataFrame(summary_data)
print("\n" + "="*75 + "\nPER-CLASS BENCHMARK PERFORMANCE TABLE (TRI-PLANE LATE FUSION)\n" + "="*75)
print(df_metrics.to_string(index=False))
print("="*75)
print(f"5-Fold OOF Macro ROC-AUC:      {oof_macro_auc:.4f}")
print(f"Holdout Test Macro ROC-AUC:    {test_macro_auc:.4f}")
print("="*75)

# Unified Dual-Panel ROC Curve Graph
fig, (ax_oof, ax_test) = plt.subplots(1, 2, figsize=(22, 9.5), facecolor="#121212")
class_colors = sns.color_palette("tab20", n_colors=len(TARGET_COLS))

# Panel 1: OOF ROC Curves
ax_oof.set_facecolor("#121212")
for c_idx, col_name in enumerate(TARGET_COLS):
    y_true = oof_targets[:, c_idx]
    y_pred = oof_preds[:, c_idx]
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = oof_per_class[c_idx]
        ax_oof.plot(fpr, tpr, color=class_colors[c_idx], lw=2.0, alpha=0.9,
                    label=f"{col_name:<18} (AUC = {auc_val:.3f})")

y_t_oof_all = oof_targets.ravel()
y_p_oof_all = oof_preds.ravel()
fpr_oof_all, tpr_oof_all, _ = roc_curve(y_t_oof_all, y_p_oof_all)
micro_oof_auc = roc_auc_score(y_t_oof_all, y_p_oof_all)

ax_oof.plot(fpr_oof_all, tpr_oof_all, color="#00FFAA", linestyle="-", lw=3.5,
            label=f">> Macro OOF: {oof_macro_auc:.3f} (Micro: {micro_oof_auc:.3f})")
ax_oof.plot([0, 1], [0, 1], color="#555555", linestyle="--", lw=1.5, label="Random Chance (AUC = 0.500)")

ax_oof.set_title(f"5-Fold OOF ROC Curves — Tri-Plane Ensemble (Macro AUC = {oof_macro_auc:.4f})",
                 fontsize=13.5, color="white", fontweight="bold", pad=12)
ax_oof.set_xlabel("False Positive Rate (1 - Specificity)", color="white", fontsize=11.5)
ax_oof.set_ylabel("True Positive Rate (Sensitivity)", color="white", fontsize=11.5)
ax_oof.grid(True, linestyle="--", alpha=0.25)
ax_oof.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=8.8)

# Panel 2: Holdout Test ROC Curves
ax_test.set_facecolor("#121212")
for c_idx, col_name in enumerate(TARGET_COLS):
    y_true = test_targets[:, c_idx]
    y_pred = ensemble_preds[:, c_idx]
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = test_per_class[c_idx]
        ax_test.plot(fpr, tpr, color=class_colors[c_idx], lw=2.0, alpha=0.9,
                     label=f"{col_name:<18} (AUC = {auc_val:.3f})")
    else:
        ax_test.plot([], [], color=class_colors[c_idx], lw=1.5, linestyle=":",
                     label=f"{col_name:<18} (Single-Class)")

y_t_test_all = test_targets.ravel()
y_p_test_all = ensemble_preds.ravel()
fpr_test_all, tpr_test_all, _ = roc_curve(y_t_test_all, y_p_test_all)
micro_test_auc = roc_auc_score(y_t_test_all, y_p_test_all)

ax_test.plot(fpr_test_all, tpr_test_all, color="#FFB800", linestyle="-", lw=3.5,
             label=f">> Macro Test: {test_macro_auc:.3f} (Micro: {micro_test_auc:.3f})")
ax_test.plot([0, 1], [0, 1], color="#555555", linestyle="--", lw=1.5, label="Random Chance (AUC = 0.500)")

ax_test.set_title(f"Holdout Test ROC Curves — Tri-Plane Ensemble (Macro AUC = {test_macro_auc:.4f})",
                  fontsize=13.5, color="white", fontweight="bold", pad=12)
ax_test.set_xlabel("False Positive Rate (1 - Specificity)", color="white", fontsize=11.5)
ax_test.set_ylabel("True Positive Rate (Sensitivity)", color="white", fontsize=11.5)
ax_test.grid(True, linestyle="--", alpha=0.25)
ax_test.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=8.8)

plt.tight_layout()
plt.savefig(OUT_DIR / "triplane_unified_roc_curve.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 11. 12×12 Multilabel Confusion Matrix (Standard 0.50 Threshold)

# %%
y_true = oof_targets.astype(float)
y_pred_bin = (oof_preds >= 0.5).astype(float)

cm_12x12 = y_pred_bin.T @ y_true
col_totals = y_true.sum(axis=0, keepdims=True)
cm_norm = cm_12x12 / np.maximum(col_totals, 1.0)

annot_labels = np.empty((len(TARGET_COLS), len(TARGET_COLS)), dtype=object)
for i in range(len(TARGET_COLS)):
    for j in range(len(TARGET_COLS)):
        count = int(cm_12x12[i, j])
        pct = cm_norm[i, j]
        if count > 0:
            annot_labels[i, j] = f"{count}\n({pct:.0%})"
        else:
            annot_labels[i, j] = "0"

fig, ax = plt.subplots(figsize=(14, 11), facecolor="#121212")
ax.set_facecolor("#121212")

cbar_kws = {"label": "Fraction of True Positives per Class (Sensitivity on Diagonal)"}
sns.heatmap(cm_norm, annot=annot_labels, fmt="", cmap="Blues", cbar=True, ax=ax,
            vmin=0.0, vmax=1.0, cbar_kws=cbar_kws,
            annot_kws={"size": 9.5, "fontweight": "bold", "color": "white"})

cbar = ax.collections[0].colorbar
cbar.ax.yaxis.label.set_color("white")
cbar.ax.yaxis.label.set_size(11)
cbar.ax.tick_params(colors="white")

ax.set_title(f"12x12 Multilabel Confusion Matrix — Tri-Plane Ensemble (Standard 0.50 Threshold | OOF Macro AUC: {oof_macro_auc:.4f})\n"
             f"Main Diagonal = True Positives (Per-Class Sensitivity) | Off-Diagonal = Cross-Label Co-predictions",
             color="white", fontsize=12.5, fontweight="bold", pad=14)

ax.set_ylabel("PREDICTED LABELS", color="white", fontsize=13, fontweight="bold", labelpad=12)
ax.set_xlabel("TRUE LABELS", color="white", fontsize=13, fontweight="bold", labelpad=12)

ax.set_yticklabels(TARGET_COLS, rotation=0, color="white", fontsize=10.5, fontweight="bold")
ax.set_xticklabels(TARGET_COLS, rotation=45, ha="right", color="white", fontsize=10.5, fontweight="bold")
ax.tick_params(colors="white")

plt.tight_layout()
plt.savefig(OUT_DIR / "triplane_12x12_confusion_matrix.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

print(f"\nAll Tri-Plane Late-Fusion benchmark evaluations completed successfully!")
