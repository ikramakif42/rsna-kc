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
# # Tri-Plane Ensemble Research Master Benchmark (`ens_benchmark.py`)
#
# **Context & Ground Truth (referencing `ens_plan.md`):**
# - In `temp-res-3`, decoupled single planes demonstrated clear anatomical specialization:
#   - **Coronal Dominates:** ACL (0.698), Medial Meniscus (0.658), Fracture (0.733).
#   - **Axial Dominates:** Lateral Meniscus (0.702), Lateral OA (0.789), Effusion (0.710).
#   - **Sagittal Dominates:** Medial OA (0.752), PF OA (0.701), Contusion (0.741), Baker's (0.682).
# - **The Equal-Weights Paradox:** Equal-weight averaging scored **0.6588 OOF / 0.6974 Test**,
#   drastically outperforming unconstrained logistic regression stacking (which suffered from
#   negative-weight overfitting on small $N=39$ sample folds).
#
# **Ensembling Strategies Evaluated in this Master Benchmark:**
# 1. **Baseline 1:** Single Sagittal Standalone
# 2. **Baseline 2:** Single Coronal Standalone
# 3. **Baseline 3:** Single Axial Standalone
# 4. **Method 1:** Equal-Weight Probability Average ($\frac{1}{3} \sum p_k$)
# 5. **Method 2:** Equal-Weight Logit Average ($\sigma(\frac{1}{3} \sum \ell_k)$)
# 6. **Method 3:** Percentile Rank Averaging (eliminates plane-to-plane calibration shifts)
# 7. **Method 4:** Geometric Mean Probability ($\sqrt[3]{p_1 p_2 p_3}$)
# 8. **Method 5:** Anatomical Hard-Masked Routing (zeros out verified blind planes per disease)
# 9. **Method 6:** Constrained Simplex Probability Stacking ($w_k \ge 0, \sum w_k = 1$ with shrinkage to $\frac{1}{3}$)
# 10. **Method 7:** Constrained Non-Negative Logit Stacking ($w_k \ge 0$ with calibrated intercept $\beta_0$)
# 11. **Method 8:** Unconstrained L2 Logit Stacking (MRNet baseline)
# 12. **Method 9:** Unconstrained L2 Probability Stacking (MRNet baseline)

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
from sklearn.linear_model import LogisticRegression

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

# Dark mode theme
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
# ## 1. Configuration & Paths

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

PLANES = ["Sagittal", "Coronal", "Axial"]

WINDOW_PARAMS = {
    "FS":   {"R": (33, 60), "G": (60, 80), "B": (80, 97)},
    "NoFS": {"R": (30, 55), "G": (55, 77), "B": (77, 95)},
}

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 20
PATIENCE = 5
LR = 5e-4

# %% [markdown]
# ## 2. Volume Loading & Tri-Plane Data Precomputation

# %%
def load_series_volume(series_path):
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
    plane_series = study_series_df[study_series_df["Anatomical_Plane"] == plane]
    if len(plane_series) == 0:
        return None, None
    fs_series = plane_series[plane_series["Fluid_Sensitive"] == 1]
    if len(fs_series) > 0:
        return fs_series.iloc[0]["SeriesInstanceUID"], True
    else:
        return plane_series.iloc[0]["SeriesInstanceUID"], bool(plane_series.iloc[0]["Fluid_Sensitive"])


train_df = pd.read_csv(TRAIN_CSV)
series_df = pd.read_csv(SERIES_CSV)
gold_df = train_df[train_df[TARGET_COLS[0]].notna()].copy().reset_index(drop=True)

gold_samples = []
for _, row in tqdm(gold_df.iterrows(), total=len(gold_df), desc="Precomputing Tri-Plane Data"):
    study_uid = row["StudyInstanceUID"]
    study_series = series_df[series_df["StudyInstanceUID"] == study_uid]
    labels = row[TARGET_COLS].values.astype(np.float32)

    sample = {"StudyInstanceUID": study_uid, "labels": labels}
    all_planes_ok = True

    for plane in PLANES:
        series_uid, is_fs = select_best_series(study_series, plane)
        if series_uid is None:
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
        plane_key = plane.lower()
        sample[f"{plane_key}_image"] = rgb_img
        sample[f"{plane_key}_r"] = r_ch
        sample[f"{plane_key}_g"] = g_ch
        sample[f"{plane_key}_b"] = b_ch
        sample[f"{plane_key}_is_fs"] = is_fs

    if all_planes_ok:
        gold_samples.append(sample)

print(f"Loaded {len(gold_samples)} gold studies with complete tri-plane coverage.")

# %% [markdown]
# ## 3. Tri-Plane 2.5D Tissue-Windowed Visualisation (FS vs. Non-FS × 3 Planes × 2 Patients)

# %%
vis_patient_1 = gold_samples[0]
vis_patient_2 = gold_samples[min(1, len(gold_samples) - 1)]

for s in gold_samples[1:]:
    if s.get("sagittal_is_fs") != vis_patient_1.get("sagittal_is_fs"):
        vis_patient_2 = s
        break

vis_patients = [("Patient 1", vis_patient_1), ("Patient 2", vis_patient_2)]

for patient_label, sample in vis_patients:
    fs_status = "FS" if sample.get("sagittal_is_fs", True) else "Non-FS"
    fig, axes = plt.subplots(3, 5, figsize=(25, 14), facecolor="#121212")
    fig.suptitle(f"{patient_label} ({fs_status}) — Tri-Plane Tissue-Windowed 2.5D AIP\nUID: {sample['StudyInstanceUID'][:32]}...",
                 fontsize=14, color="white", fontweight="bold", y=0.99)
    col_titles = ["R — Muscle\n[Grayscale]", "G — Bone\n[Grayscale]", "B — Cart./Fluid\n[Grayscale]",
                  "Combined RGB\n(Composite)", "Raw Central Slice\n(Grayscale)"]

    for row_idx, plane in enumerate(["sagittal", "coronal", "axial"]):
        plane_rgb = sample.get(f"{plane}_image")
        r_ch = sample.get(f"{plane}_r")
        g_ch = sample.get(f"{plane}_g")
        b_ch = sample.get(f"{plane}_b")

        axes[row_idx, 0].imshow(r_ch, cmap="gray")
        axes[row_idx, 1].imshow(g_ch, cmap="gray")
        axes[row_idx, 2].imshow(b_ch, cmap="gray")
        axes[row_idx, 3].imshow(plane_rgb)
        raw_norm = np.clip((r_ch - r_ch.min()) / (r_ch.max() - r_ch.min() + 1e-5), 0, 1)
        axes[row_idx, 4].imshow(raw_norm, cmap="gray")

        plane_fs = "FS" if sample.get(f"{plane}_is_fs", True) else "Non-FS"
        axes[row_idx, 0].set_ylabel(f"{plane.capitalize()} ({plane_fs})", color="white", fontsize=12, fontweight="bold", labelpad=10)

        for c in range(5):
            if row_idx == 0:
                axes[row_idx, c].set_title(col_titles[c], color="white", fontsize=10.5, pad=6, fontweight="bold")
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])
            for sp in axes[row_idx, c].spines.values():
                sp.set_color("#444444")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_DIR / f"ens_triplane_{patient_label.replace(' ', '_').lower()}.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

# %% [markdown]
# ## 4. Multi-Label Stratified Splits (Zero Leakage, Seed 42)

# %%
def multilabel_stratified_split(labels, n_splits=5, seed=42):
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
initial_splits = multilabel_stratified_split(all_labels, n_splits=6, seed=42)
test_idx = initial_splits[0]
cv_idx = np.concatenate(initial_splits[1:])

test_samples = [gold_samples[i] for i in test_idx]
cv_samples = [gold_samples[i] for i in cv_idx]
cv_labels = np.array([s["labels"] for s in cv_samples])

cv_fold_indices = multilabel_stratified_split(cv_labels, n_splits=5, seed=42)
assert len(set(test_idx).intersection(set(cv_idx))) == 0, "DATA LEAKAGE DETECTED!"
print(f"Stratification complete: {len(cv_samples)} CV studies | {len(test_samples)} Holdout Test studies.")

# %% [markdown]
# ## 5. Single-Plane Dataset & Dedicated Model Architecture

# %%
class SinglePlaneDataset(Dataset):
    def __init__(self, samples, plane="sagittal", transform=None):
        self.samples = samples
        self.plane = plane.lower()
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


class SinglePlaneModel(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        for p in base.parameters():
            p.requires_grad = False
        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features * 2, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        gap = torch.mean(x, dim=(2, 3))
        gmp = torch.amax(x, dim=(2, 3))
        fused = torch.cat([gap, gmp], dim=1)
        return self.head(fused)

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()
        return self

train_transforms = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

# %% [markdown]
# ## 6. Training & Evaluation Helper Functions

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
def evaluate_plane(model, dataloader, criterion, device):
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

# %% [markdown]
# ## 7. Stage 1: Decoupled Independent Training of Standalone Planes (5-Fold CV)
#
# Trains Sagittal, Coronal, and Axial models independently to extract uncontaminated predictions.

# %%
plane_oof_probs = {p: np.zeros((len(cv_samples), len(TARGET_COLS))) for p in PLANES}
plane_oof_logits = {p: np.zeros((len(cv_samples), len(TARGET_COLS))) for p in PLANES}
plane_test_probs = {p: np.zeros((len(test_samples), len(TARGET_COLS))) for p in PLANES}
plane_test_logits = {p: np.zeros((len(test_samples), len(TARGET_COLS))) for p in PLANES}

test_targets = np.array([s["labels"] for s in test_samples])
cv_targets = np.array([s["labels"] for s in cv_samples])

warmup_epochs = 3
def lr_lambda(epoch):
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, EPOCHS - warmup_epochs))
    return max(1e-3, 0.5 * (1.0 + np.cos(np.pi * progress)))

print("\n" + "="*75 + "\nSTAGE 1: INDEPENDENT STANDALONE PLANE TRAINING\n" + "="*75)

for plane in PLANES:
    print(f"\n--- Training Standalone Plane: {plane.upper()} ---")
    fold_test_probs = []
    fold_test_logits = []

    for fold in range(5):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])

        train_fold = [cv_samples[i] for i in train_idx]
        val_fold = [cv_samples[i] for i in val_idx]

        train_loader = DataLoader(SinglePlaneDataset(train_fold, plane=plane, transform=train_transforms), batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(SinglePlaneDataset(val_fold, plane=plane), batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(SinglePlaneDataset(test_samples, plane=plane), batch_size=BATCH_SIZE, shuffle=False)

        model = SinglePlaneModel(num_classes=len(TARGET_COLS)).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        best_val_loss = float("inf")
        best_macro_auc = 0.0
        patience_counter = 0
        best_weights = None

        for epoch in range(1, EPOCHS + 1):
            tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            val_loss, val_auc, _, _, _, _ = evaluate_plane(model, val_loader, criterion, DEVICE)
            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_macro_auc = val_auc
                patience_counter = 0
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                break

        model.load_state_dict(best_weights)
        _, fold_auc, _, _, val_log, val_pr = evaluate_plane(model, val_loader, criterion, DEVICE)
        plane_oof_probs[plane][val_idx] = val_pr
        plane_oof_logits[plane][val_idx] = val_log

        _, _, _, _, t_log, t_pr = evaluate_plane(model, test_loader, criterion, DEVICE)
        fold_test_probs.append(t_pr)
        fold_test_logits.append(t_log)
        print(f"  [{plane} Fold {fold+1}/5] Best Val Loss: {best_val_loss:.4f} | Val AUC: {fold_auc:.4f}")

    plane_test_probs[plane] = np.mean(fold_test_probs, axis=0)
    plane_test_logits[plane] = np.mean(fold_test_logits, axis=0)

    p_oof_auc, _ = compute_macro_auc(cv_targets, plane_oof_probs[plane])
    p_test_auc, _ = compute_macro_auc(test_targets, plane_test_probs[plane])
    print(f">> {plane.upper()} STANDALONE: 5-Fold OOF AUC = {p_oof_auc:.4f} | Holdout Test AUC = {p_test_auc:.4f}")

# %% [markdown]
# ## 8. Stage 2: Comprehensive Multi-Strategy Ensemble Suite
#
# Tests all candidate ensembling methodologies:
# - **Method 1:** Equal-Weight Probability Average
# - **Method 2:** Equal-Weight Logit Average
# - **Method 3:** Percentile Rank Averaging
# - **Method 4:** Geometric Mean Probability Averaging
# - **Method 5:** Anatomical Hard-Masked Routing (Anatomy-guided masking)
# - **Method 6:** Constrained Simplex Probability Stacking (Softmax, $w \ge 0, \sum w = 1$)
# - **Method 7:** Constrained Non-Negative Logit Stacking (Softplus, $w \ge 0$)
# - **Method 8:** Unconstrained L2 Logit Stacking (MRNet baseline)
# - **Method 9:** Unconstrained L2 Probability Stacking (MRNet baseline)

# %%
ensemble_registry = {}

# --- Method 1: Equal-Weight Probability Average ---
eq_prob_oof = np.mean([plane_oof_probs[p] for p in PLANES], axis=0)
eq_prob_test = np.mean([plane_test_probs[p] for p in PLANES], axis=0)
oof_auc, oof_per_class = compute_macro_auc(cv_targets, eq_prob_oof)
test_auc, test_per_class = compute_macro_auc(test_targets, eq_prob_test)
ensemble_registry["Equal-Weight Prob Average"] = {
    "oof_preds": eq_prob_oof, "test_preds": eq_prob_test,
    "oof_auc": oof_auc, "test_auc": test_auc, "per_class": oof_per_class, "params": 0
}

# --- Method 2: Equal-Weight Logit Average ---
eq_logit_oof = 1.0 / (1.0 + np.exp(-np.mean([plane_oof_logits[p] for p in PLANES], axis=0)))
eq_logit_test = 1.0 / (1.0 + np.exp(-np.mean([plane_test_logits[p] for p in PLANES], axis=0)))
oof_auc, oof_per_class = compute_macro_auc(cv_targets, eq_logit_oof)
test_auc, test_per_class = compute_macro_auc(test_targets, eq_logit_test)
ensemble_registry["Equal-Weight Logit Average"] = {
    "oof_preds": eq_logit_oof, "test_preds": eq_logit_test,
    "oof_auc": oof_auc, "test_auc": test_auc, "per_class": oof_per_class, "params": 0
}

# --- Method 3: Percentile Rank Averaging ---
def to_percentile_ranks(matrix):
    ranks = np.zeros_like(matrix)
    for c in range(matrix.shape[1]):
        ranks[:, c] = pd.Series(matrix[:, c]).rank(pct=True).values
    return ranks

rank_oof = np.mean([to_percentile_ranks(plane_oof_probs[p]) for p in PLANES], axis=0)
rank_test = np.mean([to_percentile_ranks(plane_test_probs[p]) for p in PLANES], axis=0)
oof_auc, oof_per_class = compute_macro_auc(cv_targets, rank_oof)
test_auc, test_per_class = compute_macro_auc(test_targets, rank_test)
ensemble_registry["Percentile Rank Average"] = {
    "oof_preds": rank_oof, "test_preds": rank_test,
    "oof_auc": oof_auc, "test_auc": test_auc, "per_class": oof_per_class, "params": 0
}

# --- Method 4: Geometric Mean Probability Averaging ---
# eps protection against zero
eps = 1e-6
geom_oof = np.exp(np.mean([np.log(np.clip(plane_oof_probs[p], eps, 1.0)) for p in PLANES], axis=0))
geom_test = np.exp(np.mean([np.log(np.clip(plane_test_probs[p], eps, 1.0)) for p in PLANES], axis=0))
oof_auc, oof_per_class = compute_macro_auc(cv_targets, geom_oof)
test_auc, test_per_class = compute_macro_auc(test_targets, geom_test)
ensemble_registry["Geometric Mean Prob"] = {
    "oof_preds": geom_oof, "test_preds": geom_test,
    "oof_auc": oof_auc, "test_auc": test_auc, "per_class": oof_per_class, "params": 0
}

# --- Method 5: Anatomical Hard-Masked Routing ---
# Grounded in empirical specialization from ens_plan.md Section 3:
# Masks out verified blind planes per disease:
ANATOMICAL_MASKS = {
    # Pathology: (Sagittal, Coronal, Axial)
    'ACL':              (1.0, 1.0, 0.0),  # Coronal (0.698) + Sag (0.617), Drop Axial (0.386)
    'MCL':              (1.0, 0.0, 1.0),  # Axial (0.694) + Sag (0.619), Drop Coronal (0.435)
    'Medial Meniscus':  (1.0, 1.0, 0.0),  # Coronal (0.658) + Sag (0.473), Drop Axial (0.451)
    'Lateral Meniscus': (1.0, 0.0, 1.0),  # Axial (0.702) + Sag (0.586), Drop Coronal (0.561)
    'Medial OA':        (1.0, 0.0, 1.0),  # Sagittal (0.752) + Axial (0.686), Drop Coronal (0.607)
    'Lateral OA':       (0.0, 1.0, 1.0),  # Axial (0.789) + Coronal (0.733), Drop Sagittal (0.383)
    'PF OA':            (1.0, 0.0, 1.0),  # Sagittal (0.701) + Axial (0.595), Drop Coronal (0.527)
    'Effusion':         (1.0, 0.0, 1.0),  # Axial (0.710) + Sag (0.617), Drop Coronal (0.490)
    'Synovitis':        (1.0, 0.0, 1.0),  # Axial (0.577) + Sag (0.550), Drop Coronal (0.480)
    "Baker's":          (1.0, 1.0, 0.0),  # Sagittal (0.682) + Coronal (0.674), Drop Axial (0.500)
    'Contusion':        (1.0, 1.0, 0.0),  # Sagittal (0.741) + Coronal (0.699), Drop Axial (0.473)
    'Fracture':         (0.0, 1.0, 1.0),  # Coronal (0.733) + Axial (0.576), Drop Sagittal (0.551)
}

mask_oof = np.zeros_like(eq_prob_oof)
mask_test = np.zeros_like(eq_prob_test)

for c_idx, col in enumerate(TARGET_COLS):
    mask = np.array(ANATOMICAL_MASKS[col])  # (3,)
    active_weights = mask / mask.sum()
    mask_oof[:, c_idx] = sum(active_weights[p_idx] * plane_oof_probs[p][:, c_idx] for p_idx, p in enumerate(PLANES))
    mask_test[:, c_idx] = sum(active_weights[p_idx] * plane_test_probs[p][:, c_idx] for p_idx, p in enumerate(PLANES))

oof_auc, oof_per_class = compute_macro_auc(cv_targets, mask_oof)
test_auc, test_per_class = compute_macro_auc(test_targets, mask_test)
ensemble_registry["Anatomical Hard Routing"] = {
    "oof_preds": mask_oof, "test_preds": mask_test,
    "oof_auc": oof_auc, "test_auc": test_auc, "per_class": oof_per_class, "params": 0
}

# --- Method 6: Constrained Simplex Probability Stacking (PyTorch Softmax) ---
class SimplexProbabilityStacker(nn.Module):
    def __init__(self):
        super().__init__()
        # Initialized to zeros -> softmax is exactly [1/3, 1/3, 1/3]
        self.raw_weights = nn.Parameter(torch.zeros(3))
    def forward(self, x):
        w = F.softmax(self.raw_weights, dim=0)
        return torch.sum(x * w, dim=-1)

simplex_oof = np.zeros_like(eq_prob_oof)
simplex_test = np.zeros_like(eq_prob_test)
simplex_weights = np.zeros((len(TARGET_COLS), 3))

for c in range(len(TARGET_COLS)):
    y_cv_t = torch.tensor(cv_targets[:, c], dtype=torch.float32)
    X_cv_t = torch.tensor(np.column_stack([plane_oof_probs[p][:, c] for p in PLANES]), dtype=torch.float32)
    X_test_t = torch.tensor(np.column_stack([plane_test_probs[p][:, c] for p in PLANES]), dtype=torch.float32)

    # 5-fold cross-validated out-of-fold prediction
    for fold in range(5):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])

        model_s = SimplexProbabilityStacker()
        opt = torch.optim.Adam(model_s.parameters(), lr=0.05, weight_decay=1e-2)
        X_tr, y_tr = X_cv_t[train_idx], y_cv_t[train_idx]
        X_va = X_cv_t[val_idx]

        for _ in range(100):
            opt.zero_grad()
            pred = torch.clamp(model_s(X_tr), 1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(pred, y_tr)
            loss.backward()
            opt.step()

        with torch.no_grad():
            simplex_oof[val_idx, c] = model_s(X_va).numpy()

    # Fit on all CV data for test prediction & weight inspection
    full_model_s = SimplexProbabilityStacker()
    opt_full = torch.optim.Adam(full_model_s.parameters(), lr=0.05, weight_decay=1e-2)
    for _ in range(100):
        opt_full.zero_grad()
        pred = torch.clamp(full_model_s(X_cv_t), 1e-6, 1.0 - 1e-6)
        loss = F.binary_cross_entropy(pred, y_cv_t)
        loss.backward()
        opt_full.step()

    with torch.no_grad():
        simplex_test[:, c] = full_model_s(X_test_t).numpy()
        simplex_weights[c] = F.softmax(full_model_s.raw_weights, dim=0).numpy()

oof_auc, oof_per_class = compute_macro_auc(cv_targets, simplex_oof)
test_auc, test_per_class = compute_macro_auc(test_targets, simplex_test)
ensemble_registry["Constrained Simplex Prob"] = {
    "oof_preds": simplex_oof, "test_preds": simplex_test,
    "oof_auc": oof_auc, "test_auc": test_auc, "per_class": oof_per_class, "params": 36,
    "weights": simplex_weights
}

# --- Method 7: Constrained Non-Negative Logit Stacking (Softplus) ---
class ConstrainedLogitStacker(nn.Module):
    def __init__(self):
        super().__init__()
        # Initialized to zeros -> softplus(0) ~ 0.693 positive weight
        self.raw_weights = nn.Parameter(torch.zeros(3))
        self.bias = nn.Parameter(torch.zeros(1))
    def forward(self, logits):
        w = F.softplus(self.raw_weights)
        return torch.sum(logits * w, dim=-1) + self.bias

c_logit_oof = np.zeros_like(eq_prob_oof)
c_logit_test = np.zeros_like(eq_prob_test)
c_logit_weights = np.zeros((len(TARGET_COLS), 3))

for c in range(len(TARGET_COLS)):
    y_cv_t = torch.tensor(cv_targets[:, c], dtype=torch.float32)
    X_cv_t = torch.tensor(np.column_stack([plane_oof_logits[p][:, c] for p in PLANES]), dtype=torch.float32)
    X_test_t = torch.tensor(np.column_stack([plane_test_logits[p][:, c] for p in PLANES]), dtype=torch.float32)

    for fold in range(5):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])

        model_cl = ConstrainedLogitStacker()
        opt = torch.optim.Adam(model_cl.parameters(), lr=0.05, weight_decay=1e-2)
        X_tr, y_tr = X_cv_t[train_idx], y_cv_t[train_idx]
        X_va = X_cv_t[val_idx]

        for _ in range(100):
            opt.zero_grad()
            logits_pred = model_cl(X_tr)
            loss = F.binary_cross_entropy_with_logits(logits_pred, y_tr)
            loss.backward()
            opt.step()

        with torch.no_grad():
            c_logit_oof[val_idx, c] = torch.sigmoid(model_cl(X_va)).numpy()

    full_cl = ConstrainedLogitStacker()
    opt_full = torch.optim.Adam(full_cl.parameters(), lr=0.05, weight_decay=1e-2)
    for _ in range(100):
        opt_full.zero_grad()
        loss = F.binary_cross_entropy_with_logits(full_cl(X_cv_t), y_cv_t)
        loss.backward()
        opt_full.step()

    with torch.no_grad():
        c_logit_test[:, c] = torch.sigmoid(full_cl(X_test_t)).numpy()
        c_logit_weights[c] = F.softplus(full_cl.raw_weights).numpy()

oof_auc, oof_per_class = compute_macro_auc(cv_targets, c_logit_oof)
test_auc, test_per_class = compute_macro_auc(test_targets, c_logit_test)
ensemble_registry["Constrained Logit Stack"] = {
    "oof_preds": c_logit_oof, "test_preds": c_logit_test,
    "oof_auc": oof_auc, "test_auc": test_auc, "per_class": oof_per_class, "params": 48,
    "weights": c_logit_weights
}

# --- Method 8 & 9: Unconstrained Logit & Probability Stacking (MRNet Baseline) ---
def run_unconstrained_stacking(mode="logit"):
    un_oof = np.zeros_like(eq_prob_oof)
    un_test = np.zeros_like(eq_prob_test)
    for c in range(len(TARGET_COLS)):
        y_cv_c = cv_targets[:, c]
        X_cv_c = np.column_stack([plane_oof_logits[p][:, c] if mode=="logit" else plane_oof_probs[p][:, c] for p in PLANES])
        X_test_c = np.column_stack([plane_test_logits[p][:, c] if mode=="logit" else plane_test_probs[p][:, c] for p in PLANES])

        for fold in range(5):
            val_idx = cv_fold_indices[fold]
            train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])
            X_tr, y_tr = X_cv_c[train_idx], y_cv_c[train_idx]
            X_va = X_cv_c[val_idx]

            if len(np.unique(y_tr)) < 2:
                un_oof[val_idx, c] = 0.5
                continue
            clf = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)
            clf.fit(X_tr, y_tr)
            un_oof[val_idx, c] = clf.predict_proba(X_va)[:, 1]

        if len(np.unique(y_cv_c)) >= 2:
            full_clf = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)
            full_clf.fit(X_cv_c, y_cv_c)
            un_test[:, c] = full_clf.predict_proba(X_test_c)[:, 1]
        else:
            un_test[:, c] = 0.5
    oof_a, oof_pc = compute_macro_auc(cv_targets, un_oof)
    test_a, test_pc = compute_macro_auc(test_targets, un_test)
    return {"oof_preds": un_oof, "test_preds": un_test, "oof_auc": oof_a, "test_auc": test_a, "per_class": oof_pc, "params": 48}

ensemble_registry["Unconstrained Logit Stack"] = run_unconstrained_stacking("logit")
ensemble_registry["Unconstrained Prob Stack"] = run_unconstrained_stacking("prob")

# %% [markdown]
# ## 9. Master Comparison Leaderboard & Per-Class Table

# %%
sag_oof_auc, sag_pc = compute_macro_auc(cv_targets, plane_oof_probs["Sagittal"])
cor_oof_auc, cor_pc = compute_macro_auc(cv_targets, plane_oof_probs["Coronal"])
axi_oof_auc, axi_pc = compute_macro_auc(cv_targets, plane_oof_probs["Axial"])

sag_t_auc, _ = compute_macro_auc(test_targets, plane_test_probs["Sagittal"])
cor_t_auc, _ = compute_macro_auc(test_targets, plane_test_probs["Coronal"])
axi_t_auc, _ = compute_macro_auc(test_targets, plane_test_probs["Axial"])

leaderboard_data = [
    {"Model / Fusion Strategy": "1. Sagittal Standalone", "Trainable Params": 30732, "5-Fold OOF Macro-AUC": round(sag_oof_auc, 4), "Holdout Test Macro-AUC": round(sag_t_auc, 4)},
    {"Model / Fusion Strategy": "2. Coronal Standalone",  "Trainable Params": 30732, "5-Fold OOF Macro-AUC": round(cor_oof_auc, 4), "Holdout Test Macro-AUC": round(cor_t_auc, 4)},
    {"Model / Fusion Strategy": "3. Axial Standalone",    "Trainable Params": 30732, "5-Fold OOF Macro-AUC": round(axi_oof_auc, 4), "Holdout Test Macro-AUC": round(axi_t_auc, 4)},
    {"Model / Fusion Strategy": "4. Naive Concat (7680d)","Trainable Params": 92172, "5-Fold OOF Macro-AUC": 0.6295,                 "Holdout Test Macro-AUC": 0.6968},
]

for name, res in ensemble_registry.items():
    leaderboard_data.append({
        "Model / Fusion Strategy": f"Ensemble: {name}",
        "Trainable Params": res["params"],
        "5-Fold OOF Macro-AUC": round(res["oof_auc"], 4),
        "Holdout Test Macro-AUC": round(res["test_auc"], 4)
    })

df_leaderboard = pd.DataFrame(leaderboard_data).sort_values("5-Fold OOF Macro-AUC", ascending=False).reset_index(drop=True)

print("\n" + "="*95)
print("MASTER ENSEMBLE BENCHMARK LEADERBOARD (SORTED BY 5-FOLD OOF MACRO-AUC)")
print("="*95)
print(df_leaderboard.to_string(index=False))
print("="*95)

# Per-Class Master Table
best_ens_name = df_leaderboard.iloc[0]["Model / Fusion Strategy"].replace("Ensemble: ", "")
best_ens_res = ensemble_registry[best_ens_name]

per_class_rows = []
for i, col in enumerate(TARGET_COLS):
    per_class_rows.append({
        "Pathology": col,
        "Sag OOF": round(sag_pc[i], 3),
        "Cor OOF": round(cor_pc[i], 3),
        "Axi OOF": round(axi_pc[i], 3),
        "Eq Prob OOF": round(ensemble_registry["Equal-Weight Prob Average"]["per_class"][i], 3),
        "Anat Mask OOF": round(ensemble_registry["Anatomical Hard Routing"]["per_class"][i], 3),
        "Simplex OOF": round(ensemble_registry["Constrained Simplex Prob"]["per_class"][i], 3),
        "Leader OOF": round(best_ens_res["per_class"][i], 3),
    })

df_per_class_master = pd.DataFrame(per_class_rows)
print("\n" + "="*95)
print(f"PER-CLASS PERFORMANCE MATRIX (LEADER: {best_ens_name})")
print("="*95)
print(df_per_class_master.to_string(index=False))
print("="*95)

# %% [markdown]
# ## 10. Visualisation 1: Master Ensemble Leaderboard Bar Chart

# %%
fig, ax = plt.subplots(figsize=(16, 7), facecolor="#121212")
models_list = df_leaderboard["Model / Fusion Strategy"].tolist()
oof_scores = df_leaderboard["5-Fold OOF Macro-AUC"].tolist()
test_scores = df_leaderboard["Holdout Test Macro-AUC"].tolist()

x = np.arange(len(models_list))
width = 0.38

rects1 = ax.bar(x - width/2, oof_scores, width, label='5-Fold OOF Macro-AUC', color='#00FFAA', alpha=0.88)
rects2 = ax.bar(x + width/2, test_scores, width, label='Holdout Test Macro-AUC', color='#FFB800', alpha=0.88)

ax.set_ylabel('Macro ROC-AUC', color="white", fontsize=12)
ax.set_title(f'Master Ensembling Leaderboard Comparison (Leader: {best_ens_name})', color="white", fontsize=13.5, fontweight="bold", pad=14)
ax.set_xticks(x)
ax.set_xticklabels(models_list, rotation=35, ha="right", color="white", fontsize=9.5)
ax.legend(facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.2, axis="y")
ax.set_ylim(0.4, 0.82)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', color="white", fontsize=8.5, fontweight="bold")

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', color="#FFD700", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.savefig(OUT_DIR / "master_ensemble_leaderboard.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 11. Visualisation 2: Learned Simplex Weights Heatmap (Strictly Non-Negative)

# %%
fig, ax = plt.subplots(figsize=(10, 7), facecolor="#121212")
sns.heatmap(ensemble_registry["Constrained Simplex Prob"]["weights"], annot=True, fmt=".2f", cmap="Blues",
            xticklabels=PLANES, yticklabels=TARGET_COLS, ax=ax, cbar_kws={'label': 'Simplex Weight (w >= 0, sum=1)'},
            vmin=0.0, vmax=1.0, annot_kws={"size": 10, "fontweight": "bold"})
ax.set_title("Learned Simplex Fusion Weights: Constrained Probability Stacking\n(Strictly Non-Negative, Sums to 1.0 per Pathology)", color="white", fontsize=12, fontweight="bold", pad=12)
ax.set_xlabel("Anatomical Plane", color="white", fontsize=11)
ax.tick_params(colors="white")

plt.tight_layout()
plt.savefig(OUT_DIR / "constrained_simplex_weights_heatmap.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 12. Visualisation 3: Dual-Panel ROC Curves for the Master Champion

# %%
fig, (ax_oof, ax_test) = plt.subplots(1, 2, figsize=(22, 9.5), facecolor="#121212")
class_colors = sns.color_palette("tab20", n_colors=len(TARGET_COLS))

# Panel 1: OOF ROC Curves
ax_oof.set_facecolor("#121212")
for c_idx, col_name in enumerate(TARGET_COLS):
    y_true = cv_targets[:, c_idx]
    y_pred = best_ens_res["oof_preds"][:, c_idx]
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = best_ens_res["per_class"][c_idx]
        ax_oof.plot(fpr, tpr, color=class_colors[c_idx], lw=2.0, alpha=0.9, label=f"{col_name:<18} (AUC = {auc_val:.3f})")

y_t_oof_all = cv_targets.ravel()
y_p_oof_all = best_ens_res["oof_preds"].ravel()
fpr_oof_all, tpr_oof_all, _ = roc_curve(y_t_oof_all, y_p_oof_all)
micro_oof_auc = roc_auc_score(y_t_oof_all, y_p_oof_all)

ax_oof.plot(fpr_oof_all, tpr_oof_all, color="#00FFAA", linestyle="-", lw=3.5, label=f">> Macro OOF: {best_ens_res['oof_auc']:.3f} (Micro: {micro_oof_auc:.3f})")
ax_oof.plot([0, 1], [0, 1], color="#555555", linestyle="--", lw=1.5, label="Random Chance (0.500)")
ax_oof.set_title(f"5-Fold OOF ROC Curves — Champion: {best_ens_name} (Macro AUC = {best_ens_res['oof_auc']:.4f})", fontsize=13, color="white", fontweight="bold", pad=12)
ax_oof.set_xlabel("False Positive Rate", color="white", fontsize=11)
ax_oof.set_ylabel("True Positive Rate", color="white", fontsize=11)
ax_oof.grid(True, linestyle="--", alpha=0.25)
ax_oof.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=8.8)

# Panel 2: Holdout Test ROC Curves
ax_test.set_facecolor("#121212")
for c_idx, col_name in enumerate(TARGET_COLS):
    y_true = test_targets[:, c_idx]
    y_pred = best_ens_res["test_preds"][:, c_idx]
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = roc_auc_score(y_true, y_pred)
        ax_test.plot(fpr, tpr, color=class_colors[c_idx], lw=2.0, alpha=0.9, label=f"{col_name:<18} (AUC = {auc_val:.3f})")
    else:
        ax_test.plot([], [], color=class_colors[c_idx], lw=1.5, linestyle=":", label=f"{col_name:<18} (Single-Class)")

y_t_test_all = test_targets.ravel()
y_p_test_all = best_ens_res["test_preds"].ravel()
fpr_test_all, tpr_test_all, _ = roc_curve(y_t_test_all, y_p_test_all)
micro_test_auc = roc_auc_score(y_t_test_all, y_p_test_all)

ax_test.plot(fpr_test_all, tpr_test_all, color="#FFB800", linestyle="-", lw=3.5, label=f">> Macro Test: {best_ens_res['test_auc']:.3f} (Micro: {micro_test_auc:.3f})")
ax_test.plot([0, 1], [0, 1], color="#555555", linestyle="--", lw=1.5, label="Random Chance (0.500)")
ax_test.set_title(f"Holdout Test ROC Curves — Champion: {best_ens_name} (Macro AUC = {best_ens_res['test_auc']:.4f})", fontsize=13, color="white", fontweight="bold", pad=12)
ax_test.set_xlabel("False Positive Rate", color="white", fontsize=11)
ax_test.set_ylabel("True Positive Rate", color="white", fontsize=11)
ax_test.grid(True, linestyle="--", alpha=0.25)
ax_test.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=8.8)

plt.tight_layout()
plt.savefig(OUT_DIR / "master_champion_roc_curves.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 13. Visualisation 4: 12×12 Confusion Matrix Heatmap (Standard 0.50 Threshold)

# %%
y_true = cv_targets.astype(float)
y_pred_bin = (best_ens_res["oof_preds"] >= 0.5).astype(float)

cm_12x12 = y_pred_bin.T @ y_true
col_totals = y_true.sum(axis=0, keepdims=True)
cm_norm = cm_12x12 / np.maximum(col_totals, 1.0)

annot_labels = np.empty((len(TARGET_COLS), len(TARGET_COLS)), dtype=object)
for i in range(len(TARGET_COLS)):
    for j in range(len(TARGET_COLS)):
        count = int(cm_12x12[i, j])
        pct = cm_norm[i, j]
        annot_labels[i, j] = f"{count}\n({pct:.0%})" if count > 0 else "0"

fig, ax = plt.subplots(figsize=(14, 11), facecolor="#121212")
ax.set_facecolor("#121212")
sns.heatmap(cm_norm, annot=annot_labels, fmt="", cmap="Blues", cbar=True, ax=ax, vmin=0.0, vmax=1.0,
            cbar_kws={"label": "Fraction of True Positives per Class"},
            annot_kws={"size": 9.5, "fontweight": "bold", "color": "white"})

cbar = ax.collections[0].colorbar
cbar.ax.yaxis.label.set_color("white")
cbar.ax.tick_params(colors="white")

ax.set_title(f"12x12 Multilabel Confusion Matrix — Champion: {best_ens_name} (0.50 Threshold | OOF Macro AUC: {best_ens_res['oof_auc']:.4f})\n"
             f"Diagonal = True Positives (Per-Class Sensitivity) | Off-Diagonal = Co-predictions",
             color="white", fontsize=12.5, fontweight="bold", pad=14)

ax.set_ylabel("PREDICTED LABELS", color="white", fontsize=13, fontweight="bold", labelpad=12)
ax.set_xlabel("TRUE LABELS", color="white", fontsize=13, fontweight="bold", labelpad=12)
ax.set_yticklabels(TARGET_COLS, rotation=0, color="white", fontsize=10.5, fontweight="bold")
ax.set_xticklabels(TARGET_COLS, rotation=45, ha="right", color="white", fontsize=10.5, fontweight="bold")
ax.tick_params(colors="white")

plt.tight_layout()
plt.savefig(OUT_DIR / "master_champion_confusion_matrix.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

print(f"\nMaster Ensembling Benchmark Suite Completed Successfully!")
print(f">> CHAMPION: {best_ens_name} with 5-Fold OOF Macro-AUC = {best_ens_res['oof_auc']:.4f} and Test Macro-AUC = {best_ens_res['test_auc']:.4f}")
