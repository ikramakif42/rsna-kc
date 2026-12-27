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
# # MRNet Decoupled Decision Fusion Benchmark (Probability vs. Logit Stacking)
#
# **Key Concepts Adapted from MRNet (Bien et al., 2018):**
# 1. **Decoupled Single-Plane Training:** Three independent frozen `EfficientNet-B0` models
#    are trained separately (one for Sagittal, one for Coronal, one for Axial).
#    This eliminates cross-view gradient competition ("shortcut learning") where one dominant
#    plane starves the others of learning signal.
# 2. **Ultra-Low Parameter Meta-Classifier:**
#    - Naive 7680-d Concat (`ensemble-1.py`): **92,172** trainable parameters.
#    - MRNet Stacking: **48** total parameters (3 coefficients + 1 intercept per disease × 12).
#    - With $N=49$ training studies, 48 parameters with L2 regularization avoids the curse of dimensionality.
# 3. **Probability Stacking vs. Logit Stacking:**
#    - **Probability Stacking:** $L_2$ Logistic Regression on raw probabilities $[p_{\text{sag}}, p_{\text{cor}}, p_{\text{axi}}]$.
#    - **Logit Stacking:** $L_2$ Logistic Regression on unconstrained log-odds $[\ell_{\text{sag}}, \ell_{\text{cor}}, \ell_{\text{axi}}]$
#      (Bayes-optimal log-likelihood ratio combination under conditional independence).
# 4. **Inspection of Learned Weights:** Visualise the empirical coefficients to see which planes
#    the model prioritizes per disease (validating MRNet's surprising findings).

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
    "FS":   {"R": (33, 60), "G": (60, 80), "B": (80, 97)},   # Muscle, Bone, Cartilage/Fluid
    "NoFS": {"R": (30, 55), "G": (55, 77), "B": (77, 95)},   # Muscle, Bone, Cartilage/Fat
}

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 20
PATIENCE = 5
LR = 5e-4

# %% [markdown]
# ## 2. Volume Preprocessing & Tri-Plane Data Preparation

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
    """Select the best series for a given anatomical plane (FS preferred)."""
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
# ## 3. Tri-Plane 2.5D Tissue-Windowed Visualisation (FS & Non-FS × 3 Planes × 2 Patients)

# %%
vis_patient_1 = gold_samples[0]
vis_patient_2 = gold_samples[min(1, len(gold_samples) - 1)]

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
        f"{patient_label} ({fs_status}) — Tri-Plane Tissue-Windowed 2.5D AIP\n"
        f"UID: {sample['StudyInstanceUID'][:32]}...",
        fontsize=14, color="white", fontweight="bold", y=0.99,
    )

    col_titles = [
        "R — Muscle\n[Grayscale]",
        "G — Bone\n[Grayscale]",
        "B — Cart./Fluid\n[Grayscale]",
        "Combined RGB\n(Composite)",
        "Raw Central Slice\n(Grayscale)",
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

        axes[row_idx, 0].imshow(r_ch, cmap="gray")
        axes[row_idx, 1].imshow(g_ch, cmap="gray")
        axes[row_idx, 2].imshow(b_ch, cmap="gray")
        axes[row_idx, 3].imshow(plane_rgb)

        raw_proxy = r_ch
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
    plt.savefig(OUT_DIR / f"mrnet_triplane_vis_{safe_label}.png", dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()

# %% [markdown]
# ## 4. Multi-Label Stratified Splits (Zero Leakage, Seed 42)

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

# Split 1: Isolate Holdout Test Studies strictly (n_splits=6 -> ~9 test studies)
initial_splits = multilabel_stratified_split(all_labels, n_splits=6, seed=42)
test_idx = initial_splits[0]
cv_idx = np.concatenate(initial_splits[1:])

test_samples = [gold_samples[i] for i in test_idx]
cv_samples = [gold_samples[i] for i in cv_idx]
cv_labels = np.array([s["labels"] for s in cv_samples])

print(f"Holdout Test Studies: {len(test_samples)}")
print(f"Cross-Validation Studies: {len(cv_samples)}")

# Split 2: Create 5 Stratified Folds on the CV studies
cv_fold_indices = multilabel_stratified_split(cv_labels, n_splits=5, seed=42)
assert len(set(test_idx).intersection(set(cv_idx))) == 0, "DATA LEAKAGE DETECTED!"
print("Data Leakage Check Passed: 0% overlap between Holdout Test and CV Folds.")

# %% [markdown]
# ## 5. Single-Plane Dataset & Model Architecture

# %%
class SinglePlaneDataset(Dataset):
    """Dataset dedicated to a single anatomical plane."""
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


# Dedicated single-plane model: Frozen EfficientNet-B0 + Concatenated GAP+GMP (2560 dims)
class SinglePlaneModel(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        for p in base.parameters():
            p.requires_grad = False
        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280
        # Concatenated GAP+GMP -> 2560 dims -> Dropout(0.3) -> Linear(2560, 12)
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
        self.features.eval()  # Keep BN in eval mode at all times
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
# ## 7. Stage 1: Decoupled Single-Plane Training Across All 5 Folds
#
# Train 3 separate backbones independently: Sagittal, Coronal, Axial.
# This records uncalibrated probabilities and logits for all cross-validation folds and holdout test.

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

print("\n" + "="*75)
print("STAGE 1: INDEPENDENT SINGLE-PLANE TRAINING (DECOUPLED BACKBONES)")
print("="*75)

for plane in PLANES:
    print(f"\n{'='*30} TRAINING PLANE: {plane.upper()} {'='*30}")
    fold_test_probs = []
    fold_test_logits = []

    for fold in range(5):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])

        train_fold = [cv_samples[i] for i in train_idx]
        val_fold = [cv_samples[i] for i in val_idx]

        train_loader = DataLoader(SinglePlaneDataset(train_fold, plane=plane, transform=train_transforms),
                                  batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(SinglePlaneDataset(val_fold, plane=plane),
                                batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(SinglePlaneDataset(test_samples, plane=plane),
                                 batch_size=BATCH_SIZE, shuffle=False)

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

        # Evaluate on holdout test set
        _, _, _, _, t_log, t_pr = evaluate_plane(model, test_loader, criterion, DEVICE)
        fold_test_probs.append(t_pr)
        fold_test_logits.append(t_log)

        print(f"  [{plane} Fold {fold+1}/5] Best Val Loss: {best_val_loss:.4f} | Val Macro-AUC: {fold_auc:.4f}")

    plane_test_probs[plane] = np.mean(fold_test_probs, axis=0)
    plane_test_logits[plane] = np.mean(fold_test_logits, axis=0)

    oof_auc, _ = compute_macro_auc(cv_targets, plane_oof_probs[plane])
    test_auc, _ = compute_macro_auc(test_targets, plane_test_probs[plane])
    print(f">> {plane.upper()} STANDALONE: 5-Fold OOF AUC = {oof_auc:.4f} | Holdout Test AUC = {test_auc:.4f}")

# %% [markdown]
# ## 8. Stage 2: MRNet Stacking Meta-Classifiers (Probability vs. Logit Stacking)
#
# We fit an $L_2$-regularized Logistic Regression model per pathology:
# 1. **Approach A (Probability Stacking):** Input is $[p_{\text{sag}}, p_{\text{cor}}, p_{\text{axi}}]$
# 2. **Approach B (Logit Stacking):** Input is $[\ell_{\text{sag}}, \ell_{\text{cor}}, \ell_{\text{axi}}]$
# 3. **Approach C (Equal-Weight Baseline):** Simple average $\frac{1}{3}(p_{\text{sag}} + p_{\text{cor}} + p_{\text{axi}})$
#
# Leak-free OOF predictions are generated fold-by-fold for the meta-classifiers.

# %%
def run_stacking_evaluation(input_type="prob", C=1.0):
    """Runs 5-fold cross-validated stacking meta-classifier.
    input_type: 'prob' or 'logit'
    """
    oof_meta_preds = np.zeros((len(cv_samples), len(TARGET_COLS)))
    test_meta_preds = np.zeros((len(test_samples), len(TARGET_COLS)))

    fitted_weights = np.zeros((len(TARGET_COLS), len(PLANES)))
    fitted_intercepts = np.zeros(len(TARGET_COLS))

    for c in range(len(TARGET_COLS)):
        y_cv_c = cv_targets[:, c]
        y_test_c = test_targets[:, c]

        # Assemble feature matrices: (N, 3)
        if input_type == "prob":
            X_cv_c = np.column_stack([plane_oof_probs[p][:, c] for p in PLANES])
            X_test_c = np.column_stack([plane_test_probs[p][:, c] for p in PLANES])
        else:  # 'logit'
            X_cv_c = np.column_stack([plane_oof_logits[p][:, c] for p in PLANES])
            X_test_c = np.column_stack([plane_test_logits[p][:, c] for p in PLANES])

        # Leak-free out-of-fold predictions
        for fold in range(5):
            val_idx = cv_fold_indices[fold]
            train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])

            X_tr, y_tr = X_cv_c[train_idx], y_cv_c[train_idx]
            X_va = X_cv_c[val_idx]

            # If a fold has only one class, fall back to simple mean
            if len(np.unique(y_tr)) < 2:
                oof_meta_preds[val_idx, c] = np.mean(X_va, axis=1) if input_type == "prob" else 1.0 / (1.0 + np.exp(-np.mean(X_va, axis=1)))
                continue

            meta_clf = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000)
            meta_clf.fit(X_tr, y_tr)
            oof_meta_preds[val_idx, c] = meta_clf.predict_proba(X_va)[:, 1]

        # Fit on all CV data to predict Holdout Test and inspect coefficients
        if len(np.unique(y_cv_c)) >= 2:
            full_meta_clf = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000)
            full_meta_clf.fit(X_cv_c, y_cv_c)
            test_meta_preds[:, c] = full_meta_clf.predict_proba(X_test_c)[:, 1]
            fitted_weights[c, :] = full_meta_clf.coef_[0]
            fitted_intercepts[c] = full_meta_clf.intercept_[0]
        else:
            test_meta_preds[:, c] = np.mean(X_test_c, axis=1) if input_type == "prob" else 1.0 / (1.0 + np.exp(-np.mean(X_test_c, axis=1)))

    oof_auc, oof_per_class = compute_macro_auc(cv_targets, oof_meta_preds)
    test_auc, test_per_class = compute_macro_auc(test_targets, test_meta_preds)
    return {
        "oof_preds": oof_meta_preds,
        "test_preds": test_meta_preds,
        "oof_macro_auc": oof_auc,
        "test_macro_auc": test_auc,
        "oof_per_class": oof_per_class,
        "test_per_class": test_per_class,
        "weights": fitted_weights,
        "intercepts": fitted_intercepts
    }

# Run Probability Stacking
prob_results = run_stacking_evaluation(input_type="prob", C=1.0)

# Run Logit Stacking
logit_results = run_stacking_evaluation(input_type="logit", C=1.0)

# Run Equal-Weight Average Baseline
equal_oof = np.mean([plane_oof_probs[p] for p in PLANES], axis=0)
equal_test = np.mean([plane_test_probs[p] for p in PLANES], axis=0)
equal_oof_auc, equal_oof_per_class = compute_macro_auc(cv_targets, equal_oof)
equal_test_auc, equal_test_per_class = compute_macro_auc(test_targets, equal_test)

print("\n" + "="*75)
print("FUSION PERFORMANCE COMPARISON:")
print(f"1. Equal-Weight Average:      OOF Macro-AUC = {equal_oof_auc:.4f} | Test Macro-AUC = {equal_test_auc:.4f}")
print(f"2. MRNet Probability Stacking: OOF Macro-AUC = {prob_results['oof_macro_auc']:.4f} | Test Macro-AUC = {prob_results['test_macro_auc']:.4f}")
print(f"3. MRNet Logit Stacking:       OOF Macro-AUC = {logit_results['oof_macro_auc']:.4f} | Test Macro-AUC = {logit_results['test_macro_auc']:.4f}")
print("="*75)

# %% [markdown]
# ## 9. Full Multi-Model Benchmark Comparison Table

# %%
naive_oof = 0.6295  # from temp-res-2.ipynb
naive_test = 0.6968

# Individual plane standalone AUCs
sag_oof_auc, sag_per_class = compute_macro_auc(cv_targets, plane_oof_probs["Sagittal"])
cor_oof_auc, cor_per_class = compute_macro_auc(cv_targets, plane_oof_probs["Coronal"])
axi_oof_auc, axi_per_class = compute_macro_auc(cv_targets, plane_oof_probs["Axial"])

sag_t_auc, sag_t_per_class = compute_macro_auc(test_targets, plane_test_probs["Sagittal"])
cor_t_auc, cor_t_per_class = compute_macro_auc(test_targets, plane_test_probs["Coronal"])
axi_t_auc, axi_t_per_class = compute_macro_auc(test_targets, plane_test_probs["Axial"])

comp_df = pd.DataFrame([
    {"Model / Fusion Strategy": "1. Sagittal Alone (Baseline)", "Trainable Head Params": 30732, "5-Fold OOF Macro-AUC": round(sag_oof_auc, 4), "Holdout Test Macro-AUC": round(sag_t_auc, 4)},
    {"Model / Fusion Strategy": "2. Coronal Alone",             "Trainable Head Params": 30732, "5-Fold OOF Macro-AUC": round(cor_oof_auc, 4), "Holdout Test Macro-AUC": round(cor_t_auc, 4)},
    {"Model / Fusion Strategy": "3. Axial Alone",               "Trainable Head Params": 30732, "5-Fold OOF Macro-AUC": round(axi_oof_auc, 4), "Holdout Test Macro-AUC": round(axi_t_auc, 4)},
    {"Model / Fusion Strategy": "4. Equal-Weight Average",      "Trainable Head Params": 0,     "5-Fold OOF Macro-AUC": round(equal_oof_auc, 4), "Holdout Test Macro-AUC": round(equal_test_auc, 4)},
    {"Model / Fusion Strategy": "5. Naive Concat (ensemble-1)",  "Trainable Head Params": 92172, "5-Fold OOF Macro-AUC": round(naive_oof, 4), "Holdout Test Macro-AUC": round(naive_test, 4)},
    {"Model / Fusion Strategy": "6. MRNet Probability Stacking","Trainable Head Params": 48,    "5-Fold OOF Macro-AUC": round(prob_results['oof_macro_auc'], 4), "Holdout Test Macro-AUC": round(prob_results['test_macro_auc'], 4)},
    {"Model / Fusion Strategy": "7. MRNet Logit Stacking",      "Trainable Head Params": 48,    "5-Fold OOF Macro-AUC": round(logit_results['oof_macro_auc'], 4), "Holdout Test Macro-AUC": round(logit_results['test_macro_auc'], 4)},
])

print("\n" + "="*85)
print("COMPREHENSIVE BENCHMARK COMPARISON TABLE")
print("="*85)
print(comp_df.to_string(index=False))
print("="*85)

# Per-Class Comparison for Stacking
per_class_summary = []
for i, col in enumerate(TARGET_COLS):
    per_class_summary.append({
        "Pathology": col,
        "Sag OOF": round(sag_per_class[i], 3),
        "Cor OOF": round(cor_per_class[i], 3),
        "Axi OOF": round(axi_per_class[i], 3),
        "Prob Stack OOF": round(prob_results['oof_per_class'][i], 3),
        "Logit Stack OOF": round(logit_results['oof_per_class'][i], 3),
        "Prob Stack Test": round(prob_results['test_per_class'][i], 3),
        "Logit Stack Test": round(logit_results['test_per_class'][i], 3),
    })

df_per_class = pd.DataFrame(per_class_summary)
print("\n" + "="*85)
print("PER-CLASS DECOUPLED VS. STACKING PERFORMANCE TABLE")
print("="*85)
print(df_per_class.to_string(index=False))
print("="*85)

# %% [markdown]
# ## 10. Visualisation 1: Learned Fusion Weights Heatmap (Empirical Plane Importance)
#
# Displays the learned coefficients $\beta_{\text{sag}}, \beta_{\text{cor}}, \beta_{\text{axi}}$
# for both Probability and Logit Stacking, revealing which plane each disease relies on.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), facecolor="#121212")

# Heatmap 1: Probability Stacking Weights
sns.heatmap(prob_results["weights"], annot=True, fmt=".2f", cmap="vlag", center=0.0,
            xticklabels=PLANES, yticklabels=TARGET_COLS, ax=ax1, cbar_kws={'label': 'Fitted Coefficient (β)'},
            annot_kws={"size": 10, "fontweight": "bold"})
ax1.set_title("Learned Plane Weights: MRNet Probability Stacking", color="white", fontsize=12, fontweight="bold", pad=12)
ax1.set_xlabel("Anatomical Plane", color="white", fontsize=11)
ax1.tick_params(colors="white")

# Heatmap 2: Logit Stacking Weights
sns.heatmap(logit_results["weights"], annot=True, fmt=".2f", cmap="vlag", center=0.0,
            xticklabels=PLANES, yticklabels=TARGET_COLS, ax=ax2, cbar_kws={'label': 'Fitted Coefficient (β)'},
            annot_kws={"size": 10, "fontweight": "bold"})
ax2.set_title("Learned Plane Weights: MRNet Logit Stacking", color="white", fontsize=12, fontweight="bold", pad=12)
ax2.set_xlabel("Anatomical Plane", color="white", fontsize=11)
ax2.tick_params(colors="white")

plt.tight_layout()
plt.savefig(OUT_DIR / "mrnet_learned_fusion_weights.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 11. Visualisation 2: Benchmark Comparison Bar Chart

# %%
fig, ax = plt.subplots(figsize=(14, 6), facecolor="#121212")
models_list = comp_df["Model / Fusion Strategy"].tolist()
oof_scores = comp_df["5-Fold OOF Macro-AUC"].tolist()
test_scores = comp_df["Holdout Test Macro-AUC"].tolist()

x = np.arange(len(models_list))
width = 0.35

rects1 = ax.bar(x - width/2, oof_scores, width, label='5-Fold OOF Macro-AUC', color='#00FFAA', alpha=0.85)
rects2 = ax.bar(x + width/2, test_scores, width, label='Holdout Test Macro-AUC', color='#FFB800', alpha=0.85)

ax.set_ylabel('Macro ROC-AUC', color="white", fontsize=12)
ax.set_title('Architecture & Fusion Comparison: Single-Plane vs. Naive Concat vs. MRNet Stacking',
             color="white", fontsize=13, fontweight="bold", pad=14)
ax.set_xticks(x)
ax.set_xticklabels(models_list, rotation=25, ha="right", color="white", fontsize=10)
ax.legend(facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.2, axis="y")
ax.set_ylim(0.4, 0.85)

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', color="white", fontsize=9, fontweight="bold")

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig(OUT_DIR / "mrnet_fusion_comparison_bars.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 12. Visualisation 3: Dual-Panel ROC Curves (Winning Stacking Method)

# %%
# Choose winner based on OOF Macro-AUC
winner_name = "Logit Stacking" if logit_results["oof_macro_auc"] >= prob_results["oof_macro_auc"] else "Probability Stacking"
winner_res = logit_results if winner_name == "Logit Stacking" else prob_results

fig, (ax_oof, ax_test) = plt.subplots(1, 2, figsize=(22, 9.5), facecolor="#121212")
class_colors = sns.color_palette("tab20", n_colors=len(TARGET_COLS))

# Panel 1: OOF ROC Curves
ax_oof.set_facecolor("#121212")
for c_idx, col_name in enumerate(TARGET_COLS):
    y_true = cv_targets[:, c_idx]
    y_pred = winner_res["oof_preds"][:, c_idx]
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = winner_res["oof_per_class"][c_idx]
        ax_oof.plot(fpr, tpr, color=class_colors[c_idx], lw=2.0, alpha=0.9,
                    label=f"{col_name:<18} (AUC = {auc_val:.3f})")

y_t_oof_all = cv_targets.ravel()
y_p_oof_all = winner_res["oof_preds"].ravel()
fpr_oof_all, tpr_oof_all, _ = roc_curve(y_t_oof_all, y_p_oof_all)
micro_oof_auc = roc_auc_score(y_t_oof_all, y_p_oof_all)

ax_oof.plot(fpr_oof_all, tpr_oof_all, color="#00FFAA", linestyle="-", lw=3.5,
            label=f">> Macro OOF: {winner_res['oof_macro_auc']:.3f} (Micro: {micro_oof_auc:.3f})")
ax_oof.plot([0, 1], [0, 1], color="#555555", linestyle="--", lw=1.5, label="Random Chance (AUC = 0.500)")

ax_oof.set_title(f"5-Fold OOF ROC Curves — MRNet {winner_name} (Macro AUC = {winner_res['oof_macro_auc']:.4f})",
                 fontsize=13.5, color="white", fontweight="bold", pad=12)
ax_oof.set_xlabel("False Positive Rate (1 - Specificity)", color="white", fontsize=11.5)
ax_oof.set_ylabel("True Positive Rate (Sensitivity)", color="white", fontsize=11.5)
ax_oof.grid(True, linestyle="--", alpha=0.25)
ax_oof.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=8.8)

# Panel 2: Holdout Test ROC Curves
ax_test.set_facecolor("#121212")
for c_idx, col_name in enumerate(TARGET_COLS):
    y_true = test_targets[:, c_idx]
    y_pred = winner_res["test_preds"][:, c_idx]
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = winner_res["test_per_class"][c_idx]
        ax_test.plot(fpr, tpr, color=class_colors[c_idx], lw=2.0, alpha=0.9,
                     label=f"{col_name:<18} (AUC = {auc_val:.3f})")
    else:
        ax_test.plot([], [], color=class_colors[c_idx], lw=1.5, linestyle=":",
                     label=f"{col_name:<18} (Single-Class)")

y_t_test_all = test_targets.ravel()
y_p_test_all = winner_res["test_preds"].ravel()
fpr_test_all, tpr_test_all, _ = roc_curve(y_t_test_all, y_p_test_all)
micro_test_auc = roc_auc_score(y_t_test_all, y_p_test_all)

ax_test.plot(fpr_test_all, tpr_test_all, color="#FFB800", linestyle="-", lw=3.5,
             label=f">> Macro Test: {winner_res['test_macro_auc']:.3f} (Micro: {micro_test_auc:.3f})")
ax_test.plot([0, 1], [0, 1], color="#555555", linestyle="--", lw=1.5, label="Random Chance (AUC = 0.500)")

ax_test.set_title(f"Holdout Test ROC Curves — MRNet {winner_name} (Macro AUC = {winner_res['test_macro_auc']:.4f})",
                  fontsize=13.5, color="white", fontweight="bold", pad=12)
ax_test.set_xlabel("False Positive Rate (1 - Specificity)", color="white", fontsize=11.5)
ax_test.set_ylabel("True Positive Rate (Sensitivity)", color="white", fontsize=11.5)
ax_test.grid(True, linestyle="--", alpha=0.25)
ax_test.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=8.8)

plt.tight_layout()
plt.savefig(OUT_DIR / "mrnet_winner_roc_curves.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 13. Visualisation 4: 12×12 Confusion Matrix Heatmap (Standard 0.50 Threshold)

# %%
y_true = cv_targets.astype(float)
y_pred_bin = (winner_res["oof_preds"] >= 0.5).astype(float)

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

ax.set_title(f"12x12 Multilabel Confusion Matrix — MRNet {winner_name} (Standard 0.50 Threshold | OOF Macro AUC: {winner_res['oof_macro_auc']:.4f})\n"
             f"Main Diagonal = True Positives (Per-Class Sensitivity) | Off-Diagonal = Cross-Label Co-predictions",
             color="white", fontsize=12.5, fontweight="bold", pad=14)

ax.set_ylabel("PREDICTED LABELS", color="white", fontsize=13, fontweight="bold", labelpad=12)
ax.set_xlabel("TRUE LABELS", color="white", fontsize=13, fontweight="bold", labelpad=12)

ax.set_yticklabels(TARGET_COLS, rotation=0, color="white", fontsize=10.5, fontweight="bold")
ax.set_xticklabels(TARGET_COLS, rotation=45, ha="right", color="white", fontsize=10.5, fontweight="bold")
ax.tick_params(colors="white")

plt.tight_layout()
plt.savefig(OUT_DIR / "mrnet_12x12_confusion_matrix.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

print("\nMRNet Decoupled Stacking Benchmark Completed Successfully!")
