# %% [markdown]
# # EfficientNet-B0 2.5D Tri-Axis vs. Sagittal Tissue-Windowed AIP Benchmark
# 
# **Architecture & Evaluation Protocol:**
# - **Zero Data Leakage:**
#   - 10 Holdout Test studies strictly isolated via **Multi-Label Stratification** before training.
#   - Remaining 48 studies split into **5 Stratified Folds**.
#   - Normalization and windowing computed independently per volume.
# - **Approaches Compared:**
#   1. `Sagittal Tissue-Windowed AIP`: Volume-averaged sagittal view with tissue-specific percentile windowing ($R=\text{Muscle}$, $G=\text{Bone}$, $B=\text{Cartilage/Fluid}$).
#   2. `Tri-Axis Orthogonal 2.5D (Sagittal-Axial-Coronal)`: Multi-planar 2.5D representation where the 3 RGB channels represent:
#      - $R$ = **Sagittal** view (mean of p1–p99 clipped volume along sagittal slice axis)
#      - $G$ = **Axial** view (mean of p1–p99 clipped volume along axial slice axis)
#      - $B$ = **Coronal** view (mean of p1–p99 clipped volume along coronal slice axis)
# - **Model & Training:**
#   - `EfficientNet-B0` (ImageNet pretrained weights) with multi-label classification head.
#   - Positive class re-weighting (`pos_weight`) to counter label imbalance.
#   - AdamW + Cosine Annealing + Early Stopping (patience=4 epochs).
# - **Visualizations:**
#   - One unified ROC curve graph with per-class and per-config AUROC labeled in the legend.
#   - One consolidated confusion matrix covering all predictions.
#   - Multi-Channel Grad-CAM explainability heatmaps ($R, G, B$ and combined).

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
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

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

# Dark mode visual aesthetics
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
# ## 1. Configuration & Dataset Discovery

# %%
KAGGLE_DIR = pathlib.Path("/kaggle/input/competitions/rsna-knee-abnormality-detection")
LOCAL_DIR = pathlib.Path("./rsna_data")
ROOT_DIR = KAGGLE_DIR if KAGGLE_DIR.exists() else LOCAL_DIR

TRAIN_CSV = ROOT_DIR / "train.csv"
SERIES_CSV = ROOT_DIR / "train_series.csv"
SERIES_DIR = ROOT_DIR / ("train_series" if (ROOT_DIR / "train_series").exists() else "sample_dicom/train_series")
OUT_DIR = pathlib.Path("/kaggle/working" if KAGGLE_DIR.exists() else "./rsna_data/summary")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]

# Tissue-windowing parameters for Sagittal Tissue-Windowed AIP
TISSUE_WINDOW_PARAMS = {
    "FS":   {"R": (33, 60), "G": (60, 80), "B": (80, 97)},   # Muscle, Bone, Cartilage/Fluid
    "NoFS": {"R": (30, 55), "G": (55, 77), "B": (77, 95)},   # Muscle, Bone, Cartilage/Fat
}

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 20
PATIENCE = 4
LR = 7e-4

# %% [markdown]
# ## 2. Volume Loading & Representation Processing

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

def compute_sagittal_tissue_aip(volume, is_fs=True):
    """Approach 1: Sagittal Tissue-Windowed AIP.
    R: Muscle, G: Bone, B: Cartilage/Fluid depth-averaged across sagittal volume."""
    thresh = max(np.percentile(volume, 10), 0.0)
    fg_vals = volume[volume > thresh]
    if len(fg_vals) == 0:
        fg_vals = volume

    wins = TISSUE_WINDOW_PARAMS["FS"] if is_fs else TISSUE_WINDOW_PARAMS["NoFS"]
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
    return np.clip(rgb_resized, 0.0, 1.0).astype(np.float32)

def compute_volume_axis_mean_slice(volume):
    """Computes depth-averaged 2D projection clipped between p1 and p99 of the volume."""
    thresh = max(np.percentile(volume, 10), 0.0)
    fg_vals = volume[volume > thresh]
    if len(fg_vals) == 0:
        fg_vals = volume
    lo, hi = np.percentile(fg_vals, [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1e-5
    clipped = np.clip((volume - lo) / (hi - lo), 0.0, 1.0)
    # Average across slice depth dimension
    proj_2d = clipped.mean(axis=-1)
    proj_resized = cv2.resize(proj_2d, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.clip(proj_resized, 0.0, 1.0).astype(np.float32)

def select_best_series_uid(study_series, plane_name):
    """Selects the best series UID for a given anatomical plane (fluid-sensitive preferred)."""
    plane_fs = study_series[(study_series["Anatomical_Plane"] == plane_name) & (study_series["Fluid_Sensitive"] == 1)]
    if len(plane_fs) > 0:
        return plane_fs.iloc[0]["SeriesInstanceUID"], True
    plane_all = study_series[study_series["Anatomical_Plane"] == plane_name]
    if len(plane_all) > 0:
        return plane_all.iloc[0]["SeriesInstanceUID"], bool(plane_all.iloc[0]["Fluid_Sensitive"])
    return None, False

train_df = pd.read_csv(TRAIN_CSV)
series_df = pd.read_csv(SERIES_CSV)
gold_df = train_df[train_df[TARGET_COLS[0]].notna()].copy().reset_index(drop=True)

gold_samples = []
for _, row in tqdm(gold_df.iterrows(), total=len(gold_df), desc="Extracting 2.5D Representations"):
    study_uid = row["StudyInstanceUID"]
    study_series = series_df[series_df["StudyInstanceUID"] == study_uid]
    
    # 1. Sagittal series selection
    sag_uid, sag_is_fs = select_best_series_uid(study_series, "Sagittal")
    # 2. Axial series selection
    ax_uid, _ = select_best_series_uid(study_series, "Axial")
    # 3. Coronal series selection
    cor_uid, _ = select_best_series_uid(study_series, "Coronal")
    
    if not (sag_uid and ax_uid and cor_uid):
        continue
        
    sag_path = SERIES_DIR / study_uid / sag_uid
    ax_path = SERIES_DIR / study_uid / ax_uid
    cor_path = SERIES_DIR / study_uid / cor_uid
    
    if not (sag_path.exists() and ax_path.exists() and cor_path.exists()):
        continue
        
    vol_sag = load_series_volume(sag_path)
    vol_ax = load_series_volume(ax_path)
    vol_cor = load_series_volume(cor_path)
    
    if vol_sag is None or vol_ax is None or vol_cor is None:
        continue
        
    # Representation 1: Sagittal Tissue-Windowed AIP
    img_tissue_aip = compute_sagittal_tissue_aip(vol_sag, is_fs=sag_is_fs)
    
    # Representation 2: Tri-Axis Orthogonal 2.5D (R=Sagittal, G=Axial, B=Coronal)
    ch_r = compute_volume_axis_mean_slice(vol_sag)
    ch_g = compute_volume_axis_mean_slice(vol_ax)
    ch_b = compute_volume_axis_mean_slice(vol_cor)
    img_triaxis = np.stack([ch_r, ch_g, ch_b], axis=-1)
    
    labels = row[TARGET_COLS].values.astype(np.float32)
    
    gold_samples.append({
        "StudyInstanceUID": study_uid,
        "SagittalSeriesUID": sag_uid,
        "AxialSeriesUID": ax_uid,
        "CoronalSeriesUID": cor_uid,
        "is_fs": sag_is_fs,
        "img_tissue_aip": img_tissue_aip,
        "img_triaxis": img_triaxis,
        "labels": labels
    })

print(f"Preprocessed {len(gold_samples)} gold studies for both 2.5D representations.")

# %% [markdown]
# ## 3. Multi-Label Stratified Partitioning (Zero Data Leakage)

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

# Split 1: 10 Holdout Test Studies strictly isolated
initial_splits = multilabel_stratified_split(all_labels, n_splits=6, seed=42)
test_idx = initial_splits[0]
cv_idx = np.concatenate(initial_splits[1:])

test_samples = [gold_samples[i] for i in test_idx]
cv_samples = [gold_samples[i] for i in cv_idx]
cv_labels = np.array([s["labels"] for s in cv_samples])

print(f"Holdout Test Studies (Strictly Isolated): {len(test_samples)}")
print(f"Cross-Validation Studies: {len(cv_samples)}")

# Split 2: 5 Stratified Folds on CV studies only
cv_fold_indices = multilabel_stratified_split(cv_labels, n_splits=5, seed=42)
assert len(set(test_idx).intersection(set(cv_idx))) == 0, "DATA LEAKAGE DETECTED!"
print("Data Leakage Check Passed: 0% overlap.")

class KneeDataset(Dataset):
    def __init__(self, samples, img_key="img_triaxis", transform=None):
        self.samples = samples
        self.img_key = img_key
        self.transform = transform
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = item[self.img_key]
        tensor_img = torch.from_numpy(img).permute(2, 0, 1).float()
        if self.transform:
            tensor_img = self.transform(tensor_img)
        tensor_img = self.norm(tensor_img)
        labels = torch.tensor(item["labels"], dtype=torch.float32)
        return tensor_img, labels, item["StudyInstanceUID"]

train_transforms = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

# Compute positive class weights to stabilize gradient updates on rare labels
pos_counts = cv_labels.sum(axis=0)
neg_counts = len(cv_labels) - pos_counts
pos_weights = np.clip(neg_counts / (pos_counts + 1e-5), 1.0, 10.0)
pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32).to(DEVICE)
print("\nPositive Class Weights for BCE Loss:")
for col, pw in zip(TARGET_COLS, pos_weights):
    print(f"  {col:<18}: {pw:.2f}")

# %% [markdown]
# ## 4. Model & Cross-Validation Pipeline

# %%
def build_efficientnet_b0(num_classes=12):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes)
    )
    return model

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
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets, all_preds = [], []
    for imgs, labels, _ in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(probs)
        all_targets.append(labels.cpu().numpy())
    
    targets = np.vstack(all_targets)
    preds = np.vstack(all_preds)
    macro_auc, per_class_auc = compute_macro_auc(targets, preds)
    return total_loss / len(dataloader.dataset), macro_auc, per_class_auc, targets, preds

def run_benchmark_for_config(config_key, config_name):
    """Runs 5-fold cross-validation and holdout evaluation for a given representation."""
    print("\n" + "="*75)
    print(f"BENCHMARKING CONFIGURATION: {config_name} ({config_key})")
    print("="*75)
    
    oof_preds = np.zeros((len(cv_samples), len(TARGET_COLS)))
    oof_targets = np.zeros((len(cv_samples), len(TARGET_COLS)))
    fold_models = []
    
    for fold in range(5):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])
        
        train_fold = [cv_samples[i] for i in train_idx]
        val_fold = [cv_samples[i] for i in val_idx]
        
        train_loader = DataLoader(KneeDataset(train_fold, img_key=config_key, transform=train_transforms),
                                  batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(KneeDataset(val_fold, img_key=config_key),
                                batch_size=BATCH_SIZE, shuffle=False)
        
        model = build_efficientnet_b0(len(TARGET_COLS)).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
        
        best_val_loss = float("inf")
        best_macro_auc = 0.0
        patience_counter = 0
        best_weights = None
        
        for epoch in range(1, EPOCHS + 1):
            _ = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            val_loss, val_macro_auc, _, _, _ = evaluate(model, val_loader, criterion, DEVICE)
            scheduler.step()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_macro_auc = val_macro_auc
                patience_counter = 0
                best_weights = model.state_dict().copy()
            else:
                patience_counter += 1
                
            if patience_counter >= PATIENCE:
                break
                
        model.load_state_dict(best_weights)
        _, fold_auc, _, val_targets, val_preds = evaluate(model, val_loader, criterion, DEVICE)
        oof_preds[val_idx] = val_preds
        oof_targets[val_idx] = val_targets
        fold_models.append(model)
        print(f"  [Fold {fold+1}/5] Best Val Loss: {best_val_loss:.4f} | OOF Macro ROC-AUC: {fold_auc:.4f}")
        
    oof_macro_auc, oof_per_class = compute_macro_auc(oof_targets, oof_preds)
    
    # Holdout Test Evaluation (5-Fold Ensemble)
    test_loader = DataLoader(KneeDataset(test_samples, img_key=config_key), batch_size=BATCH_SIZE, shuffle=False)
    test_targets = np.array([s["labels"] for s in test_samples])
    ensemble_preds = np.zeros((len(test_samples), len(TARGET_COLS)))
    
    for model in fold_models:
        model.eval()
        with torch.no_grad():
            preds = []
            for imgs, _, _ in test_loader:
                probs = torch.sigmoid(model(imgs.to(DEVICE))).cpu().numpy()
                preds.append(probs)
            ensemble_preds += np.vstack(preds) / len(fold_models)
            
    test_macro_auc, test_per_class = compute_macro_auc(test_targets, ensemble_preds)
    print(f"--> [{config_name}] 5-Fold OOF Macro AUC: {oof_macro_auc:.4f} | Holdout Test Macro AUC: {test_macro_auc:.4f}")
    
    return {
        "config_key": config_key,
        "config_name": config_name,
        "oof_macro_auc": oof_macro_auc,
        "oof_per_class": oof_per_class,
        "oof_preds": oof_preds,
        "oof_targets": oof_targets,
        "test_macro_auc": test_macro_auc,
        "test_per_class": test_per_class,
        "test_preds": ensemble_preds,
        "test_targets": test_targets,
        "best_model": fold_models[0]
    }

# %% [markdown]
# ## 5. Comparative Execution: Tri-Axis Orthogonal vs. Sagittal Tissue AIP

# %%
CONFIGS = [
    ("img_tissue_aip", "Sagittal Tissue-Windowed AIP"),
    ("img_triaxis", "Tri-Axis 2.5D (R=Sag, G=Ax, B=Cor)")
]

results = {}
for c_key, c_name in CONFIGS:
    results[c_key] = run_benchmark_for_config(c_key, c_name)

# Summary Comparison Table
summary_rows = []
for i, col in enumerate(TARGET_COLS):
    summary_rows.append({
        "Pathology": col,
        f"{CONFIGS[0][1]} OOF AUC": round(results[CONFIGS[0][0]]["oof_per_class"][i], 3),
        f"{CONFIGS[1][1]} OOF AUC": round(results[CONFIGS[1][0]]["oof_per_class"][i], 3),
        "Delta (TriAxis - Sagittal)": round(results[CONFIGS[1][0]]["oof_per_class"][i] - results[CONFIGS[0][0]]["oof_per_class"][i], 3)
    })

# Macro Average Row
macro_row = {
    "Pathology": "=== MACRO AVERAGE ===",
    f"{CONFIGS[0][1]} OOF AUC": round(results[CONFIGS[0][0]]["oof_macro_auc"], 4),
    f"{CONFIGS[1][1]} OOF AUC": round(results[CONFIGS[1][0]]["oof_macro_auc"], 4),
    "Delta (TriAxis - Sagittal)": round(results[CONFIGS[1][0]]["oof_macro_auc"] - results[CONFIGS[0][0]]["oof_macro_auc"], 4)
}
summary_rows.append(macro_row)

df_comp = pd.DataFrame(summary_rows)
print("\n" + "="*85)
print("BENCHMARK COMPARISON TABLE (5-FOLD OOF ROC-AUC)")
print("="*85)
print(df_comp.to_string(index=False))
print("="*85)

# %% [markdown]
# ## 6. One Unified ROC Curve Graph (All Classes & Both Configs)

# %%
fig, ax = plt.subplots(figsize=(13, 9.5), facecolor="#121212")
ax.set_facecolor("#121212")

class_colors = sns.color_palette("tab20", n_colors=len(TARGET_COLS))

# Plot all 12 class ROC curves for Tri-Axis 2.5D
triaxis_res = results["img_triaxis"]
for c_idx, col_name in enumerate(TARGET_COLS):
    y_true = triaxis_res["oof_targets"][:, c_idx]
    y_pred = triaxis_res["oof_preds"][:, c_idx]
    
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = triaxis_res["oof_per_class"][c_idx]
        ax.plot(fpr, tpr, color=class_colors[c_idx], lw=1.8, alpha=0.85,
                label=f"{col_name:<18} (Tri-Axis AUC = {auc_val:.3f})")

# Bold comparative summary curves for both configs
for c_key, c_name, c_color, c_ls in [
    ("img_tissue_aip", CONFIGS[0][1], "#00D4FF", "--"),
    ("img_triaxis", CONFIGS[1][1], "#FFCC00", "-")
]:
    res = results[c_key]
    y_t_all = res["oof_targets"].ravel()
    y_p_all = res["oof_preds"].ravel()
    fpr_all, tpr_all, _ = roc_curve(y_t_all, y_p_all)
    micro_auc = roc_auc_score(y_t_all, y_p_all)
    ax.plot(fpr_all, tpr_all, color=c_color, linestyle=c_ls, lw=3.2,
            label=f">> {c_name} [Macro AUC: {res['oof_macro_auc']:.3f} | Micro: {micro_auc:.3f}]")

ax.plot([0, 1], [0, 1], color="#555555", linestyle=":", lw=1.5, label="Random Chance (AUC = 0.500)")

ax.set_title("Unified Multilabel ROC Curves: Tri-Axis 2.5D vs. Sagittal Tissue AIP",
             fontsize=15, color="white", fontweight="bold", pad=12)
ax.set_xlabel("False Positive Rate (1 - Specificity)", color="white", fontsize=12)
ax.set_ylabel("True Positive Rate (Sensitivity)", color="white", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.25)
ax.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=9.2)

plt.tight_layout()
plt.savefig(OUT_DIR / "triaxis_unified_roc_curve.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 7. One Consolidated Confusion Matrix (Covering All Classes & Both Configs)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="#121212")
fig.suptitle("Consolidated OOF Confusion Matrices (All 12 Pathologies, Threshold = 0.50)",
             fontsize=14, color="white", fontweight="bold", y=1.02)

for ax_idx, (c_key, c_name) in enumerate(CONFIGS):
    ax = axes[ax_idx]
    ax.set_facecolor("#121212")
    res = results[c_key]
    
    y_true_all = res["oof_targets"].ravel().astype(int)
    y_pred_all = (res["oof_preds"].ravel() >= 0.5).astype(int)
    
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn + 1e-6)
    spec = tn / (tn + fp + 1e-6)
    acc = (tp + tn) / (tp + tn + fp + fn)
    
    cm_labels = np.array([[f"TN: {tn}\n({tn/(tn+fp):.1%})", f"FP: {fp}\n({fp/(tn+fp):.1%})"],
                          [f"FN: {fn}\n({fn/(tp+fn):.1%})", f"TP: {tp}\n({tp/(tp+fn):.1%})"]])
    
    cmap = "Blues" if ax_idx == 0 else "YlOrRd"
    sns.heatmap(cm, annot=cm_labels, fmt="", cmap=cmap, cbar=False, ax=ax,
                annot_kws={"size": 13, "fontweight": "bold", "color": "white"})
    
    ax.set_title(f"{c_name}\nMacro AUC: {res['oof_macro_auc']:.3f} | Acc: {acc:.1%} | Sens: {sens:.1%}",
                 color="white", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Predicted Label (0=Negative, 1=Positive)", color="white", fontsize=10)
    ax.set_ylabel("True Label (0=Negative, 1=Positive)", color="white", fontsize=10)
    ax.tick_params(colors="white")

plt.tight_layout()
plt.savefig(OUT_DIR / "triaxis_consolidated_confusion_matrix.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 8. Multi-Channel Grad-CAM for Tri-Axis 2.5D (R=Sagittal, G=Axial, B=Coronal)

# %%
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)
        
    def _forward_hook(self, module, input, output):
        self.activations = output
        
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate(self, input_tensor, target_class_idx):
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(input_tensor)
        target_score = logits[0, target_class_idx]
        target_score.backward()
        
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

def plot_triaxis_gradcam(sample, model, target_class_idx, class_name, save_path=None):
    img_raw = sample["img_triaxis"]
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tensor_img = norm(torch.from_numpy(img_raw).permute(2, 0, 1).float()).unsqueeze(0).to(DEVICE)
    
    grad_cam = GradCAM(model, model.features[-1])
    cam = grad_cam.generate(tensor_img, target_class_idx)
    
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    
    overlay_rgb = np.clip(0.6 * img_raw + 0.4 * heatmap, 0.0, 1.0)
    r_ch = np.repeat(img_raw[:, :, 0:1], 3, axis=-1)  # Sagittal
    g_ch = np.repeat(img_raw[:, :, 1:2], 3, axis=-1)  # Axial
    b_ch = np.repeat(img_raw[:, :, 2:3], 3, axis=-1)  # Coronal
    
    overlay_r = np.clip(0.6 * r_ch + 0.4 * heatmap, 0.0, 1.0)
    overlay_g = np.clip(0.6 * g_ch + 0.4 * heatmap, 0.0, 1.0)
    overlay_b = np.clip(0.6 * b_ch + 0.4 * heatmap, 0.0, 1.0)
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), facecolor="#121212")
    fig.suptitle(f"Tri-Axis Grad-CAM Attention: {class_name} | Study: {sample['StudyInstanceUID'][:24]}...",
                 fontsize=13, color="white", fontweight="bold", y=0.98)
    
    titles = [
        "1. Tri-Axis RGB Composite",
        "2. Composite + Grad-CAM",
        "3. R-Sagittal + Grad-CAM",
        "4. G-Axial + Grad-CAM",
        "5. B-Coronal + Grad-CAM"
    ]
    imgs = [img_raw, overlay_rgb, overlay_r, overlay_g, overlay_b]
    
    for ax, img, title in zip(axes, imgs, titles):
        ax.set_facecolor("#121212")
        ax.imshow(img)
        ax.set_title(title, color="white", fontsize=9.5, pad=6, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#333333")
            
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path:
        plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

# Render Grad-CAM overlays for positive test cases
triaxis_model = results["img_triaxis"]["best_model"]
print("\nRendering Multi-Channel Grad-CAM Visualizations for Tri-Axis Orthogonal Cases...")

gradcam_rendered = 0
for s_idx, t_sample in enumerate(test_samples):
    pos_classes = np.where(t_sample["labels"] == 1)[0]
    for c_idx in pos_classes:
        c_name = TARGET_COLS[c_idx]
        out_cam_file = OUT_DIR / f"gradcam_triaxis_test_{s_idx}_{c_name.replace(' ', '_')}.png"
        plot_triaxis_gradcam(t_sample, triaxis_model, c_idx, c_name, save_path=out_cam_file)
        gradcam_rendered += 1
        if gradcam_rendered >= 3:
            break
    if gradcam_rendered >= 3:
        break

print(f"\nTri-Axis vs. Sagittal Tissue AIP Benchmark completed successfully!")
