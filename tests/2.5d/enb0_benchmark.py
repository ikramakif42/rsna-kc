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
# # Multi-Backbone 2.5D Knee MRI Benchmark Suite (`enb0_benchmark.py`)
#
# **Rigorous Architecture & Evaluation Protocol:**
# - **Zero Data Leakage:**
#   - Holdout Test studies strictly isolated via **Multi-Label Stratification** before training.
#   - Remaining studies split into **5 Stratified Folds**.
#   - Volume windowing (Tissue-Windowed 2.5D AIP) computed independently per 3D volume.
# - **Tissue-Windowed Representation (Non-Overlapping Thirds):**
#   - **R Channel:** Muscle Window (FS: $p33-p60$, Non-FS: $p30-p55$)
#   - **G Channel:** Bone Window (FS: $p60-p80$, Non-FS: $p55-p77$)
#   - **B Channel:** Cartilage / Fluid Window (FS: $p80-p97$, Non-FS: $p77-p95$)
# - **Evaluated Vision Backbones (7 Modern Architectures):**
#   1. `efficientnet_b0` (ImageNet pretrained, frozen)
#   2. `efficientnet_b3` (ImageNet pretrained, frozen)
#   3. `efficientnet_v2_s` (ImageNet pretrained, frozen)
#   4. `resnet34` (ImageNet pretrained, frozen)
#   5. `resnet50` (ImageNet pretrained, frozen)
#   6. `densenet121` (ImageNet pretrained, frozen)
#   7. `densenet169` (ImageNet pretrained, frozen)
# - **Standardized Pooling & Head:**
#   - Concatenated Global Average Pooling (GAP) + Global Max Pooling (GMP) across all backbones.
#   - GAP captures diffuse fluid contrast; GMP preserves localized focal tear activations.
#   - Dropout($p=0.3$) + Linear($2 \times C$, 12).
#   - BatchNorm2d layers strictly locked in `eval()` mode permanently to prevent running-stat corruption.
# - **Pre-Flight Dry Run:**
#   - Instantiates and validates forward passes across all 7 backbones before any training begins.
# - **Sequential Diagnostic Reporting per Model:**
#   - Figure 1: Validation Loss and Validation Macro-AUC across 5 folds (dual-panel).
#   - Table 1: Per-Class Benchmark Performance Table (5-Fold OOF vs Holdout Test Macro ROC-AUC).
#   - Figure 2: 12×12 Multilabel Confusion Matrix Heatmap (standard 0.50 threshold).
#   - TSV Block: Tab-separated results for spreadsheet copy-paste.
# - **Consolidated Master ROC Curve:**
#   - Dual-panel overlay comparing all 7 models' Macro ROC curves on OOF and Holdout Test.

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
# ## 1. Configuration & Global Constants

# %%
KAGGLE_DIR = pathlib.Path("/kaggle/input/competitions/rsna-knee-abnormality-detection")
LOCAL_DIR = pathlib.Path("./rsna_data")
ROOT_DIR = KAGGLE_DIR if KAGGLE_DIR.exists() else LOCAL_DIR

TRAIN_CSV = ROOT_DIR / "train.csv"
SERIES_CSV = ROOT_DIR / "train_series.csv"
SERIES_DIR = ROOT_DIR / ("train_series" if (ROOT_DIR / "train_series").exists() else "sample_dicom/train_series")
OUT_DIR = pathlib.Path("/kaggle/working" if KAGGLE_DIR.exists() else "./tests/2.5d/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]

WINDOW_PARAMS = {
    "FS":   {"R": (33, 60), "G": (60, 80), "B": (80, 97)},   # Muscle, Bone, Cartilage/Fluid
    "NoFS": {"R": (30, 55), "G": (55, 77), "B": (77, 95)},   # Muscle, Bone, Cartilage/Fat
}

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 20
PATIENCE = 5
LR = 5e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3

MODELS_TO_BENCHMARK = [
    "efficientnet_b0",
    "efficientnet_b3",
    "efficientnet_v2_s",
    "resnet34",
    "resnet50",
    "densenet121",
    "densenet169"
]

MODEL_DISPLAY_NAMES = {
    "efficientnet_b0": "EfficientNet-B0",
    "efficientnet_b3": "EfficientNet-B3",
    "efficientnet_v2_s": "EfficientNet-V2-S",
    "resnet34": "ResNet-34",
    "resnet50": "ResNet-50",
    "densenet121": "DenseNet-121",
    "densenet169": "DenseNet-169",
}

print(f"Target Pathologies ({len(TARGET_COLS)}): {TARGET_COLS}")
print(f"Candidate Backbones ({len(MODELS_TO_BENCHMARK)}): {MODELS_TO_BENCHMARK}")

# %% [markdown]
# ## 2. Volume Loading & 2.5D Tissue-Windowing Preprocessing Functions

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
    """
    Computes tissue-windowed (non-overlapping percentile thirds) average intensity projection (AIP).
    Returns (R_channel, G_channel, B_channel, RGB_composite_resized).
    """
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


def select_best_series(study_series_df, plane="Sagittal"):
    """Selects the best series for a plane, prioritizing fluid-sensitive acquisitions."""
    plane_series = study_series_df[study_series_df["Anatomical_Plane"] == plane]
    if len(plane_series) == 0:
        return None, None
    fs_series = plane_series[plane_series["Fluid_Sensitive"] == 1]
    if len(fs_series) > 0:
        return fs_series.iloc[0]["SeriesInstanceUID"], True
    else:
        return plane_series.iloc[0]["SeriesInstanceUID"], bool(plane_series.iloc[0]["Fluid_Sensitive"])


def precompute_gold_dataset(train_csv_path, series_csv_path, series_dir_path, plane="Sagittal"):
    """
    Precomputes 2.5D tissue-windowed slices for all gold-labeled studies ONCE in memory.
    Saves massive disk I/O overhead during multi-model evaluation.
    """
    train_df = pd.read_csv(train_csv_path)
    series_df = pd.read_csv(series_csv_path)
    gold_df = train_df[train_df[TARGET_COLS[0]].notna()].copy().reset_index(drop=True)

    samples = []
    for _, row in tqdm(gold_df.iterrows(), total=len(gold_df), desc=f"Precomputing {plane} 2.5D AIP"):
        study_uid = row["StudyInstanceUID"]
        study_series = series_df[series_df["StudyInstanceUID"] == study_uid]
        best_series_uid, is_fs = select_best_series(study_series, plane=plane)
        if best_series_uid is None:
            continue

        s_path = series_dir_path / study_uid / best_series_uid
        if not s_path.exists():
            continue

        vol = load_series_volume(s_path)
        if vol is None:
            continue

        r_ch, g_ch, b_ch, rgb_img = compute_tissue_2_5d_rgb(vol, is_fs=is_fs)
        labels = row[TARGET_COLS].values.astype(np.float32)

        samples.append({
            "StudyInstanceUID": study_uid,
            "SeriesInstanceUID": best_series_uid,
            "is_fs": is_fs,
            "raw_slice": vol[:, :, vol.shape[-1] // 2],
            "r_ch": r_ch,
            "g_ch": g_ch,
            "b_ch": b_ch,
            "image": rgb_img,
            "labels": labels
        })

    print(f"Preprocessed {len(samples)} gold studies with tissue-windowed representation.")
    return samples

gold_samples = precompute_gold_dataset(TRAIN_CSV, SERIES_CSV, SERIES_DIR, plane="Sagittal")

# %% [markdown]
# ## 3. Visual Verification: Tissue-Windowed Grayscale Channel Inspection

# %%
def visualize_grayscale_channels(samples, out_dir):
    fs_sample = next((s for s in samples if s["is_fs"]), samples[0])
    nofs_sample = next((s for s in samples if not s["is_fs"]), samples[-1])

    vis_rows = [
        ("Row 1: Fluid-Sensitive (FS)", fs_sample),
        ("Row 2: Non-Fluid-Sensitive (Non-FS)", nofs_sample)
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), facecolor="#121212")
    fig.suptitle("Tissue-Windowed Representation: R, G, B Channels in Grayscale (FS vs. Non-FS)",
                 fontsize=14, color="white", fontweight="bold", y=0.98)

    titles = [
        "1. Raw Central Slice\n(Grayscale)",
        "2. R-Channel (Muscle)\n[Grayscale]",
        "3. G-Channel (Bone)\n[Grayscale]",
        "4. B-Channel (Cartilage/Fluid)\n[Grayscale]",
        "5. Combined 2.5D RGB\n(Composite)"
    ]

    for row_idx, (row_label, sample) in enumerate(vis_rows):
        raw = sample["raw_slice"]
        raw_norm = np.clip((raw - np.percentile(raw, 1)) / (np.percentile(raw, 99) - np.percentile(raw, 1) + 1e-5), 0, 1)

        axes[row_idx, 0].imshow(raw_norm, cmap="gray")
        axes[row_idx, 1].imshow(sample["r_ch"], cmap="gray")
        axes[row_idx, 2].imshow(sample["g_ch"], cmap="gray")
        axes[row_idx, 3].imshow(sample["b_ch"], cmap="gray")
        axes[row_idx, 4].imshow(sample["image"])

        axes[row_idx, 0].set_ylabel(f"{row_label}\nUID: {sample['StudyInstanceUID'][:16]}...",
                                    color="white", fontsize=10, labelpad=8)

        for c in range(5):
            if row_idx == 0:
                axes[row_idx, c].set_title(titles[c], color="white", fontsize=10.5, pad=6, fontweight="bold")
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])
            for sp in axes[row_idx, c].spines.values():
                sp.set_color("#444444")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_dir / "grayscale_channels_sample.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

visualize_grayscale_channels(gold_samples, OUT_DIR)

# %% [markdown]
# ## 4. Multi-Label Stratification & Dataset Utilities

# %%
def multilabel_stratified_split(labels, n_splits=5, seed=42):
    """Greedy multi-label stratification balancing label distributions and fold sizes."""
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


class Knee25DDataset(Dataset):
    """PyTorch Dataset reading precomputed 2.5D tissue-windowed RGB images."""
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

# NOTE: RandomHorizontalFlip is strictly omitted to prevent medial/lateral swapping.
train_transforms = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
])

# %% [markdown]
# ## 5. Unified Multi-Backbone Model Architecture & Factory

# %%
class UnifiedFrozenBackbone(nn.Module):
    """
    Universal multi-backbone wrapper supporting:
    - EfficientNet-B0, EfficientNet-B3, EfficientNet-V2-S
    - ResNet-34, ResNet-50
    - DenseNet-121, DenseNet-169

    Key Architectural Guarantees:
    - Backbone parameters are frozen (requires_grad = False).
    - Concatenated Global Average Pooling (GAP) + Global Max Pooling (GMP).
    - Trainable dropout + linear head: Linear(2 * C, num_classes).
    - train(mode) override: permanently forces backbone and all BatchNorm modules to eval(),
      preventing running-stat corruption on small batches.
    """
    def __init__(self, model_name: str, num_classes: int = 12, dropout_p: float = 0.3):
        super().__init__()
        self.model_name = model_name.lower()
        self.num_classes = num_classes

        if self.model_name == "efficientnet_b0":
            base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            self.features = base.features
            in_features = base.classifier[1].in_features  # 1280
        elif self.model_name == "efficientnet_b3":
            base = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
            self.features = base.features
            in_features = base.classifier[1].in_features  # 1536
        elif self.model_name == "efficientnet_v2_s":
            base = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
            self.features = base.features
            in_features = base.classifier[1].in_features  # 1280
        elif self.model_name == "resnet34":
            base = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            self.features = nn.Sequential(*list(base.children())[:-2])
            in_features = base.fc.in_features  # 512
        elif self.model_name == "resnet50":
            base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.features = nn.Sequential(*list(base.children())[:-2])
            in_features = base.fc.in_features  # 2048
        elif self.model_name == "densenet121":
            base = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
            self.features = nn.Sequential(base.features, nn.ReLU(inplace=True))
            in_features = base.classifier.in_features  # 1024
        elif self.model_name == "densenet169":
            base = models.densenet169(weights=models.DenseNet169_Weights.DEFAULT)
            self.features = nn.Sequential(base.features, nn.ReLU(inplace=True))
            in_features = base.classifier.in_features  # 1664
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        # Freeze all backbone parameters
        for p in self.features.parameters():
            p.requires_grad = False

        self.in_features = in_features
        self.pooled_features = in_features * 2  # GAP + GMP concatenated

        # Trainable classification head receives concatenated [GAP, GMP]
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(self.pooled_features, num_classes)
        )

    def forward(self, x):
        feat = self.features(x)
        gap = torch.mean(feat, dim=(2, 3))
        gmp = torch.amax(feat, dim=(2, 3))
        fused = torch.cat([gap, gmp], dim=1)
        return self.head(fused)

    def train(self, mode=True):
        """Keep backbone and all BatchNorm running stats permanently in eval()."""
        super().train(mode)
        self.features.eval()
        for m in self.features.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
        return self


def build_backbone_model(model_name: str, num_classes: int = 12) -> UnifiedFrozenBackbone:
    """Factory helper to build a frozen backbone with concatenated GAP+GMP pooling."""
    return UnifiedFrozenBackbone(model_name=model_name, num_classes=num_classes)

# %% [markdown]
# ## 6. Pre-Flight Dry Run: Verifying All 7 Models BEFORE Training Starts

# %%
def run_pre_flight_dry_run(model_names, num_classes=12, device=DEVICE):
    """
    Executes an end-to-end verification on all candidate backbones BEFORE training begins:
    - Instantiates each backbone and verifies ImageNet weights load
    - Performs forward pass with dummy tensor (B=2, C=3, H=224, W=224)
    - Verifies output shape is strictly (2, num_classes)
    - Confirms frozen vs trainable parameter isolation
    """
    print("\n" + "="*85)
    print("PRE-FLIGHT DRY RUN: VERIFYING ALL 7 BACKBONES BEFORE TRAINING STARTS")
    print("="*85)

    dry_run_results = []
    for m_name in model_names:
        print(f"Testing {m_name:<20}...", end=" ", flush=True)
        try:
            model = build_backbone_model(m_name, num_classes=num_classes).to(device)
            dummy_x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=device)
            with torch.no_grad():
                dummy_out = model(dummy_x)
            assert dummy_out.shape == (2, num_classes), f"Shape mismatch: {dummy_out.shape} != (2, {num_classes})"

            total_params = sum(p.numel() for p in model.parameters())
            head_params = sum(p.numel() for p in model.head.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            assert head_params == trainable_params, "Backbone parameter leakage: trainable != head params!"

            print(f"PASSED | InFeat={model.in_features:<4} | Pooled={model.pooled_features:<4} | HeadParams={head_params:<6,} | OutShape={list(dummy_out.shape)}")
            dry_run_results.append({
                "Model": m_name,
                "In_Features": model.in_features,
                "Pooled_Features": model.pooled_features,
                "Head_Params": head_params,
                "Total_Params": total_params,
                "Status": "PASSED"
            })
            del model, dummy_x, dummy_out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"FAILED! Error: {e}")
            raise RuntimeError(f"Pre-flight dry run failed for model {m_name}: {e}")

    print("="*85)
    print("ALL 7 BACKBONES SUCCESSFULLY VALIDATED! ZERO ISSUES FOUND. PROCEEDING TO BENCHMARK.")
    print("="*85 + "\n")
    return dry_run_results

dry_run_summary = run_pre_flight_dry_run(MODELS_TO_BENCHMARK, num_classes=len(TARGET_COLS), device=DEVICE)

# %% [markdown]
# ## 7. Core Training, Evaluation & Metric Computation Engines

# %%
def compute_macro_auc(targets, preds):
    """Calculates macro-average ROC-AUC and per-class AUCs across all columns."""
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


def compute_macro_roc_curve(targets, preds, num_points=200):
    """Computes a smooth macro ROC curve by interpolating TPR over a uniform FPR grid."""
    mean_fpr = np.linspace(0.0, 1.0, num_points)
    tprs = []
    aucs = []
    for c in range(targets.shape[1]):
        y_t = targets[:, c]
        y_p = preds[:, c]
        if len(np.unique(y_t)) > 1:
            fpr, tpr, _ = roc_curve(y_t, y_p)
            auc_val = roc_auc_score(y_t, y_p)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(auc_val)
    mean_tpr = np.mean(tprs, axis=0) if len(tprs) > 0 else mean_fpr
    mean_tpr[-1] = 1.0
    macro_auc = float(np.mean(aucs)) if len(aucs) > 0 else 0.5
    return mean_fpr, mean_tpr, macro_auc


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Trains classification head for one epoch."""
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
    """Evaluates model on validation or test dataset."""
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

# %% [markdown]
# ## 8. Diagnostic Reporting Functions (Executed per Model)

# %%
def plot_learning_curves(fold_histories, model_name, save_dir):
    """Figure 1: Dual-panel learning curves (Left: Val Loss, Right: Val Macro-AUC)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), facecolor="#121212")

    for fold_idx, h in enumerate(fold_histories):
        axes[0].plot(h["val_loss"], label=f"Fold {fold_idx+1} Val Loss", alpha=0.85)
        axes[1].plot(h["val_auc"], label=f"Fold {fold_idx+1} Val AUC", alpha=0.85)

    axes[0].set_title(f"{model_name} — Validation Loss across Epochs", color="white", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch", color="white")
    axes[0].set_ylabel("Unweighted BCE Loss", color="white")
    axes[0].legend(facecolor="#222222", edgecolor="#444444", labelcolor="white", fontsize=8.5)
    axes[0].grid(True, alpha=0.2)

    axes[1].set_title(f"{model_name} — Validation Macro ROC-AUC across Epochs", color="white", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch", color="white")
    axes[1].set_ylabel("Macro ROC-AUC", color="white")
    axes[1].legend(facecolor="#222222", edgecolor="#444444", labelcolor="white", fontsize=8.5)
    axes[1].grid(True, alpha=0.2)

    plt.tight_layout()
    safe_name = model_name.lower().replace('-', '_').replace(' ', '_')
    plt.savefig(save_dir / f"{safe_name}_learning_curves.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()


def safe_div(n, d, default=0.0):
    """Zero-division safe float division."""
    return float(n / d) if d > 0 else default


def compute_rank_auc(y_true, y_score):
    """Calculates Wilcoxon-Mann-Whitney ROC-AUC matching sklearn to machine precision."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(u / (len(pos) * len(neg)))


def compute_average_precision(y_true, y_score):
    """Calculates PR-AUC (Average Precision) by trapezoidal integration of PR curve."""
    pos_count = int(np.sum(y_true == 1))
    if pos_count == 0:
        return 0.0
    order = np.argsort(-y_score)
    y_eval = y_true[order]
    tp = np.cumsum(y_eval == 1)
    fp = np.cumsum(y_eval == 0)
    precision = tp / (tp + fp)
    recall = tp / pos_count
    recall_diff = np.diff(np.concatenate(([0.0], recall)))
    return float(np.sum(precision * recall_diff))


def compute_brier(y_true, y_probs):
    """Mean squared error between binary labels and predicted probabilities."""
    return float(np.mean((y_true - y_probs) ** 2))


def compute_logloss(y_true, y_probs, eps=1e-15):
    """Binary cross-entropy loss with epsilon clipping."""
    p_clip = np.clip(y_probs, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))


def compute_f1_at_t(y_true, y_probs, t):
    """Computes F1-score for binary targets at decision threshold t."""
    yp = (y_probs >= t).astype(float)
    tp = int(np.sum((y_true == 1) & (yp == 1)))
    fp = int(np.sum((y_true == 0) & (yp == 1)))
    fn = int(np.sum((y_true == 1) & (yp == 0)))
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    return safe_div(2 * prec * rec, prec + rec)


def find_optimal_threshold(y_true, y_probs):
    """Finds the decision threshold t in [0.05, 0.95] that maximizes F1-score on OOF."""
    best_t = 0.50
    best_f1 = 0.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = compute_f1_at_t(y_true, y_probs, t)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def compute_binary_stats(y_true, y_probs, threshold=0.5):
    """
    Computes all standard binary classification metrics at a given decision threshold:
    Total, Positives, Prevalence, TP, FP, TN, FN, Accuracy, Balanced Accuracy,
    Sensitivity, Specificity, Precision, NPV, F1, F2, MCC, ROC-AUC, PR-AUC, Brier, Log Loss.
    """
    yp = (y_probs >= threshold).astype(float)
    total = len(y_true)
    pos = int(np.sum(y_true == 1))
    prev = safe_div(pos, total)
    tp = int(np.sum((y_true == 1) & (yp == 1)))
    fp = int(np.sum((y_true == 0) & (yp == 1)))
    tn = int(np.sum((y_true == 0) & (yp == 0)))
    fn = int(np.sum((y_true == 1) & (yp == 0)))

    acc = safe_div(tp + tn, total)
    sens = safe_div(tp, tp + fn)
    spec = safe_div(tn, tn + fp)
    bal_acc = 0.5 * (sens + spec)
    prec = safe_div(tp, tp + fp)
    npv = safe_div(tn, tn + fn)
    f1 = safe_div(2 * prec * sens, prec + sens)
    f2 = safe_div(5 * prec * sens, 4 * prec + sens)

    mcc_denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = safe_div(float(tp * tn - fp * fn), mcc_denom)

    auc = compute_rank_auc(y_true, y_probs)
    ap = compute_average_precision(y_true, y_probs)
    brier = compute_brier(y_true, y_probs)
    ll = compute_logloss(y_true, y_probs)

    return {
        "total": total, "pos": pos, "prev": prev,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "acc": acc, "bal_acc": bal_acc, "sens": sens, "spec": spec,
        "prec": prec, "npv": npv, "f1": f1, "f2": f2, "mcc": mcc,
        "auc": auc, "ap": ap, "brier": brier, "logloss": ll
    }


def build_side_by_side_table(model_name, oof_targets, oof_preds, test_targets, test_preds, threshold=0.5):
    """
    Builds the publication-grade wide side-by-side results DataFrame:
    Each row is a Pathology (or OVERALL_MACRO, OVERALL_MICRO, OVERALL_WEIGHTED) for the model.
    Columns place all OOF metrics side-by-side with Holdout Test metrics.
    """
    rows = []
    n_classes = len(TARGET_COLS)
    oof_per_class = []
    test_per_class = []
    opt_thresholds = []
    oof_calib_f1s = []
    test_frozen_f1s = []

    for c in range(n_classes):
        # 1. Base statistics at 0.50 threshold
        o_stat = compute_binary_stats(oof_targets[:, c], oof_preds[:, c], threshold=threshold)
        t_stat = compute_binary_stats(test_targets[:, c], test_preds[:, c], threshold=threshold)

        # 2. Optimal threshold calibrated on OOF (maximizing F1)
        opt_t, oof_cal_f1 = find_optimal_threshold(oof_targets[:, c], oof_preds[:, c])

        # 3. Holdout Test evaluated strictly at frozen OOF optimal threshold (zero leakage!)
        test_froz_f1 = compute_f1_at_t(test_targets[:, c], test_preds[:, c], opt_t)

        oof_per_class.append(o_stat)
        test_per_class.append(t_stat)
        opt_thresholds.append(opt_t)
        oof_calib_f1s.append(oof_cal_f1)
        test_frozen_f1s.append(test_froz_f1)

        rows.append({
            "Model": model_name,
            "Pathology": TARGET_COLS[c],
            # OOF Columns
            "OOF_Total": o_stat["total"], "OOF_Pos": o_stat["pos"], "OOF_Prev": round(o_stat["prev"], 4),
            "OOF_TP": o_stat["tp"], "OOF_FP": o_stat["fp"], "OOF_TN": o_stat["tn"], "OOF_FN": o_stat["fn"],
            "OOF_ROC_AUC": round(o_stat["auc"], 4), "OOF_PR_AUC": round(o_stat["ap"], 4),
            "OOF_Accuracy": round(o_stat["acc"], 4), "OOF_Balanced_Acc": round(o_stat["bal_acc"], 4),
            "OOF_Sensitivity": round(o_stat["sens"], 4), "OOF_Specificity": round(o_stat["spec"], 4),
            "OOF_Precision": round(o_stat["prec"], 4), "OOF_NPV": round(o_stat["npv"], 4),
            "OOF_F1": round(o_stat["f1"], 4), "OOF_F2": round(o_stat["f2"], 4), "OOF_MCC": round(o_stat["mcc"], 4),
            "OOF_Brier": round(o_stat["brier"], 4), "OOF_LogLoss": round(o_stat["logloss"], 4),
            "OOF_Opt_Threshold": round(opt_t, 2), "OOF_Calib_F1": round(oof_cal_f1, 4),
            # Test Columns
            "Test_Total": t_stat["total"], "Test_Pos": t_stat["pos"], "Test_Prev": round(t_stat["prev"], 4),
            "Test_TP": t_stat["tp"], "Test_FP": t_stat["fp"], "Test_TN": t_stat["tn"], "Test_FN": t_stat["fn"],
            "Test_ROC_AUC": round(t_stat["auc"], 4), "Test_PR_AUC": round(t_stat["ap"], 4),
            "Test_Accuracy": round(t_stat["acc"], 4), "Test_Balanced_Acc": round(t_stat["bal_acc"], 4),
            "Test_Sensitivity": round(t_stat["sens"], 4), "Test_Specificity": round(t_stat["spec"], 4),
            "Test_Precision": round(t_stat["prec"], 4), "Test_NPV": round(t_stat["npv"], 4),
            "Test_F1": round(t_stat["f1"], 4), "Test_F2": round(t_stat["f2"], 4), "Test_MCC": round(t_stat["mcc"], 4),
            "Test_Brier": round(t_stat["brier"], 4), "Test_LogLoss": round(t_stat["logloss"], 4),
            "Test_Frozen_Opt_F1": round(test_froz_f1, 4)
        })

    # Summary Row 1: OVERALL_MACRO (Unweighted average across pathologies)
    rows.append({
        "Model": model_name,
        "Pathology": "OVERALL_MACRO",
        "OOF_Total": len(oof_targets), "OOF_Pos": sum(x["pos"] for x in oof_per_class),
        "OOF_Prev": round(float(np.mean([x["prev"] for x in oof_per_class])), 4),
        "OOF_TP": sum(x["tp"] for x in oof_per_class), "OOF_FP": sum(x["fp"] for x in oof_per_class),
        "OOF_TN": sum(x["tn"] for x in oof_per_class), "OOF_FN": sum(x["fn"] for x in oof_per_class),
        "OOF_ROC_AUC": round(float(np.mean([x["auc"] for x in oof_per_class])), 4),
        "OOF_PR_AUC": round(float(np.mean([x["ap"] for x in oof_per_class])), 4),
        "OOF_Accuracy": round(float(np.mean([x["acc"] for x in oof_per_class])), 4),
        "OOF_Balanced_Acc": round(float(np.mean([x["bal_acc"] for x in oof_per_class])), 4),
        "OOF_Sensitivity": round(float(np.mean([x["sens"] for x in oof_per_class])), 4),
        "OOF_Specificity": round(float(np.mean([x["spec"] for x in oof_per_class])), 4),
        "OOF_Precision": round(float(np.mean([x["prec"] for x in oof_per_class])), 4),
        "OOF_NPV": round(float(np.mean([x["npv"] for x in oof_per_class])), 4),
        "OOF_F1": round(float(np.mean([x["f1"] for x in oof_per_class])), 4),
        "OOF_F2": round(float(np.mean([x["f2"] for x in oof_per_class])), 4),
        "OOF_MCC": round(float(np.mean([x["mcc"] for x in oof_per_class])), 4),
        "OOF_Brier": round(float(np.mean([x["brier"] for x in oof_per_class])), 4),
        "OOF_LogLoss": round(float(np.mean([x["logloss"] for x in oof_per_class])), 4),
        "OOF_Opt_Threshold": round(float(np.mean(opt_thresholds)), 2),
        "OOF_Calib_F1": round(float(np.mean(oof_calib_f1s)), 4),
        # Test Macro
        "Test_Total": len(test_targets), "Test_Pos": sum(x["pos"] for x in test_per_class),
        "Test_Prev": round(float(np.mean([x["prev"] for x in test_per_class])), 4),
        "Test_TP": sum(x["tp"] for x in test_per_class), "Test_FP": sum(x["fp"] for x in test_per_class),
        "Test_TN": sum(x["tn"] for x in test_per_class), "Test_FN": sum(x["fn"] for x in test_per_class),
        "Test_ROC_AUC": round(float(np.mean([x["auc"] for x in test_per_class])), 4),
        "Test_PR_AUC": round(float(np.mean([x["ap"] for x in test_per_class])), 4),
        "Test_Accuracy": round(float(np.mean([x["acc"] for x in test_per_class])), 4),
        "Test_Balanced_Acc": round(float(np.mean([x["bal_acc"] for x in test_per_class])), 4),
        "Test_Sensitivity": round(float(np.mean([x["sens"] for x in test_per_class])), 4),
        "Test_Specificity": round(float(np.mean([x["spec"] for x in test_per_class])), 4),
        "Test_Precision": round(float(np.mean([x["prec"] for x in test_per_class])), 4),
        "Test_NPV": round(float(np.mean([x["npv"] for x in test_per_class])), 4),
        "Test_F1": round(float(np.mean([x["f1"] for x in test_per_class])), 4),
        "Test_F2": round(float(np.mean([x["f2"] for x in test_per_class])), 4),
        "Test_MCC": round(float(np.mean([x["mcc"] for x in test_per_class])), 4),
        "Test_Brier": round(float(np.mean([x["brier"] for x in test_per_class])), 4),
        "Test_LogLoss": round(float(np.mean([x["logloss"] for x in test_per_class])), 4),
        "Test_Frozen_Opt_F1": round(float(np.mean(test_frozen_f1s)), 4)
    })

    # Summary Row 2: OVERALL_MICRO (Global pooled across all samples and pathologies)
    o_mic = compute_binary_stats(oof_targets.ravel(), oof_preds.ravel(), threshold=threshold)
    t_mic = compute_binary_stats(test_targets.ravel(), test_preds.ravel(), threshold=threshold)
    opt_t_mic, oof_cal_f1_mic = find_optimal_threshold(oof_targets.ravel(), oof_preds.ravel())
    test_froz_f1_mic = compute_f1_at_t(test_targets.ravel(), test_preds.ravel(), opt_t_mic)

    rows.append({
        "Model": model_name,
        "Pathology": "OVERALL_MICRO",
        "OOF_Total": o_mic["total"], "OOF_Pos": o_mic["pos"], "OOF_Prev": round(o_mic["prev"], 4),
        "OOF_TP": o_mic["tp"], "OOF_FP": o_mic["fp"], "OOF_TN": o_mic["tn"], "OOF_FN": o_mic["fn"],
        "OOF_ROC_AUC": round(o_mic["auc"], 4), "OOF_PR_AUC": round(o_mic["ap"], 4),
        "OOF_Accuracy": round(o_mic["acc"], 4), "OOF_Balanced_Acc": round(o_mic["bal_acc"], 4),
        "OOF_Sensitivity": round(o_mic["sens"], 4), "OOF_Specificity": round(o_mic["spec"], 4),
        "OOF_Precision": round(o_mic["prec"], 4), "OOF_NPV": round(o_mic["npv"], 4),
        "OOF_F1": round(o_mic["f1"], 4), "OOF_F2": round(o_mic["f2"], 4), "OOF_MCC": round(o_mic["mcc"], 4),
        "OOF_Brier": round(o_mic["brier"], 4), "OOF_LogLoss": round(o_mic["logloss"], 4),
        "OOF_Opt_Threshold": round(opt_t_mic, 2), "OOF_Calib_F1": round(oof_cal_f1_mic, 4),
        # Test Micro
        "Test_Total": t_mic["total"], "Test_Pos": t_mic["pos"], "Test_Prev": round(t_mic["prev"], 4),
        "Test_TP": t_mic["tp"], "Test_FP": t_mic["fp"], "Test_TN": t_mic["tn"], "Test_FN": t_mic["fn"],
        "Test_ROC_AUC": round(t_mic["auc"], 4), "Test_PR_AUC": round(t_mic["ap"], 4),
        "Test_Accuracy": round(t_mic["acc"], 4), "Test_Balanced_Acc": round(t_mic["bal_acc"], 4),
        "Test_Sensitivity": round(t_mic["sens"], 4), "Test_Specificity": round(t_mic["spec"], 4),
        "Test_Precision": round(t_mic["prec"], 4), "Test_NPV": round(t_mic["npv"], 4),
        "Test_F1": round(t_mic["f1"], 4), "Test_F2": round(t_mic["f2"], 4), "Test_MCC": round(t_mic["mcc"], 4),
        "Test_Brier": round(t_mic["brier"], 4), "Test_LogLoss": round(t_mic["logloss"], 4),
        "Test_Frozen_Opt_F1": round(test_froz_f1_mic, 4)
    })

    # Summary Row 3: OVERALL_WEIGHTED (Pathology-weighted average by positive prevalence support)
    oof_weights = np.array([x["pos"] for x in oof_per_class], dtype=float)
    oof_w_norm = oof_weights / np.maximum(np.sum(oof_weights), 1.0)
    test_weights = np.array([x["pos"] for x in test_per_class], dtype=float)
    test_w_norm = test_weights / np.maximum(np.sum(test_weights), 1.0)

    rows.append({
        "Model": model_name,
        "Pathology": "OVERALL_WEIGHTED",
        "OOF_Total": len(oof_targets), "OOF_Pos": sum(x["pos"] for x in oof_per_class),
        "OOF_Prev": round(float(np.sum(oof_w_norm * [x["prev"] for x in oof_per_class])), 4),
        "OOF_TP": sum(x["tp"] for x in oof_per_class), "OOF_FP": sum(x["fp"] for x in oof_per_class),
        "OOF_TN": sum(x["tn"] for x in oof_per_class), "OOF_FN": sum(x["fn"] for x in oof_per_class),
        "OOF_ROC_AUC": round(float(np.sum(oof_w_norm * [x["auc"] for x in oof_per_class])), 4),
        "OOF_PR_AUC": round(float(np.sum(oof_w_norm * [x["ap"] for x in oof_per_class])), 4),
        "OOF_Accuracy": round(float(np.sum(oof_w_norm * [x["acc"] for x in oof_per_class])), 4),
        "OOF_Balanced_Acc": round(float(np.sum(oof_w_norm * [x["bal_acc"] for x in oof_per_class])), 4),
        "OOF_Sensitivity": round(float(np.sum(oof_w_norm * [x["sens"] for x in oof_per_class])), 4),
        "OOF_Specificity": round(float(np.sum(oof_w_norm * [x["spec"] for x in oof_per_class])), 4),
        "OOF_Precision": round(float(np.sum(oof_w_norm * [x["prec"] for x in oof_per_class])), 4),
        "OOF_NPV": round(float(np.sum(oof_w_norm * [x["npv"] for x in oof_per_class])), 4),
        "OOF_F1": round(float(np.sum(oof_w_norm * [x["f1"] for x in oof_per_class])), 4),
        "OOF_F2": round(float(np.sum(oof_w_norm * [x["f2"] for x in oof_per_class])), 4),
        "OOF_MCC": round(float(np.sum(oof_w_norm * [x["mcc"] for x in oof_per_class])), 4),
        "OOF_Brier": round(float(np.sum(oof_w_norm * [x["brier"] for x in oof_per_class])), 4),
        "OOF_LogLoss": round(float(np.sum(oof_w_norm * [x["logloss"] for x in oof_per_class])), 4),
        "OOF_Opt_Threshold": round(float(np.sum(oof_w_norm * opt_thresholds)), 2),
        "OOF_Calib_F1": round(float(np.sum(oof_w_norm * oof_calib_f1s)), 4),
        # Test Weighted
        "Test_Total": len(test_targets), "Test_Pos": sum(x["pos"] for x in test_per_class),
        "Test_Prev": round(float(np.sum(test_w_norm * [x["prev"] for x in test_per_class])), 4),
        "Test_TP": sum(x["tp"] for x in test_per_class), "Test_FP": sum(x["fp"] for x in test_per_class),
        "Test_TN": sum(x["tn"] for x in test_per_class), "Test_FN": sum(x["fn"] for x in test_per_class),
        "Test_ROC_AUC": round(float(np.sum(test_w_norm * [x["auc"] for x in test_per_class])), 4),
        "Test_PR_AUC": round(float(np.sum(test_w_norm * [x["ap"] for x in test_per_class])), 4),
        "Test_Accuracy": round(float(np.sum(test_w_norm * [x["acc"] for x in test_per_class])), 4),
        "Test_Balanced_Acc": round(float(np.sum(test_w_norm * [x["bal_acc"] for x in test_per_class])), 4),
        "Test_Sensitivity": round(float(np.sum(test_w_norm * [x["sens"] for x in test_per_class])), 4),
        "Test_Specificity": round(float(np.sum(test_w_norm * [x["spec"] for x in test_per_class])), 4),
        "Test_Precision": round(float(np.sum(test_w_norm * [x["prec"] for x in test_per_class])), 4),
        "Test_NPV": round(float(np.sum(test_w_norm * [x["npv"] for x in test_per_class])), 4),
        "Test_F1": round(float(np.sum(test_w_norm * [x["f1"] for x in test_per_class])), 4),
        "Test_F2": round(float(np.sum(test_w_norm * [x["f2"] for x in test_per_class])), 4),
        "Test_MCC": round(float(np.sum(test_w_norm * [x["mcc"] for x in test_per_class])), 4),
        "Test_Brier": round(float(np.sum(test_w_norm * [x["brier"] for x in test_per_class])), 4),
        "Test_LogLoss": round(float(np.sum(test_w_norm * [x["logloss"] for x in test_per_class])), 4),
        "Test_Frozen_Opt_F1": round(float(np.sum(test_w_norm * test_frozen_f1s)), 4)
    })

    return pd.DataFrame(rows)


def build_comprehensive_metrics_table(oof_targets, oof_preds, test_targets, test_preds, threshold=0.5):
    """Alias for backwards compatibility."""
    return build_side_by_side_table("Model", oof_targets, oof_preds, test_targets, test_preds, threshold=threshold)


def plot_multilabel_confusion_matrix(oof_targets, oof_preds, model_name, save_dir):
    """Figure 2: 12x12 Multilabel Confusion Matrix Heatmap at standard 0.50 threshold."""
    y_true = oof_targets.astype(float)
    y_pred_bin = (oof_preds >= 0.5).astype(float)

    cm_12x12 = y_pred_bin.T @ y_true  # Rows: Predicted i, Columns: True j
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

    cbar_kws = {"label": "Fraction of True Positives per Class (Sensitivity on Diagonal)"}
    sns.heatmap(cm_norm, annot=annot_labels, fmt="", cmap="Blues", cbar=True, ax=ax,
                vmin=0.0, vmax=1.0, cbar_kws=cbar_kws,
                annot_kws={"size": 8.5, "fontweight": "bold", "color": "white"})

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color("white")
    cbar.ax.yaxis.label.set_size(10.5)
    cbar.ax.tick_params(colors="white")

    oof_macro, _ = compute_macro_auc(oof_targets, oof_preds)
    ax.set_title(f"{model_name} — 12x12 Multilabel Confusion Matrix (0.50 Threshold | OOF Macro AUC: {oof_macro:.4f})\n"
                 f"Diagonal = True Positives (Per-Class Sensitivity) | Off-Diagonal = Cross-Label Co-predictions",
                 color="white", fontsize=12, fontweight="bold", pad=14)

    ax.set_ylabel("PREDICTED LABELS", color="white", fontsize=12, fontweight="bold", labelpad=12)
    ax.set_xlabel("TRUE LABELS", color="white", fontsize=12, fontweight="bold", labelpad=12)
    ax.set_yticklabels(TARGET_COLS, rotation=0, color="white", fontsize=10, fontweight="bold")
    ax.set_xticklabels(TARGET_COLS, rotation=45, ha="right", color="white", fontsize=10, fontweight="bold")
    ax.tick_params(colors="white")

    plt.tight_layout()
    safe_name = model_name.lower().replace('-', '_').replace(' ', '_')
    plt.savefig(save_dir / f"{safe_name}_confusion_matrix.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()


def print_csv_results(model_name, metrics_df, save_dir=None):
    """Prints comprehensive Comma-Separated Values (CSV) block for instant spreadsheet pasting."""
    print(f"\n--- COMMA-SEPARATED RESULTS (CSV) FOR SPREADSHEET ({model_name}) ---")
    csv_str = metrics_df.to_csv(index=False)
    print(csv_str)
    print(f"--- END CSV BLOCK ({model_name}) ---\n")

    if save_dir:
        safe_name = model_name.lower().replace('-', '_').replace(' ', '_')
        csv_path = save_dir / f"{safe_name}_comprehensive_metrics.csv"
        metrics_df.to_csv(csv_path, index=False)
        print(f"Saved {model_name} metrics to: {csv_path}")

# %% [markdown]
# ## 9. Single-Model 5-Fold Training & Evaluation Orchestrator

# %%
def train_and_evaluate_single_model(model_name, cv_samples, cv_fold_indices, test_samples, device=DEVICE):
    """
    Orchestrates the complete 5-fold cross-validation and holdout test evaluation for one model.
    Runs warmup + cosine scheduling, early stopping, and returns full predictions.
    """
    disp_name = MODEL_DISPLAY_NAMES[model_name]
    print("\n" + "="*85)
    print(f"STARTING 5-FOLD CV: {disp_name.upper()} (Frozen Backbone + GAP+GMP + Unweighted BCE)")
    print("="*85)

    oof_preds = np.zeros((len(cv_samples), len(TARGET_COLS)))
    oof_targets = np.zeros((len(cv_samples), len(TARGET_COLS)))
    fold_models = []
    fold_histories = []

    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(max(1, WARMUP_EPOCHS))
        progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
        return max(1e-3, 0.5 * (1.0 + np.cos(np.pi * progress)))

    for fold in range(5):
        val_idx = cv_fold_indices[fold]
        train_idx = np.concatenate([cv_fold_indices[f] for f in range(5) if f != fold])

        train_fold = [cv_samples[i] for i in train_idx]
        val_fold = [cv_samples[i] for i in val_idx]

        train_loader = DataLoader(Knee25DDataset(train_fold, transform=train_transforms), batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(Knee25DDataset(val_fold), batch_size=BATCH_SIZE, shuffle=False)

        model = build_backbone_model(model_name, num_classes=len(TARGET_COLS)).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        best_val_loss = float("inf")
        best_macro_auc = 0.0
        patience_counter = 0
        best_weights = None
        history = {"train_loss": [], "val_loss": [], "val_auc": []}

        for epoch in range(1, EPOCHS + 1):
            tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_macro_auc, _, _, _ = evaluate(model, val_loader, criterion, device)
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
                break

        model.load_state_dict(best_weights)
        _, fold_auc, _, val_targets, val_preds = evaluate(model, val_loader, criterion, device)
        oof_preds[val_idx] = val_preds
        oof_targets[val_idx] = val_targets
        fold_models.append(model)
        fold_histories.append(history)
        print(f"  [{disp_name} Fold {fold+1}/5] Best Val Loss: {best_val_loss:.4f} | Val Macro-AUC: {fold_auc:.4f}")

    oof_macro_auc, _ = compute_macro_auc(oof_targets, oof_preds)

    # 5-Fold Ensemble Inference on Holdout Test Studies
    test_loader = DataLoader(Knee25DDataset(test_samples), batch_size=BATCH_SIZE, shuffle=False)
    test_targets = np.array([s["labels"] for s in test_samples])
    ensemble_test_preds = np.zeros((len(test_samples), len(TARGET_COLS)))

    for m in fold_models:
        m.eval()
        with torch.no_grad():
            preds = []
            for imgs, _, _ in test_loader:
                probs = torch.sigmoid(m(imgs.to(device))).cpu().numpy()
                preds.append(probs)
            ensemble_test_preds += np.vstack(preds) / len(fold_models)

    test_macro_auc, _ = compute_macro_auc(test_targets, ensemble_test_preds)

    # Clean up fold models to preserve GPU memory
    del fold_models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "model_name": model_name,
        "disp_name": disp_name,
        "oof_targets": oof_targets,
        "oof_preds": oof_preds,
        "test_targets": test_targets,
        "test_preds": ensemble_test_preds,
        "oof_macro_auc": oof_macro_auc,
        "test_macro_auc": test_macro_auc,
        "histories": fold_histories
    }

# %% [markdown]
# ## 10. Master Benchmark Execution Loop (Sequential per Model — No Intervening Cells)
#
# Runs all 7 backbones sequentially. For each model, outputs:
# 1. Dual-panel learning curves (Figure 1)
# 2. Per-class performance table (Table 1)
# 3. 12x12 confusion matrix heatmap (Figure 2)
# 4. Tab-separated results block (TSV)

# %%
all_model_results = {}

for m_idx, m_name in enumerate(MODELS_TO_BENCHMARK):
    disp_name = MODEL_DISPLAY_NAMES[m_name]
    print("\n" + "#"*90)
    print(f"BENCHMARKING MODEL [{m_idx+1}/{len(MODELS_TO_BENCHMARK)}]: {disp_name.upper()}")
    print("#"*90)

    # 1. Train 5 Folds & Evaluate on Test
    res = train_and_evaluate_single_model(m_name, cv_samples, cv_fold_indices, test_samples, device=DEVICE)
    all_model_results[m_name] = res

    # 2. Output 1: Dual-Panel Learning Curves (Val Loss & Val Macro-AUC)
    plot_learning_curves(res["histories"], disp_name, OUT_DIR)

    # 3. Output 2: Comprehensive Benchmark Performance Table (Side-by-Side OOF & Test)
    metrics_df = build_side_by_side_table(disp_name, res["oof_targets"], res["oof_preds"], res["test_targets"], res["test_preds"])
    print("\n" + "="*95)
    print(f"COMPREHENSIVE BENCHMARK PERFORMANCE TABLE (SIDE-BY-SIDE): {disp_name.upper()}")
    print("="*95)
    disp_cols = [
        "Pathology", "OOF_Pos", "OOF_ROC_AUC", "OOF_Accuracy", "OOF_Sensitivity", "OOF_Specificity", "OOF_Precision", "OOF_F1", "OOF_MCC",
        "Test_Pos", "Test_ROC_AUC", "Test_Accuracy", "Test_Sensitivity", "Test_Specificity", "Test_Precision", "Test_F1", "Test_MCC"
    ]
    print(metrics_df[disp_cols].to_string(index=False))
    print("="*95)
    print(f"5-Fold OOF Macro ROC-AUC:      {res['oof_macro_auc']:.4f}")
    print(f"Holdout Test Macro ROC-AUC:    {res['test_macro_auc']:.4f}")
    print("="*95)

    # 4. Output 3: 12x12 Multilabel Confusion Matrix Heatmap
    plot_multilabel_confusion_matrix(res["oof_targets"], res["oof_preds"], disp_name, OUT_DIR)

    # 5. Output 4: Comprehensive Comma-Separated Results Block (CSV) for Spreadsheet Copy-Pasting
    print_csv_results(disp_name, metrics_df, save_dir=OUT_DIR)

print("\nAll 7 Candidate Backbones Evaluated Successfully!")

# %% [markdown]
# ## 11. Consolidated Multi-Model Macro ROC Comparison & Final Leaderboard

# %%
def plot_consolidated_macro_roc(results_dict, save_dir):
    """
    Figure: Dual-panel plot comparing Macro ROC curves of ALL 7 models simultaneously:
    - Left Panel: 5-Fold Cross-Validation OOF Macro ROC Curves
    - Right Panel: Holdout Test Macro ROC Curves (5-Fold Ensemble)
    """
    fig, (ax_oof, ax_test) = plt.subplots(1, 2, figsize=(22, 9.5), facecolor="#121212")
    palette = sns.color_palette("bright", n_colors=len(results_dict))

    ax_oof.set_facecolor("#121212")
    ax_test.set_facecolor("#121212")

    # Sort models by OOF Macro-AUC descending for clean legend ordering
    sorted_items = sorted(results_dict.items(), key=lambda kv: kv[1]["oof_macro_auc"], reverse=True)

    for idx, (m_key, res) in enumerate(sorted_items):
        color = palette[idx]
        d_name = res["disp_name"]

        # OOF Macro Curve
        fpr_oof, tpr_oof, auc_oof = compute_macro_roc_curve(res["oof_targets"], res["oof_preds"])
        ax_oof.plot(fpr_oof, tpr_oof, color=color, lw=2.8, alpha=0.9,
                    label=f"{d_name:<18} (OOF Macro = {auc_oof:.4f})")

        # Test Macro Curve
        fpr_test, tpr_test, auc_test = compute_macro_roc_curve(res["test_targets"], res["test_preds"])
        ax_test.plot(fpr_test, tpr_test, color=color, lw=2.8, alpha=0.9,
                     label=f"{d_name:<18} (Test Macro = {auc_test:.4f})")

    # Random chance reference line
    ax_oof.plot([0, 1], [0, 1], color="#666666", linestyle="--", lw=1.5, label="Random Chance (0.500)")
    ax_test.plot([0, 1], [0, 1], color="#666666", linestyle="--", lw=1.5, label="Random Chance (0.500)")

    ax_oof.set_title("5-Fold Cross-Validation: OOF Macro ROC Curves (All 7 Models)",
                     fontsize=13.5, color="white", fontweight="bold", pad=14)
    ax_oof.set_xlabel("False Positive Rate (1 - Specificity)", color="white", fontsize=11.5)
    ax_oof.set_ylabel("True Positive Rate (Sensitivity)", color="white", fontsize=11.5)
    ax_oof.grid(True, linestyle="--", alpha=0.25)
    ax_oof.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=9.5)

    ax_test.set_title("Holdout Test: 5-Fold Ensemble Macro ROC Curves (All 7 Models)",
                      fontsize=13.5, color="white", fontweight="bold", pad=14)
    ax_test.set_xlabel("False Positive Rate (1 - Specificity)", color="white", fontsize=11.5)
    ax_test.set_ylabel("True Positive Rate (Sensitivity)", color="white", fontsize=11.5)
    ax_test.grid(True, linestyle="--", alpha=0.25)
    ax_test.legend(loc="lower right", facecolor="#1c1c1c", edgecolor="#444444", labelcolor="white", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(save_dir / "consolidated_multi_model_macro_roc.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

plot_consolidated_macro_roc(all_model_results, OUT_DIR)


# Print Final Multi-Backbone Leaderboard & TSV Block
leaderboard_rows = []
for m_key, res in all_model_results.items():
    leaderboard_rows.append({
        "Model": res["disp_name"],
        "5-Fold OOF Macro-AUC": res["oof_macro_auc"],
        "Holdout Test Macro-AUC": res["test_macro_auc"]
    })

df_leaderboard = pd.DataFrame(leaderboard_rows).sort_values(by="5-Fold OOF Macro-AUC", ascending=False).reset_index(drop=True)
df_leaderboard.index = df_leaderboard.index + 1

print("\n" + "="*85)
print("FINAL MULTI-BACKBONE BENCHMARK LEADERBOARD (SORTED BY 5-FOLD OOF MACRO-AUC)")
print("="*85)
print(df_leaderboard.to_string())
print("="*85)

print("\n--- FINAL LEADERBOARD CSV FOR SPREADSHEET ---")
print("Rank,Model,5Fold_OOF_Macro_AUC,Holdout_Test_Macro_AUC")
csv_leaderboard_lines = ["Rank,Model,5Fold_OOF_Macro_AUC,Holdout_Test_Macro_AUC"]
for rank, row in df_leaderboard.iterrows():
    line = f"{rank},{row['Model']},{row['5-Fold OOF Macro-AUC']:.4f},{row['Holdout Test Macro-AUC']:.4f}"
    print(line)
    csv_leaderboard_lines.append(line)
print("--- END FINAL LEADERBOARD CSV ---\n")

with open(OUT_DIR / "final_leaderboard.csv", "w", encoding="utf-8") as f:
    f.write("\n".join(csv_leaderboard_lines) + "\n")

# Consolidate and Save Master 14-Box Side-by-Side Comprehensive Benchmark CSV (All 7 Models)
def format_14_boxes_csv(results_dict, save_path=None):
    """
    Formats the benchmark results into 14 clearly defined, side-by-side evaluation boxes:
    - 7 models x 2 boxes each = 14 boxes total
    - Left Box: 5-Fold OOF Validation (N=49)
    - Right Box: Holdout Test 5-Fold Ensemble (N=9)
    """
    oof_metric_names = [
        "Total", "Pos", "Prev", "TP", "FP", "TN", "FN",
        "ROC_AUC", "PR_AUC", "Accuracy", "Balanced_Acc",
        "Sensitivity", "Specificity", "Precision", "NPV",
        "F1", "F2", "MCC", "Brier", "LogLoss", "Opt_Thresh", "Calib_F1"
    ]
    test_metric_names = [
        "Total", "Pos", "Prev", "TP", "FP", "TN", "FN",
        "ROC_AUC", "PR_AUC", "Accuracy", "Balanced_Acc",
        "Sensitivity", "Specificity", "Precision", "NPV",
        "F1", "F2", "MCC", "Brier", "LogLoss", "Frozen_Thresh", "Frozen_Opt_F1"
    ]
    oof_raw_cols = [
        "OOF_Total", "OOF_Pos", "OOF_Prev", "OOF_TP", "OOF_FP", "OOF_TN", "OOF_FN",
        "OOF_ROC_AUC", "OOF_PR_AUC", "OOF_Accuracy", "OOF_Balanced_Acc",
        "OOF_Sensitivity", "OOF_Specificity", "OOF_Precision", "OOF_NPV",
        "OOF_F1", "OOF_F2", "OOF_MCC", "OOF_Brier", "OOF_LogLoss", "OOF_Opt_Threshold", "OOF_Calib_F1"
    ]
    test_raw_cols = [
        "Test_Total", "Test_Pos", "Test_Prev", "Test_TP", "Test_FP", "Test_TN", "Test_FN",
        "Test_ROC_AUC", "Test_PR_AUC", "Test_Accuracy", "Test_Balanced_Acc",
        "Test_Sensitivity", "Test_Specificity", "Test_Precision", "Test_NPV",
        "Test_F1", "Test_F2", "Test_MCC", "Test_Brier", "Test_LogLoss", "OOF_Opt_Threshold", "Test_Frozen_Opt_F1"
    ]

    all_model_dfs = {}
    for m_key, res in results_dict.items():
        all_model_dfs[res["disp_name"]] = build_side_by_side_table(
            res["disp_name"], res["oof_targets"], res["oof_preds"], res["test_targets"], res["test_preds"]
        )

    csv_lines = [
        "# ====================================================================================================================================================================================================================",
        "# EXECUTIVE BENCHMARK LEADERBOARD: 7 VISION BACKBONES (SORTED BY 5-FOLD OOF MACRO ROC-AUC)",
        "# ====================================================================================================================================================================================================================",
        "Rank,Model,OOF_Macro_AUC,OOF_PR_AUC,OOF_F1_0.50,OOF_Calib_F1,Test_Macro_AUC,Test_PR_AUC,Test_F1_0.50,Test_Frozen_Opt_F1"
    ]

    leaderboard = []
    for m_name, m_df in all_model_dfs.items():
        macro_r = m_df[m_df["Pathology"] == "OVERALL_MACRO"].iloc[0]
        leaderboard.append({
            "Model": m_name,
            "OOF_Macro_AUC": macro_r["OOF_ROC_AUC"],
            "OOF_PR_AUC": macro_r["OOF_PR_AUC"],
            "OOF_F1": macro_r["OOF_F1"],
            "OOF_Calib_F1": macro_r["OOF_Calib_F1"],
            "Test_Macro_AUC": macro_r["Test_ROC_AUC"],
            "Test_PR_AUC": macro_r["Test_PR_AUC"],
            "Test_F1": macro_r["Test_F1"],
            "Test_Frozen_Opt_F1": macro_r["Test_Frozen_Opt_F1"]
        })
    df_lead = pd.DataFrame(leaderboard).sort_values(by="OOF_Macro_AUC", ascending=False).reset_index(drop=True)
    for rank, r in df_lead.iterrows():
        csv_lines.append(f"{rank+1},{r['Model']},{r['OOF_Macro_AUC']:.4f},{r['OOF_PR_AUC']:.4f},{r['OOF_F1']:.4f},{r['OOF_Calib_F1']:.4f},{r['Test_Macro_AUC']:.4f},{r['Test_PR_AUC']:.4f},{r['Test_F1']:.4f},{r['Test_Frozen_Opt_F1']:.4f}")

    csv_lines.extend(["", ""])

    box_counter = 1
    for m_idx, (m_name, m_df) in enumerate(all_model_dfs.items()):
        box_oof_num = box_counter
        box_test_num = box_counter + 1
        box_counter += 2

        csv_lines.append("# ====================================================================================================================================================================================================================")
        csv_lines.append(f"# MODEL [{m_idx+1}/{len(all_model_dfs)}]: {m_name.upper()}  -->  BOX {box_oof_num}: 5-FOLD OOF VALIDATION (N=49)  ||  BOX {box_test_num}: HOLDOUT TEST ENSEMBLE (N=9)")
        csv_lines.append("# ====================================================================================================================================================================================================================")

        oof_super = f"[--- BOX {box_oof_num}: {m_name} (5-FOLD OOF VALIDATION | N=49) ---]"
        test_super = f"[--- BOX {box_test_num}: {m_name} (HOLDOUT TEST 5-FOLD ENSEMBLE | N=9) ---]"
        super_row = [oof_super] + [""] * 22 + ["|", test_super] + [""] * 22
        csv_lines.append(",".join(super_row))

        col_row = ["Pathology"] + oof_metric_names + ["|", "Pathology"] + test_metric_names
        csv_lines.append(",".join(col_row))

        for _, r in m_df.iterrows():
            p = r["Pathology"]
            oof_vals = [f"{r[c]}" for c in oof_raw_cols]
            test_vals = [f"{r[c]}" for c in test_raw_cols]
            csv_lines.append(f"{p}," + ",".join(oof_vals) + f",|,{p}," + ",".join(test_vals))

        csv_lines.extend(["", ""])

    formatted_csv_str = "\n".join(csv_lines) + "\n"
    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(formatted_csv_str)
    return formatted_csv_str

master_csv_path = OUT_DIR / "7bench_comprehensive_side_by_side.csv"
master_csv_content = format_14_boxes_csv(all_model_results, save_path=master_csv_path)

print("\n" + "="*95)
print(f"MASTER 14-BOX BENCHMARK CSV SAVED TO: {master_csv_path}")
print("="*95)
print(master_csv_content)
print("--- END MASTER 14-BOX CSV ---\n")

print("Multi-Backbone Benchmark Suite Completed Successfully!")
