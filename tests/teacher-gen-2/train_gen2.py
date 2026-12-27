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
# # RSNA Knee Challenge: Generation-2 Iterative Self-Training (Lever 3)
#
# **Model Strategy: Full-Fit Generation-2 Noisy Student (EfficientNet-B0 + ECA-Net) with Sub-25 Promoted Teacher on 100% of Training Data (4,407 Studies)**
#
# ### Executive Architecture & Workflow:
# 1. **Gen-2 Teacher Acquisition:** The Sub-25 Student model suite (`student_sagittal.pth`, `student_coronal.pth`, `student_axial.pth`), which achieved **0.683 Public LB** (+0.015 over Gen-1 Teacher), is promoted to become the **Generation-2 Teacher**.
# 2. **Refined Gen-2 Pseudo-Labeling:** The Gen-2 Teacher re-evaluates all 4,349 unlabeled MRI volumes across all 3 planes with multi-scale test-time augmentation ($1.03\times$ crop). Consensus soft probabilities $\tilde{y}_{j,c} \in [0.0, 1.0]$ are computed with cross-view variance uncertainty weights $w_{j,c} = \exp(-\sigma^2_{j,c} / 0.04)$, drastically reducing pseudo-label noise.
# 3. **Full-Fit Gen-2 Student Optimization:** 100% of all 4,407 studies are utilized (58 gold human-labeled with $\lambda_{\text{gold}} = 1.0$ + 4,349 Gen-2 pseudo-labeled with confidence weights $w_{j,c}$, zero out-of-fold holdout).
# 4. **Noisy Student Regularization:** Stronger affine perturbations (rotation $\pm 12^\circ$, translation $\pm 6\%$, scaling $0.92\text{–}1.08\times$), CutMix ($p=0.30$), Dropout ($p=0.45$), locked BatchNorm statistics in `eval()` mode.
# 5. **Export Artifacts:** Exports `student_gen2_sagittal.pth`, `student_gen2_coronal.pth`, and `student_gen2_axial.pth` (~21 MB each) for instant offline competition inference.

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

# Output directory for exported Gen-2 student weights
IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
CHECKPOINT_DIR = pathlib.Path("/kaggle/working/student_gen2_weights" if IS_KAGGLE else "./tests/teacher-gen-2/checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Root Data Directory:     {ROOT_DIR}")
print(f"Train Series Dir:        {TRAIN_SERIES_DIR}")
print(f"Gen-2 Weights Export Dir:{CHECKPOINT_DIR}")

# Competition classes and planes
TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]
NUM_CLASSES = len(TARGET_COLS)
PLANES = ["Sagittal", "Coronal", "Axial"]
IMG_SIZE = 224

# Training hyperparameters
STUDENT_GEN2_EPOCHS = 12
BATCH_SIZE = 16
LR_BACKBONE = 1e-5
LR_HEAD = 5e-4
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.45
CUTMIX_PROB = 0.30

# %% [markdown]
# ## 2. EfficientNet-B0 + ECA-Net Architecture

# %%
# -------------------------------------------------------------------------
# Efficient Channel Attention (ECA-Net, Wang et al., CVPR 2020)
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
# Unified Tri-Plane Attention Model (EfficientNet-B0 + ECA-Net)
# -------------------------------------------------------------------------
class TriPlaneModel(nn.Module):
    def __init__(self, num_classes=12, dropout_rate=DROPOUT_RATE, init_weights_path=None, **kwargs):
        super().__init__()
        # Instantiate skeleton model completely offline (ZERO internet calls)
        base = models.efficientnet_b0(weights=None)


        # Freeze stages 0-7, unfreeze terminal stage 8
        for p in base.parameters():
            p.requires_grad = False
        for p in base.features[8].parameters():
            p.requires_grad = True

        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280
        self.attn = EfficientChannelAttention(channels=in_features)

        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features * 2, num_classes)   # GAP + GMP = 2560 -> 12 classes
        )

        # Load weights completely offline if provided (from sub25 student or cache)
        if init_weights_path is not None and pathlib.Path(init_weights_path).exists():
            try:
                state_dict = torch.load(str(init_weights_path), map_location="cpu", weights_only=True)
                self.load_state_dict(state_dict, strict=False)
                print(f"[Success] Initialized model from Gen-1 weights: {init_weights_path}")
            except Exception as e:
                print(f"[Notice] Could not load init weights ({e}), using base initialization.")


    def forward(self, x):
        x = self.features(x)
        x = self.attn(x)
        gap = torch.mean(x, dim=(2, 3))
        gmp = torch.amax(x, dim=(2, 3))
        fused = torch.cat([gap, gmp], dim=1)
        return self.head(fused)

    def train(self, mode=True):
        super().train(mode)
        # Lock BatchNorm running statistics to prevent distribution shift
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
# ## 3. Load Generation-1 Student Weights as Generation-2 Teacher
#
# Promotes the Sub-25 student models (`student_sagittal.pth`, `student_coronal.pth`, `student_axial.pth`) to serve as the Gen-2 Teacher ensemble.

# %%
def find_gen1_weights(plane):
    """Searches for Sub-25 student weights across standard dataset mount paths."""
    filename = f"student_{plane.lower()}.pth"
    search_dirs = [
        pathlib.Path("/kaggle/input/rsna-knee-student-weights"),
        pathlib.Path("/kaggle/input/rsna-student-weights"),
        pathlib.Path("/kaggle/input/rsna-knee-student-gen1-weights"),
        pathlib.Path("/kaggle/working/student_weights"),
        pathlib.Path("./tests/teacher-student/checkpoints"),
        pathlib.Path("./checkpoints"),
        pathlib.Path("/kaggle/input"),
        pathlib.Path(".")
    ]
    for s_dir in search_dirs:
        if s_dir.exists():
            direct = s_dir / filename
            if direct.exists():
                return direct
            matches = list(s_dir.rglob(filename))
            if matches:
                return matches[0]
    return None

gen2_teachers = {}
print("Loading Sub-25 Student Weights into Generation-2 Teacher Ensemble...")
for plane in PLANES:
    w_path = find_gen1_weights(plane)
    teacher = TriPlaneModel(num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE, pretrained=False).to(DEVICE)
    if w_path is not None:
        print(f" [Success] Found Gen-1 Student weights for {plane.upper()} at: {w_path}")
        state_dict = torch.load(str(w_path), map_location=DEVICE, weights_only=True)
        teacher.load_state_dict(state_dict)
    else:
        print(f" [Warning] Could not find Sub-25 weights for {plane.upper()}! Initializing base model.")
    teacher.eval()
    gen2_teachers[plane] = teacher

print("Generation-2 Teacher Ensemble Ready for High-Fidelity Pseudo-Labeling!")

# %% [markdown]
# ## 4. Robust 2.5D Alternative Multi-Projection (Avg / Max / Min)

# %%
def resolve_series_path(base_dir, study_uid, series_uid):
    """Resolves series directory for nested or flat dataset structures."""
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
    Computes Alternative 2.5D Radiomic Projection:
    - Red Channel:   Average Intensity Projection (AIP) -> Baseline tissue density
    - Green Channel: Maximum Intensity Projection (MIP) -> Fluid, edema, joint effusion
    - Blue Channel:  Minimum Intensity Projection (MinIP) -> Cortical bone, meniscal fibers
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
    """Selects the best series for an anatomical plane, prioritizing fluid-sensitive acquisitions."""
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
    series_uid_col = cols.get("seriesinstanceuid", "SeriesInstanceUID")
    return str(chosen[series_uid_col]), True

# %% [markdown]
# ## 5. Phase 1: Generation-2 Re-Distillation on 4,349 Unlabeled Studies
#
# Generates continuous soft labels using the Sub-25 student models across all 3 planes and safe TTA ($1.03\times$ zoom).
# Variance across views/scales produces uncertainty weights $w_{j,c} = \exp(-\sigma^2 / 0.04)$.

# %%
train_df = pd.read_csv(TRAIN_CSV)
train_series_df = pd.read_csv(TRAIN_SERIES_CSV)

gold_df = train_df.dropna(subset=TARGET_COLS).copy().reset_index(drop=True)
unlabeled_df = train_df[train_df[TARGET_COLS[0]].isna()].copy().reset_index(drop=True)

print(f"\nTotal Studies in train.csv:   {len(train_df)}")
print(f"Ground-Truth Gold Studies:   {len(gold_df)} (100% used)")
print(f"In-Domain Unlabeled Studies: {len(unlabeled_df)} (100% used)")

CACHE_PATH = CHECKPOINT_DIR / "gen2_combined_pool.pt"
ALT_CACHE = pathlib.Path("/kaggle/working/gen2_combined_pool.pt")
PARTIAL_CACHE = pathlib.Path("/kaggle/working/gen2_partial_cache.pt")

combined_pool = None
for c_path in [CACHE_PATH, ALT_CACHE, PARTIAL_CACHE]:
    if c_path.exists():
        try:
            print(f"\n[Instant Resume] Found cached combined pool at {c_path}!")
            combined_pool = torch.load(str(c_path), weights_only=False)
            break
        except Exception:
            pass

if combined_pool is None:
    # Pre-index train_series_df by StudyInstanceUID for O(1) instantaneous lookup (Massive speedup!)
    series_by_study = {str(uid): df_group for uid, df_group in train_series_df.groupby("StudyInstanceUID")}

    # 1. Pre-extract Gold Studies
    gold_samples = []
    for _, row in tqdm(gold_df.iterrows(), total=len(gold_df), desc="Extracting Gold 2.5D Projections"):
        study_uid = str(row["StudyInstanceUID"])
        study_series = series_by_study.get(study_uid, pd.DataFrame())

        sample_dict = {
            "StudyInstanceUID": study_uid,
            "labels": row[TARGET_COLS].values.astype(np.float32),
            "is_gold": True,
            "weight": np.ones(NUM_CLASSES, dtype=np.float32)
        }

        all_planes = True
        for plane in PLANES:
            series_uid, _ = select_best_series(study_series, plane=plane)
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

    # 2. Extract & Pseudo-Label Unlabeled Studies with Gen-2 Teachers
    norm_fn = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    unlabeled_samples = []

    print("\n" + "="*80)
    print("EXECUTING GENERATION-2 HIGH-FIDELITY PSEUDO-LABELING ON 4,349 UNLABELED STUDIES")
    print("="*80)

    for u_idx, (_, row) in enumerate(tqdm(unlabeled_df.iterrows(), total=len(unlabeled_df), desc="Gen-2 Multi-View Distillation"), 1):
        study_uid = str(row["StudyInstanceUID"])
        study_series = series_by_study.get(study_uid, pd.DataFrame())

        sample_dict = {
            "StudyInstanceUID": study_uid,
            "is_gold": False
        }

        all_planes = True
        multi_view_preds = []

        for plane in PLANES:
            series_uid, _ = select_best_series(study_series, plane=plane)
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

            # Standard + Safe 1.03x TTA forward pass
            t_img = norm_fn(torch.from_numpy(rgb).permute(2, 0, 1).float()).unsqueeze(0).to(DEVICE)
            
            # Center-crop 1.03x TTA
            h_crop = int(IMG_SIZE / 1.03)
            w_crop = int(IMG_SIZE / 1.03)
            top = (IMG_SIZE - h_crop) // 2
            left = (IMG_SIZE - w_crop) // 2
            cropped = t_img[:, :, top:top+h_crop, left:left+w_crop]
            t_img_tta = F.interpolate(cropped, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)

            teacher = gen2_teachers[plane]
            with torch.no_grad():
                p_orig = torch.sigmoid(teacher(t_img)).cpu().numpy()[0]
                p_tta = torch.sigmoid(teacher(t_img_tta)).cpu().numpy()[0]

            multi_view_preds.append(p_orig)
            multi_view_preds.append(p_tta)

        if all_planes:
            all_preds = np.array(multi_view_preds)  # (6 predictions, 12 classes)
            soft_targets = np.mean(all_preds, axis=0)
            view_variance = np.var(all_preds, axis=0)

            # Confidence uncertainty weighting
            confidence_weights = np.exp(-view_variance / 0.04).clip(0.10, 1.0).astype(np.float32)

            sample_dict["labels"] = soft_targets.astype(np.float32)
            sample_dict["weight"] = confidence_weights
            unlabeled_samples.append(sample_dict)

        # Checkpoint every 500 studies to disk
        if u_idx % 500 == 0:
            try:
                torch.save(gold_samples + unlabeled_samples, str(PARTIAL_CACHE))
            except Exception:
                pass

    print(f"\nGen-2 Distillation Complete: {len(unlabeled_samples)} Unlabeled Studies Successfully Re-Pseudo-Labeled!")
    combined_pool = gold_samples + unlabeled_samples
    try:
        torch.save(combined_pool, str(CACHE_PATH))
        if IS_KAGGLE:
            torch.save(combined_pool, str(ALT_CACHE))
        print(f"[Safety] Successfully cached {len(combined_pool)} combined studies to disk: {CACHE_PATH}")
    except Exception as e:
        print(f"[Notice] Cache write skipped ({e})")


# %% [markdown]
# ## 6. Dataset Definition & Noisy Student Augmentations

# %%
def apply_cutmix(tensor_batch, targets_batch, weights_batch, prob=0.30):
    """CutMix regularization on 2.5D projection mini-batches."""
    if random.random() > prob:
        return tensor_batch, targets_batch, weights_batch

    B, C, H, W = tensor_batch.size()
    rand_idx = torch.randperm(B)

    lam = np.random.beta(1.0, 1.0)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    w = int(W * np.sqrt(1 - lam))
    h = int(H * np.sqrt(1 - lam))

    x0 = np.clip(cx - w // 2, 0, W)
    y0 = np.clip(cy - h // 2, 0, H)
    x1 = np.clip(cx + w // 2, 0, W)
    y1 = np.clip(cy + h // 2, 0, H)

    tensor_batch[:, :, y0:y1, x0:x1] = tensor_batch[rand_idx, :, y0:y1, x0:x1]
    adjusted_lam = 1.0 - ((x1 - x0) * (y1 - y0) / (W * H))

    targets_batch = adjusted_lam * targets_batch + (1.0 - adjusted_lam) * targets_batch[rand_idx]
    weights_batch = adjusted_lam * weights_batch + (1.0 - adjusted_lam) * weights_batch[rand_idx]
    return tensor_batch, targets_batch, weights_batch


class FullFitDataset(Dataset):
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
        is_gold = torch.tensor(1.0 if item.get("is_gold", False) else 0.0, dtype=torch.float32)
        return tensor_img, labels, weight, is_gold, item["StudyInstanceUID"]

# %% [markdown]
# ## 7. Phase 2: Train Generation-2 Full-Fit Student on 100% of Data (4,407 Studies)
#
# - Combined Pool: 58 Gold Studies (fixed weight=1.0) + 4,349 Gen-2 Pseudo-Labeled Studies (weighted by $w_{j,c}$).
# - Zero studies held out: 100% of human gold labels directly supervise training.
# - Architecture: EfficientNet-B0 + ECA-Net ($k=5$).
# - Noisy Student Regularization: RandAugment affine rotation ($\pm 12^\circ$), translation ($\pm 6\%$), scale ($0.92\text{–}1.08\times$), CutMix ($p=0.30$), and Dropout $0.45$.

# %%
print(f"\n{'='*80}")
print(f"TRAINING GENERATION-2 FULL-FIT STUDENT ON {len(combined_pool)} TOTAL STUDIES (75× SCALE)")
print(f"{'='*80}")



student_gen2_transforms = T.Compose([
    T.RandomAffine(degrees=12, translate=(0.06, 0.06), scale=(0.92, 1.08))
])

def soft_bce_loss(outputs, targets, weights, is_gold, epoch):
    """
    Composite Multi-Task Loss:
    - Gold Studies: Hard/Soft BCE with fixed weight = 1.0
    - Gen-2 Pseudo Studies: Soft BCE weighted by Gen-2 consistency w_j,c
    - Dynamic ramp up of distillation weight lambda(t) over first 3 epochs
    """
    probs = torch.sigmoid(outputs)
    eps = 1e-7
    probs = torch.clamp(probs, eps, 1.0 - eps)
    bce = -(targets * torch.log(probs) + (1.0 - targets) * torch.log(1.0 - probs))

    weighted_bce = bce * weights
    distill_ramp = min(1.0, float(epoch) / 3.0)

    sample_multiplier = is_gold.unsqueeze(1) * 1.0 + (1.0 - is_gold.unsqueeze(1)) * distill_ramp
    loss = (weighted_bce * sample_multiplier).mean()
    return loss

final_student_gen2_models = {}

for plane in PLANES:
    print(f"\n=======================================================")
    print(f"Training Gen-2 Student: {plane.upper()} (EfficientNet-B0 + ECA-Net)")
    print(f"=======================================================")

    plane_ds = FullFitDataset(combined_pool, plane=plane, transform=student_gen2_transforms)
    train_loader = DataLoader(plane_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    # Initialize Gen-2 Student completely offline from Gen-1 weights (ZERO INTERNET CALLS!)
    w_init = find_gen1_weights(plane)
    student_gen2 = TriPlaneModel(num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE, init_weights_path=w_init).to(DEVICE)
    if plane in gen2_teachers:
        student_gen2.load_state_dict(gen2_teachers[plane].state_dict())
        print(f" [Warm-Start] Loaded Gen-2 Teacher ({plane}) weights directly from memory!")

    optimizer = get_differential_optimizer(student_gen2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STUDENT_GEN2_EPOCHS, eta_min=1e-6)



    for epoch in range(1, STUDENT_GEN2_EPOCHS + 1):
        student_gen2.train()
        total_loss = 0.0

        for imgs, targets, weights, is_gold, _ in train_loader:
            imgs = imgs.to(DEVICE)
            targets = targets.to(DEVICE)
            weights = weights.to(DEVICE)
            is_gold = is_gold.to(DEVICE)

            # Apply CutMix on mini-batch
            imgs, targets, weights = apply_cutmix(imgs, targets, weights, prob=CUTMIX_PROB)

            optimizer.zero_grad()
            outputs = student_gen2(imgs)
            loss = soft_bce_loss(outputs, targets, weights, is_gold, epoch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_gen2.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * len(imgs)

        scheduler.step()
        epoch_loss = total_loss / len(plane_ds)
        current_lr_head = optimizer.param_groups[1]['lr']
        print(f" Plane {plane:8s} | Epoch [{epoch:2d}/{STUDENT_GEN2_EPOCHS:2d}] | Soft Loss: {epoch_loss:.4f} | Head LR: {current_lr_head:.6f}")

    final_student_gen2_models[plane] = student_gen2

    # Export Gen-2 checkpoint
    save_path = CHECKPOINT_DIR / f"student_gen2_{plane.lower()}.pth"
    torch.save(student_gen2.state_dict(), str(save_path))
    print(f" [Export] Successfully saved Gen-2 Checkpoint: {save_path} ({os.path.getsize(save_path) / 1024 / 1024:.2f} MB)")

print("\n" + "="*80)
print("GENERATION-2 FULL-FIT NOISY STUDENT TRAINING COMPLETE!")
print(f"Checkpoints saved to: {CHECKPOINT_DIR}")
print("="*80)
