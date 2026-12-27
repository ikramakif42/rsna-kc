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
# # RSNA Knee Challenge: Data Inspection & Visual Error Diagnostics
#
# **Two Core Deliverables in One Notebook:**
# 1. **Data Preparation for Inspection (`inputdata/` folder):**
#    - Prepares **2 Gold Labeled Volumes** and **2 Unlabeled Volumes** from the training set.
#    - Saves all raw `.dcm` DICOM slices.
#    - Saves the exact **converted 2.5D Alt-AIP image** right before training.
#    - Saves channel decompositions (AIP Red, MIP Green, MinIP Blue) and pre-training PyTorch tensor representations.
# 2. **Visual Error Inspection Dashboard (`error_analysis/` folder):**
#    - Categorizes model predictions into **True Positives (TP)**, **False Positives (FP)**, **False Negatives (FN)**, and **True Negatives (TN)** for each of the 12 disease classes and each of the 3 anatomical views (Sagittal, Coronal, Axial).
#    - Generates static 2x2 quadrant comparison PNGs.
#    - Generates a standalone interactive HTML dashboard (`error_inspection_dashboard.html`) with embedded visual projections, probability predictions, and clinical error analysis.

# %%
import os
import gc
import json
import shutil
import base64
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

try:
    import cv2
except ImportError:
    cv2 = None

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import pydicom

try:
    import pylibjpeg  # noqa: F401
except ImportError:
    pylibjpeg = None

# Set reproducible seeds
torch.manual_seed(42)
np.random.seed(42)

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

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTPUT_BASE = pathlib.Path("/kaggle/working" if IS_KAGGLE else ".")

INPUTDATA_DIR = OUTPUT_BASE / "inputdata"
ERROR_DIR = OUTPUT_BASE / "error_analysis"

INPUTDATA_DIR.mkdir(parents=True, exist_ok=True)
ERROR_DIR.mkdir(parents=True, exist_ok=True)
(ERROR_DIR / "confusion_grids").mkdir(parents=True, exist_ok=True)

TARGET_COLS = [
    'ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus',
    'Medial OA', 'Lateral OA', 'PF OA', 'Effusion',
    'Synovitis', "Baker's", 'Contusion', 'Fracture'
]
NUM_CLASSES = len(TARGET_COLS)
PLANES = ["Sagittal", "Coronal", "Axial"]
IMG_SIZE = 224

print(f"Root Data Directory:  {ROOT_DIR}")
print(f"Train Series Dir:     {TRAIN_SERIES_DIR}")
print(f"Inputdata Output Dir: {INPUTDATA_DIR}")
print(f"Error Analysis Dir:   {ERROR_DIR}")

# %% [markdown]
# ## 2. Architecture & Checkpoint Loader (EfficientNet-B0 + ECA-Net)

# %%
class EfficientChannelAttention(nn.Module):
    def __init__(self, channels=1280, gamma=2, b=1):
        super().__init__()
        t = int(abs((np.log2(channels) / gamma) + (b / gamma)))
        k_size = t if t % 2 == 1 else t + 1
        k_size = max(3, k_size)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


class TriPlaneStudentModel(nn.Module):
    def __init__(self, num_classes=12, dropout_rate=0.40):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.features = base.features
        in_features = base.classifier[1].in_features  # 1280
        self.attn = EfficientChannelAttention(channels=in_features)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features * 2, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.attn(x)
        gap = torch.mean(x, dim=(2, 3))
        gmp = torch.amax(x, dim=(2, 3))
        fused = torch.cat([gap, gmp], dim=1)
        return self.head(fused)


def find_weights(plane):
    """Searches for weights across known directories."""
    filenames = [f"student_gen2_{plane.lower()}.pth", f"student_{plane.lower()}.pth"]
    search_dirs = [
        pathlib.Path("/kaggle/input/rsna-knee-student-weights"),
        pathlib.Path("/kaggle/input/rsna-student-weights"),
        pathlib.Path("./tests/teacher-student/weights"),
        pathlib.Path("./tests/teacher-student/checkpoints"),
        pathlib.Path("./tests/teacher-gen-2/checkpoints"),
        pathlib.Path("/kaggle/working/student_weights"),
        pathlib.Path("/kaggle/working/student_gen2_weights"),
        pathlib.Path(".")
    ]
    for fn in filenames:
        for s_dir in search_dirs:
            if s_dir.exists():
                direct = s_dir / fn
                if direct.exists():
                    return direct
                matches = list(s_dir.rglob(fn))
                if matches:
                    return matches[0]
    return None

# %% [markdown]
# ## 3. DICOM Processing & 2.5D Radiomic Projection

# %%
def resolve_series_path(base_dir, study_uid, series_uid):
    nested = base_dir / str(study_uid) / str(series_uid)
    if nested.exists():
        return nested
    flat = base_dir / str(series_uid)
    if flat.exists():
        return flat
    return None


def load_series_volume(series_path):
    if series_path is None or not series_path.exists():
        return None, []
    dcm_files = sorted(series_path.glob("*.dcm"))
    if not dcm_files:
        return None, []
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
            slices.append((pos, arr, f))
        except Exception:
            continue

    if len(slices) < 3:
        return None, []

    slices.sort(key=lambda x: x[0])
    volume = np.stack([s[1] for s in slices], axis=-1)
    valid_dcm_paths = [s[2] for s in slices]
    return volume, valid_dcm_paths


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

    # Safe resizing with OpenCV or PIL fallback
    if cv2 is not None:
        resized = cv2.resize(rgb_proj, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    else:
        uint8_temp = (np.clip(rgb_proj, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(uint8_temp).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        resized = np.array(pil_img, dtype=np.float32) / 255.0

    return np.clip(resized, 0.0, 1.0), avg_proj, max_proj, min_proj


def select_best_series(study_series_df, plane="Sagittal"):
    if study_series_df is None or len(study_series_df) == 0:
        return None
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
        return None

    fs_col = cols.get("fluid_sensitive") or cols.get("fat_suppression")
    fs_series = pd.DataFrame()
    if fs_col and fs_col in plane_series.columns:
        fs_series = plane_series[plane_series[fs_col] == 1]
    elif "seriesdescription" in cols and cols["seriesdescription"] in plane_series.columns:
        fs_series = plane_series[plane_series[cols["seriesdescription"]].astype(str).str.contains("FS|PDFS|T2|STIR|FAT", case=False, na=False)]

    chosen = fs_series.iloc[0] if len(fs_series) > 0 else plane_series.iloc[0]
    series_uid_col = cols.get("seriesinstanceuid", "SeriesInstanceUID")
    return str(chosen[series_uid_col])

# %% [markdown]
# ## 4. Part 1: Extract 2 Gold Volumes + 2 Unlabeled Volumes into `inputdata`
#
# Saves all DICOM files, the converted 2.5D Alt-AIP image right before training, channel breakdowns, and normalized tensor representations.

# %%
print("\n" + "="*80)
print("PART 1: EXTRACTING & SAVING 4 VOLUMES (2 GOLD + 2 UNLABELED) INTO 'inputdata'")
print("="*80)

train_df = pd.read_csv(TRAIN_CSV)
train_series_df = pd.read_csv(TRAIN_SERIES_CSV)

gold_studies = train_df.dropna(subset=TARGET_COLS).copy().reset_index(drop=True)
unlabeled_studies = train_df[train_df[TARGET_COLS[0]].isna()].copy().reset_index(drop=True)

# Select available studies
def get_available_studies(candidates_df, max_count=2):
    selected = []
    for _, row in candidates_df.iterrows():
        study_uid = str(row["StudyInstanceUID"])
        study_series = train_series_df[train_series_df["StudyInstanceUID"].astype(str) == study_uid]
        has_volume = False
        for p in PLANES:
            s_uid = select_best_series(study_series, plane=p)
            if s_uid:
                s_path = resolve_series_path(TRAIN_SERIES_DIR, study_uid, s_uid)
                if s_path and s_path.exists() and list(s_path.glob("*.dcm")):
                    has_volume = True
                    break
        if has_volume:
            selected.append(row)
            if len(selected) >= max_count:
                break
    return selected

selected_gold = get_available_studies(gold_studies, max_count=2)
selected_unlabeled = get_available_studies(unlabeled_studies, max_count=2)

print(f"Selected Gold Studies:      {[s['StudyInstanceUID'] for s in selected_gold]}")
print(f"Selected Unlabeled Studies: {[s['StudyInstanceUID'] for s in selected_unlabeled]}")

norm_transform = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
manifest = []
all_chosen = [("gold", r) for r in selected_gold] + [("unlabeled", r) for r in selected_unlabeled]

for idx, (grp_name, row) in enumerate(all_chosen, 1):
    study_uid = str(row["StudyInstanceUID"])
    study_series = train_series_df[train_series_df["StudyInstanceUID"].astype(str) == study_uid]
    
    study_folder = INPUTDATA_DIR / f"volume_{idx}_{grp_name}_{study_uid[:8]}"
    study_folder.mkdir(parents=True, exist_ok=True)

    dicom_out = study_folder / "dicom"
    converted_out = study_folder / "converted"
    breakdown_out = study_folder / "channel_breakdown"
    tensor_out = study_folder / "pre_training_tensor"

    dicom_out.mkdir(parents=True, exist_ok=True)
    converted_out.mkdir(parents=True, exist_ok=True)
    breakdown_out.mkdir(parents=True, exist_ok=True)
    tensor_out.mkdir(parents=True, exist_ok=True)

    vol_record = {
        "volume_index": idx,
        "type": grp_name,
        "study_uid": study_uid,
        "planes_processed": {}
    }

    if grp_name == "gold":
        vol_record["labels"] = {col: float(row[col]) for col in TARGET_COLS}

    for plane in PLANES:
        s_uid = select_best_series(study_series, plane=plane)
        if not s_uid:
            continue
        s_path = resolve_series_path(TRAIN_SERIES_DIR, study_uid, s_uid)
        vol, dcm_files = load_series_volume(s_path)
        if vol is None:
            continue

        # 1. Copy raw DICOM slice files
        plane_dcm_dir = dicom_out / plane.lower()
        plane_dcm_dir.mkdir(parents=True, exist_ok=True)
        for f in dcm_files:
            shutil.copy2(f, plane_dcm_dir / f.name)

        # 2. Compute 2.5D Alt-AIP image right before training
        rgb_img, aip_raw, mip_raw, minip_raw = compute_alt_aip_rgb(vol)
        rgb_uint8 = (rgb_img * 255.0).astype(np.uint8)

        # Save Alt-AIP RGB image
        rgb_save_path = converted_out / f"{plane.lower()}_alt_aip.png"
        Image.fromarray(rgb_uint8).save(rgb_save_path)

        # 3. Save individual channel breakdowns (AIP / MIP / MinIP)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(rgb_img)
        axes[0].set_title(f"Composite 2.5D ({plane})", fontsize=11, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(rgb_img[:, :, 0], cmap="gray")
        axes[1].set_title("Red: AIP (Avg Density)", fontsize=11)
        axes[1].axis("off")

        axes[2].imshow(rgb_img[:, :, 1], cmap="hot")
        axes[2].set_title("Green: MIP (Fluid/Tear Spikes)", fontsize=11)
        axes[2].axis("off")

        axes[3].imshow(rgb_img[:, :, 2], cmap="bone")
        axes[3].set_title("Blue: MinIP (Cortical Bone)", fontsize=11)
        axes[3].axis("off")

        plt.tight_layout()
        breakdown_path = breakdown_out / f"{plane.lower()}_channel_breakdown.png"
        fig.savefig(str(breakdown_path), dpi=150, bbox_inches="tight")
        plt.close(fig)

        # 4. Save normalized PyTorch tensor representation
        tensor_in = norm_transform(torch.from_numpy(rgb_img).permute(2, 0, 1).float())
        tensor_np = tensor_in.cpu().numpy()
        np.save(str(tensor_out / f"{plane.lower()}_input_tensor.npy"), tensor_np)

        vol_record["planes_processed"][plane] = {
            "series_uid": s_uid,
            "slices_count": len(dcm_files),
            "alt_aip_path": str(rgb_save_path.relative_to(OUTPUT_BASE)),
            "tensor_shape": list(tensor_np.shape)
        }

    manifest.append(vol_record)

manifest_path = INPUTDATA_DIR / "manifest.json"
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print(f"\n[Success] Part 1 Complete! 4 volumes saved in: {INPUTDATA_DIR.resolve()}")
print(f"Manifest written to: {manifest_path.resolve()}")

# %% [markdown]
# ## 5. Part 2: Visual Error Diagnostics (TP, TN, FP, FN for Each View & Class)

# %%
print("\n" + "="*80)
print("PART 2: COMPUTING TP, TN, FP, FN DIAGNOSTICS & BUILDING ERROR INSPECTION DASHBOARD")
print("="*80)

# Load trained student models
models_dict = {}
for plane in PLANES:
    w_path = find_weights(plane)
    m = TriPlaneStudentModel(num_classes=NUM_CLASSES).to(DEVICE)
    if w_path and w_path.exists():
        print(f"Loading {plane.upper()} weights from: {w_path}")
        sd = torch.load(str(w_path), map_location=DEVICE, weights_only=True)
        m.load_state_dict(sd)
    else:
        print(f"[Notice] Weights for {plane} not found on disk; initializing base model.")
    m.eval()
    models_dict[plane] = m

eval_records = []
print("\nEvaluating Gold Studies across all 3 Planes...")

for _, row in tqdm(gold_studies.iterrows(), total=len(gold_studies), desc="Evaluating Gold Studies"):
    study_uid = str(row["StudyInstanceUID"])
    study_series = train_series_df[train_series_df["StudyInstanceUID"].astype(str) == study_uid]

    rec = {
        "StudyInstanceUID": study_uid,
        "labels": {c: float(row[c]) for c in TARGET_COLS},
        "plane_predictions": {},
        "plane_images_b64": {}
    }

    all_planes_present = True
    plane_preds_list = []

    for plane in PLANES:
        s_uid = select_best_series(study_series, plane=plane)
        if not s_uid:
            all_planes_present = False
            break
        s_path = resolve_series_path(TRAIN_SERIES_DIR, study_uid, s_uid)
        vol, _ = load_series_volume(s_path)
        if vol is None:
            all_planes_present = False
            break

        rgb_img, _, _, _ = compute_alt_aip_rgb(vol)
        t_img = norm_transform(torch.from_numpy(rgb_img).permute(2, 0, 1).float()).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            prob = torch.sigmoid(models_dict[plane](t_img)).cpu().numpy()[0]

        rec["plane_predictions"][plane] = {c: float(prob[i]) for i, c in enumerate(TARGET_COLS)}
        plane_preds_list.append(prob)

        # Base64 encode for embedding into self-contained HTML dashboard
        rgb_uint8 = (rgb_img * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(rgb_uint8)
        from io import BytesIO
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        rec["plane_images_b64"][plane] = base64.b64encode(buf.getvalue()).decode('utf-8')

    if all_planes_present and len(plane_preds_list) == 3:
        avg_prob = np.mean(plane_preds_list, axis=0)
        rec["consensus_predictions"] = {c: float(avg_prob[i]) for i, c in enumerate(TARGET_COLS)}
        eval_records.append(rec)

print(f"\nSuccessfully evaluated {len(eval_records)} full gold studies.")

# Categorize into TP, TN, FP, FN for each class and view
TAU = 0.50
error_categorization = {}

for c_idx, col_name in enumerate(TARGET_COLS):
    error_categorization[col_name] = {}
    for plane in PLANES + ["Consensus"]:
        error_categorization[col_name][plane] = {
            "TP": [],
            "FP": [],
            "FN": [],
            "TN": []
        }

for rec in eval_records:
    labels = rec["labels"]
    for c_idx, col_name in enumerate(TARGET_COLS):
        y_true = labels[col_name]

        # Check each plane and consensus
        for plane in PLANES:
            y_pred = rec["plane_predictions"][plane][col_name]
            is_pred_pos = (y_pred >= TAU)

            if y_true == 1.0 and is_pred_pos:
                cat = "TP"
            elif y_true == 0.0 and is_pred_pos:
                cat = "FP"
            elif y_true == 1.0 and not is_pred_pos:
                cat = "FN"
            else:
                cat = "TN"

            error_categorization[col_name][plane][cat].append({
                "study_uid": rec["StudyInstanceUID"],
                "y_true": y_true,
                "y_pred": y_pred,
                "b64_img": rec["plane_images_b64"].get(plane, "")
            })

        # Consensus
        y_pred_cons = rec["consensus_predictions"][col_name]
        is_pred_pos = (y_pred_cons >= TAU)
        if y_true == 1.0 and is_pred_pos:
            cat_c = "TP"
        elif y_true == 0.0 and is_pred_pos:
            cat_c = "FP"
        elif y_true == 1.0 and not is_pred_pos:
            cat_c = "FN"
        else:
            cat_c = "TN"

        error_categorization[col_name]["Consensus"][cat_c].append({
            "study_uid": rec["StudyInstanceUID"],
            "y_true": y_true,
            "y_pred": y_pred_cons,
            "b64_img": rec["plane_images_b64"].get("Sagittal", "")
        })

# Sort each category:
# TP: Highest prob first (prototype successes)
# FP: Highest prob first (most severe hallucinations)
# FN: Lowest prob first (most severe misses)
# TN: Lowest prob first (cleanest normal joints)
for c in TARGET_COLS:
    for p in PLANES + ["Consensus"]:
        error_categorization[c][p]["TP"].sort(key=lambda x: x["y_pred"], reverse=True)
        error_categorization[c][p]["FP"].sort(key=lambda x: x["y_pred"], reverse=True)
        error_categorization[c][p]["FN"].sort(key=lambda x: x["y_pred"], reverse=False)
        error_categorization[c][p]["TN"].sort(key=lambda x: x["y_pred"], reverse=False)

# %% [markdown]
# ## 6. Generate Static 2x2 Confusion Grids for Diagnostic Highlights

# %%
print("\nGenerating static confusion grid images (TP / FP / FN / TN)...")
for c_name in ["ACL", "Medial Meniscus", "Lateral OA", "Effusion"]:
    for plane in ["Sagittal", "Coronal"]:
        cats = error_categorization[c_name][plane]
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        fig.suptitle(f"Error Diagnostic Grid: {c_name} ({plane} View)", fontsize=14, fontweight="bold", y=0.98)

        quadrants = [
            ("True Positive (TP)\n[Correct Detection]", cats["TP"], axes[0, 0], "green"),
            ("False Positive (FP)\n[Model Hallucination / Overcall]", cats["FP"], axes[0, 1], "red"),
            ("False Negative (FN)\n[Critical Miss / Undercall]", cats["FN"], axes[1, 0], "darkorange"),
            ("True Negative (TN)\n[Correct Normal Joint]", cats["TN"], axes[1, 1], "blue")
        ]

        for title, items, ax, color in quadrants:
            if items:
                top_case = items[0]
                img_data = base64.b64decode(top_case["b64_img"])
                from io import BytesIO
                pil_arr = Image.open(BytesIO(img_data))
                ax.imshow(pil_arr)
                ax.set_title(f"{title}\nPred: {top_case['y_pred']:.3f} | Truth: {int(top_case['y_true'])}", color=color, fontweight="bold", fontsize=10)
            else:
                ax.text(0.5, 0.5, "No Cases in Set", ha="center", va="center", fontsize=12, color="gray")
            ax.axis("off")

        plt.tight_layout()
        grid_file = ERROR_DIR / "confusion_grids" / f"{c_name.replace(' ', '_')}_{plane.lower()}_confusion_grid.png"
        fig.savefig(str(grid_file), dpi=150, bbox_inches="tight")
        plt.close(fig)

print(f"Confusion grids saved to: {ERROR_DIR / 'confusion_grids'}")

# %% [markdown]
# ## 7. Build Interactive Standalone HTML Error Visualizer

# %%
print("\nBuilding Interactive HTML Error Inspection Dashboard...")

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RSNA Knee Error Inspection Dashboard (TP / TN / FP / FN)</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    margin: 0;
    padding: 24px;
    background-color: #0f172a;
    color: #e2e8f0;
  }}
  h1 {{ margin-top: 0; font-size: 26px; color: #38bdf8; }}
  .subtitle {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    background: #1e293b;
    padding: 16px 20px;
    border-radius: 12px;
    margin-bottom: 24px;
    border: 1px solid #334155;
  }}
  .control-group {{ display: flex; flex-direction: column; gap: 6px; }}
  label {{ font-size: 12px; font-weight: 600; text-transform: uppercase; color: #94a3b8; }}
  select {{
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid #475569;
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 14px;
    outline: none;
    cursor: pointer;
  }}
  .quadrant-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 20px;
  }}
  .quadrant-card {{
    background: #1e293b;
    border-radius: 12px;
    padding: 18px;
    border: 1px solid #334155;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
  }}
  .card-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #334155;
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}
  .badge {{
    padding: 4px 10px;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 700;
  }}
  .badge-tp {{ background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid #22c55e; }}
  .badge-fp {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }}
  .badge-fn {{ background: rgba(249, 115, 22, 0.2); color: #fb923c; border: 1px solid #f97316; }}
  .badge-tn {{ background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid #3b82f6; }}
  .card-body {{ display: flex; gap: 16px; align-items: center; }}
  .img-container img {{
    width: 190px;
    height: 190px;
    object-fit: cover;
    border-radius: 8px;
    border: 1px solid #475569;
    background: #000;
  }}
  .details {{ font-size: 13px; line-height: 1.6; color: #cbd5e1; }}
  .metric-val {{ font-weight: 700; color: #fff; }}
  .explanation {{
    font-size: 11px;
    color: #94a3b8;
    background: #0f172a;
    padding: 8px 12px;
    border-radius: 6px;
    margin-top: 8px;
    border-left: 3px solid #38bdf8;
  }}
</style>
</head>
<body>

<h1>RSNA Knee Challenge: Visual Error Inspection Dashboard</h1>
<div class="subtitle">Interactive error analysis for inspecting True Positives, False Positives, False Negatives, and True Negatives across all 12 classes and 3 anatomical views.</div>

<div class="controls">
  <div class="control-group">
    <label for="classSelect">Pathology Class</label>
    <select id="classSelect" onchange="renderQuadrant()">
      {"".join([f'<option value="{c}">{c}</option>' for c in TARGET_COLS])}
    </select>
  </div>

  <div class="control-group">
    <label for="planeSelect">Anatomical View</label>
    <select id="planeSelect" onchange="renderQuadrant()">
      <option value="Sagittal">Sagittal View</option>
      <option value="Coronal">Coronal View</option>
      <option value="Axial">Axial View</option>
      <option value="Consensus">Tri-Plane Consensus</option>
    </select>
  </div>
</div>

<div class="quadrant-grid" id="quadrantContainer"></div>

<script>
const data = {json.dumps(error_categorization)};

function renderQuadrant() {{
  const c = document.getElementById("classSelect").value;
  const p = document.getElementById("planeSelect").value;
  const cats = data[c][p];

  const configs = [
    {{ key: "TP", title: "True Positive (TP)", desc: "Correct Disease Detection", badge: "badge-tp", exp: "Model correctly identified pathology. High MIP fluid/tear contrast aligns with radiologist consensus." }},
    {{ key: "FP", title: "False Positive (FP)", desc: "Model Hallucination / Overcall", badge: "badge-fp", exp: "Model predicted disease but patient is healthy. Often caused by joint effusion edema or slice volume averaging mimicking a tear." }},
    {{ key: "FN", title: "False Negative (FN)", desc: "Critical Diagnostic Miss", badge: "badge-fn", exp: "Model missed confirmed pathology. Often subtle micro-tears with low fluid contrast or tears located in non-dominant plane." }},
    {{ key: "TN", title: "True Negative (TN)", desc: "Correct Normal Joint", badge: "badge-tn", exp: "Model correctly predicted absence of pathology. Normal continuous ligament fibers and smooth cortical bone." }}
  ];

  let html = "";
  configs.forEach(cfg => {{
    const items = cats[cfg.key];
    if (items && items.length > 0) {{
      const item = items[0];
      html += `
        <div class="quadrant-card">
          <div class="card-header">
            <div>
              <strong style="font-size: 15px;">${{cfg.title}}</strong>
              <div style="font-size: 11px; color: #94a3b8;">${{cfg.desc}}</div>
            </div>
            <span class="badge ${{cfg.badge}}">${{cfg.key}}</span>
          </div>
          <div class="card-body">
            <div class="img-container">
              <img src="data:image/jpeg;base64,${{item.b64_img}}" alt="Alt-AIP Projection">
            </div>
            <div class="details">
              <div>Study UID: <span class="metric-val" style="font-family: monospace;">${{item.study_uid.substring(0, 16)}}...</span></div>
              <div>Ground Truth ($y$): <span class="metric-val">${{item.y_true}}</span></div>
              <div>Predicted Prob ($\\hat{{p}}$): <span class="metric-val">${{item.y_pred.toFixed(4)}}</span></div>
              <div>Total Cases in Category: <span class="metric-val">${{items.length}}</span></div>
              <div class="explanation">${{cfg.exp}}</div>
            </div>
          </div>
        </div>
      `;
    }} else {{
      html += `
        <div class="quadrant-card">
          <div class="card-header">
            <strong>${{cfg.title}}</strong>
            <span class="badge ${{cfg.badge}}">${{cfg.key}}</span>
          </div>
          <div style="padding: 40px; text-align: center; color: #64748b;">No cases found for ${{c}} in ${{p}} view.</div>
        </div>
      `;
    }}
  }});

  document.getElementById("quadrantContainer").innerHTML = html;
}}

window.onload = renderQuadrant;
</script>

</body>
</html>
"""

dash_path = ERROR_DIR / "error_inspection_dashboard.html"
with open(dash_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"\n[Success] Part 2 Complete!")
print(f"Interactive Dashboard written to: {dash_path.resolve()}")
print("\n" + "="*80)
print("ALL TASKS COMPLETED SUCCESSFULLY!")
print(f"1. Raw & Processed Volumes: {INPUTDATA_DIR.resolve()}")
print(f"2. Visual Error Dashboard:  {dash_path.resolve()}")
print("="*80)
