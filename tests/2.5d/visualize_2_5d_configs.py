"""
visualize_2_5d_configs.py
==========================
Generates comparative 2.5D visualisations for 2 random patients:
- 2 rows (patients) x 5 columns (Raw Scan, R Channel, G Channel, B Channel, Combined RGB)
- Config 1: MRI-Physics Percentile Windows (from plan.md: Muscle, Bone, Cartilage)
- Config 2: CT Hounsfield Unit (HU) Rank to Percentile Mapping (Bone high, Soft tissue mid, Fat/Low low)

Can be executed directly on Kaggle or locally.
"""

import os
import random
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import pydicom

# Optional import for compressed DICOM formats
try:
    import pylibjpeg  # noqa: F401
except ImportError:
    pylibjpeg = None

# Auto-detect data root directory (Kaggle vs Local)
KAGGLE_PATH = pathlib.Path("/kaggle/input/competitions/rsna-knee-abnormality-detection")
LOCAL_PATH = pathlib.Path("./rsna_data")

if KAGGLE_PATH.exists():
    DATA_ROOT = KAGGLE_PATH
    OUT_DIR = pathlib.Path("/kaggle/working")
else:
    DATA_ROOT = LOCAL_PATH
    OUT_DIR = pathlib.Path("./rsna_data/summary")

OUT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_SERIES_DIR = DATA_ROOT / ("train_series" if (DATA_ROOT / "train_series").exists() else "sample_dicom/train_series")


def load_series_volume(series_dir):
    """
    Loads all DICOM slices for a series, applies slope/intercept correction,
    and sorts slices by spatial position (ImagePositionPatient[0] for sagittal).
    Returns 3D volume array of shape (H, W, D) in float32.
    """
    dcm_files = sorted(series_dir.glob("*.dcm"))
    if not dcm_files:
        raise ValueError(f"No DICOM slices found in {series_dir}")

    slices_meta = []
    for f in dcm_files:
        try:
            ds = pydicom.dcmread(str(f))
            # Determine slice spatial position (x-coord for sagittal, z-coord fallback)
            ipp = getattr(ds, "ImagePositionPatient", None)
            pos = float(ipp[0]) if ipp and len(ipp) >= 1 else float(getattr(ds, "InstanceNumber", len(slices_meta)))
            
            # Pixel array and rescale correction
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            arr = arr * slope + intercept
            
            slices_meta.append((pos, arr, ds))
        except Exception as e:
            continue

    if not slices_meta:
        raise ValueError(f"Failed to read pixel data from {series_dir}")

    # Sort slices spatially along slice axis
    slices_meta.sort(key=lambda x: x[0])
    volume = np.stack([s[1] for s in slices_meta], axis=-1)  # shape (H, W, D)
    sample_ds = slices_meta[len(slices_meta) // 2][2]
    return volume, sample_ds


def is_fluid_sensitive(ds, series_desc=""):
    """
    Infers whether the series is fluid-sensitive / fat-suppressed from DICOM tags.
    """
    desc = (str(getattr(ds, "SeriesDescription", "")) + " " + series_desc).upper()
    fluid_keywords = ["FS", "FAT", "SAT", "SPAIR", "SPIR", "STIR", "T2", "PD", "WATER", "WE"]
    return any(k in desc for k in fluid_keywords)


def compute_aip_window(volume, lo_pct, hi_pct, fg_mask=None):
    """
    Clips volume between percentile thresholds (computed on foreground voxels)
    and computes Average Intensity Projection (AIP) along the slice depth dimension.
    """
    if fg_mask is None:
        p1 = np.percentile(volume, 1)
        fg_mask = volume > p1

    fg_vals = volume[fg_mask]
    if len(fg_vals) == 0:
        fg_vals = volume

    lo, hi = np.percentile(fg_vals, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1e-5

    # Clip to window and normalize to [0, 1]
    clipped = np.clip((volume - lo) / (hi - lo), 0.0, 1.0)
    # Average across slices (AIP)
    aip = clipped.mean(axis=-1)
    return aip


def generate_config1_plan_md(volume, is_fs=True):
    """
    Config 1: MRI-Physics Percentile Windows from plan.md
    - Set A (Fluid-Sensitive / Fat-Suppressed):
        R (Muscle): p20 - p60
        G (Bone / Cortical low signal): p1 - p20
        B (Cartilage / Fluid / Edema): p55 - p85
    - Set B (Non-FS / T1w):
        R (Muscle): p25 - p55
        G (Bone): p1 - p15
        B (Cartilage): p40 - p70
    """
    p1 = np.percentile(volume, 1)
    fg_mask = volume > p1

    if is_fs:
        r_aip = compute_aip_window(volume, 20, 60, fg_mask)
        g_aip = compute_aip_window(volume, 1, 20, fg_mask)
        b_aip = compute_aip_window(volume, 55, 85, fg_mask)
    else:
        r_aip = compute_aip_window(volume, 25, 55, fg_mask)
        g_aip = compute_aip_window(volume, 1, 15, fg_mask)
        b_aip = compute_aip_window(volume, 40, 70, fg_mask)

    rgb = np.stack([r_aip, g_aip, b_aip], axis=-1)
    return r_aip, g_aip, b_aip, rgb


def generate_config2_ct_hu_mapping(volume):
    """
    Config 2: CT Hounsfield Unit (HU) Rank Mapping to Percentiles
    Direct mapping from standard CT multi-window tissue density ranking to percentiles:
    - R Channel (Bone - High Density in CT: +200 to +1000 HU) -> p70 to p99.5
    - G Channel (Muscle / Soft Tissue - Mid Density: +20 to +100 HU) -> p30 to p70
    - B Channel (Fat / Low Density: -1000 to 0 HU) -> p1 to p30
    """
    p1 = np.percentile(volume, 1)
    fg_mask = volume > p1

    r_aip = compute_aip_window(volume, 70, 99.5, fg_mask)  # Bone (High density analogue)
    g_aip = compute_aip_window(volume, 30, 70, fg_mask)    # Soft tissue / Muscle
    b_aip = compute_aip_window(volume, 1, 30, fg_mask)     # Fat / Low density

    rgb = np.stack([r_aip, g_aip, b_aip], axis=-1)
    return r_aip, g_aip, b_aip, rgb


def plot_5channel_comparison(patients_data, config_name, subtitle, out_file):
    """
    Renders a 2-row x 5-column figure:
    [Raw Scan | R Channel | G Channel | B Channel | Combined RGB]
    """
    fig, axes = plt.subplots(2, 5, figsize=(22, 9), facecolor="#121212")
    fig.suptitle(f"{config_name}\n{subtitle}", fontsize=15, color="white", fontweight="bold", y=0.98)

    col_titles = [
        "1. Raw Scan (Central 2D Slice)",
        "2. Red Channel (AIP)",
        "3. Green Channel (AIP)",
        "4. Blue Channel (AIP)",
        "5. Combined 2.5D RGB"
    ]

    for row_idx, data in enumerate(patients_data):
        study_id = data["study_id"]
        series_id = data["series_id"]
        series_desc = data["series_desc"]
        raw_slice = data["raw_slice"]
        r_ch = data["r_ch"]
        g_ch = data["g_ch"]
        b_ch = data["b_ch"]
        rgb = data["rgb"]

        # Raw scan normalization for display
        raw_disp = (raw_slice - np.percentile(raw_slice, 1)) / (np.percentile(raw_slice, 99) - np.percentile(raw_slice, 1) + 1e-5)
        raw_disp = np.clip(raw_disp, 0.0, 1.0)

        # 1. Raw
        axes[row_idx, 0].imshow(raw_disp, cmap="gray")
        axes[row_idx, 0].set_title(col_titles[0] if row_idx == 0 else "", color="white", fontsize=11, pad=8)
        axes[row_idx, 0].set_ylabel(f"Patient {row_idx+1}\n{series_desc[:25]}", color="white", fontsize=10, labelpad=10)

        # 2. R Channel (displayed in red colormap / grayscale)
        axes[row_idx, 1].imshow(r_ch, cmap="Reds_r")
        axes[row_idx, 1].set_title(col_titles[1] if row_idx == 0 else "", color="#FF6B6B", fontsize=11, pad=8)

        # 3. G Channel (displayed in green colormap / grayscale)
        axes[row_idx, 2].imshow(g_ch, cmap="Greens_r")
        axes[row_idx, 2].set_title(col_titles[2] if row_idx == 0 else "", color="#51CF66", fontsize=11, pad=8)

        # 4. B Channel (displayed in blue colormap / grayscale)
        axes[row_idx, 3].imshow(b_ch, cmap="Blues_r")
        axes[row_idx, 3].set_title(col_titles[3] if row_idx == 0 else "", color="#339AF0", fontsize=11, pad=8)

        # 5. Combined RGB
        axes[row_idx, 5-1].imshow(np.clip(rgb, 0.0, 1.0))
        axes[row_idx, 5-1].set_title(col_titles[4] if row_idx == 0 else "", color="#FFD43B", fontsize=11, pad=8)

        for c in range(5):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])
            for spine in axes[row_idx, c].spines.values():
                spine.set_color("#444444")
                spine.set_linewidth(1.2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_file, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {out_file}")


def main():
    print(f"Searching for training series in: {TRAIN_SERIES_DIR}")
    study_dirs = [d for d in TRAIN_SERIES_DIR.iterdir() if d.is_dir()]
    if len(study_dirs) < 2:
        raise ValueError(f"Need at least 2 study directories, found {len(study_dirs)}")

    # Pick 2 random patients (reproducible seed)
    random.seed(42)
    selected_studies = random.sample(study_dirs, 2)

    config1_patients = []
    config2_patients = []

    for idx, study_dir in enumerate(selected_studies):
        series_dirs = [s for s in study_dir.iterdir() if s.is_dir()]
        if not series_dirs:
            continue
        
        # Select first valid series with DICOMs (prefer sagittal if found)
        selected_series = series_dirs[0]
        volume, sample_ds = load_series_volume(selected_series)
        series_desc = str(getattr(sample_ds, "SeriesDescription", f"Series {selected_series.name[:12]}"))
        is_fs = is_fluid_sensitive(sample_ds, series_desc)

        # Central slice for raw display
        mid_slice = volume[:, :, volume.shape[-1] // 2]

        # Config 1
        r1, g1, b1, rgb1 = generate_config1_plan_md(volume, is_fs=is_fs)
        config1_patients.append({
            "study_id": study_dir.name,
            "series_id": selected_series.name,
            "series_desc": f"{series_desc} ({'FS' if is_fs else 'Non-FS'})",
            "raw_slice": mid_slice,
            "r_ch": r1,
            "g_ch": g1,
            "b_ch": b1,
            "rgb": rgb1
        })

        # Config 2
        r2, g2, b2, rgb2 = generate_config2_ct_hu_mapping(volume)
        config2_patients.append({
            "study_id": study_dir.name,
            "series_id": selected_series.name,
            "series_desc": f"{series_desc} (CT HU Analogue)",
            "raw_slice": mid_slice,
            "r_ch": r2,
            "g_ch": g2,
            "b_ch": b2,
            "rgb": rgb2
        })

    # Render Figures
    out_cfg1 = OUT_DIR / "sample_2_5d_config1_plan_md.png"
    out_cfg2 = OUT_DIR / "sample_2_5d_config2_ct_hu_mapping.png"

    plot_5channel_comparison(
        config1_patients,
        config_name="Config 1: MRI-Physics Percentile Windows (plan.md)",
        subtitle="R = Muscle [p20-p60] | G = Cortical Bone [p1-p20] | B = Cartilage/Fluid [p55-p85] -> Depth Averaged (AIP)",
        out_file=out_cfg1
    )

    plot_5channel_comparison(
        config2_patients,
        config_name="Config 2: CT Hounsfield Unit (HU) Rank to Percentile Mapping",
        subtitle="R = Bone/High HU [p70-p99.5] | G = Muscle/Mid HU [p30-p70] | B = Fat/Low HU [p1-p30] -> Depth Averaged (AIP)",
        out_file=out_cfg2
    )

    print("\nVisualisation complete! Both comparison figures generated successfully.")


if __name__ == "__main__":
    main()
