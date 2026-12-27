# 2.5D Tissue-Windowed RGB Representation — Plan

**Goal:** For each of the 58 gold-labeled studies, select the best sagittal series, then compress
the entire 3-D volume into a single 3-channel (RGB) image where each channel encodes a
clinically-distinct tissue view via per-tissue intensity windowing + depth-averaging.

---

## 1. Motivation & Literature Grounding

### 1.1 Why a volumetric-average "summary image"?

Reviewing every slice independently discards spatial redundancy and is expensive for a
study-level classifier. Average-Intensity Projection (AIP) of a windowed volume preserves
global signal statistics while reducing the depth dimension to a single 2-D map. This is the
MRI analogue of the windowed multi-channel CT encoding strategy described in:

- **Lenchik et al. (2019)** "Automated Segmentation of Tissues Using CT and MRI: A Systematic
  Review" — *Academic Radiology* 26(12): 1695–1706. Demonstrates that tissue-specific window
  clipping before averaging significantly improves downstream segmentation accuracy.

- **Huo et al. (2019)** "Stochastic tissue window normalization of deep learning on computed
  tomography" — *Journal of Medical Imaging* 6(4):044005. doi: 10.1117/1.JMI.6.4.044005.
  Establishes tissue-window-based normalization for CT-based CNNs; the core principle of
  assigning distinct intensity windows per tissue channel to drive ImageNet-pretrained
  backbones is directly analogous to the RGB-AIP scheme proposed here.

- **Bien et al. (2018)** "Deep-learning-assisted diagnosis for knee magnetic resonance imaging:
  Development and retrospective validation of MRNet" — *PLOS Medicine* 15(11):e1002686.
  Introduced study-level knee MRI classification using slice-level feature aggregation;
  our AIP is a parameter-free, interpretable alternative aggregation step.

- **Nyúl et al. (2000)** "New variants of a method of MRI scale standardization" — *IEEE TMI*
  19(2):143-150. Standard reference for percentile-based MRI histogram standardization; our
  per-volume percentile clip directly instantiates their landmark-based approach.

- **Mills et al.** "A Systematic Benchmark of Intensity Normalisation Methods for 3D Knee MRI
  Segmentation and Cross-Domain Generalisability" — Oliver Mills, Philip Conaghan, Samuel
  Relton. Confirms volume-wise percentile clipping is among the most robust normalizations
  for multi-center knee MRI segmentation, with strong cross-domain generalisability across
  fat-suppressed and non-fat-suppressed series.

- **Isensee et al. (2021)** "nnU-Net: a self-configuring method for deep learning-based
  biomedical image segmentation" — *Nature Methods* 18(2):203-211. nnU-Net computes
  foreground p0.5-p99.5 clip for MRI. Confirms absolute values are not transferable across
  MRI datasets; percentile anchors must be derived from each volume.

> **Honest caveat:** No paper in the open literature proposes exactly this RGB-AIP scheme for
> knee MRI. The design synthesizes well-established components (tissue windowing, AIP, RGB
> multi-channel encoding) whose individual validity is documented above. We treat this as an
> engineering hypothesis to be validated empirically on the 58-study gold set.

---

## 2. Series Selection (Sagittal Only)

From CONTEXT.md: 40.5% of all series are sagittal; all 58 gold studies have >=1 sagittal
series. Relevant DICOM metadata:

| DICOM Tag | Attribute | Usage |
|---|---|---|
| (0020,0037) | ImageOrientationPatient | confirm sagittal plane |
| (0008,103E) | SeriesDescription | keyword: "SAG", "SAGITTAL" |
| (0018,0020)/(0018,0021) | ScanningSequence/ScanOptions | detect PD, T2, FS, STIR |
| (0018,0088) | SpacingBetweenSlices | prefer thinner slices |
| Derived | Fluid_Sensitive flag | from CONTEXT.md metadata |

**Priority chain per study:**

1. Sagittal + fluid-sensitive (PD-FS, T2-FS, STIR, DESS) — 94.8% of gold studies.
2. Sagittal + T2 (non-fat-suppressed).
3. Sagittal + PD (non-fat-suppressed).
4. Any remaining sagittal series.

Tiebreak: pick the series with the most slices (maximum volumetric coverage).

---

## 3. DICOM -> Pixel Array: Slope / Intercept Correction

MRI DICOM files frequently OMIT RescaleSlope (0028,1053) and RescaleIntercept (0028,1052).
The DICOM standard (PS3.3 C.7.6.3.1.4) marks these as Type 3 (optional) for MR.

Required handling per slice:

    def load_pixel_array(ds):
        arr = ds.pixel_array.astype(np.float32)
        slope     = float(getattr(ds, "RescaleSlope",     1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        return arr * slope + intercept

Slope=1 / Intercept=0 is the safe MRI default; values remain in scanner-arbitrary units.

Also: the RSNA dataset uses mixed transfer syntaxes (uncompressed, JPEG Lossless, JPEG2000).
Always import pylibjpeg before pydicom.dcmread(), or JPEG-Lossless/JPEG2000 series silently
return zeros (noted in CONTEXT.md).

Slice ordering: sort by ImagePositionPatient[0] (the x-coordinate for sagittal series) before
stacking into the volume array. DICOM order on disk is not guaranteed to be spatial order.

---

## 4. The Three Tissue Windows

### 4.1 Critical Distinction: MRI != Hounsfield Units

MRI pixel values are SCANNER-RELATIVE ARBITRARY INTEGERS. They do not map to a universal
physical scale. The Hounsfield analogy is useful conceptually, but clip limits must be defined
as per-volume percentiles, not absolute numbers.

Reasons:
- Muscle at 300 on one scanner may appear as 800 on another (different gain, coil, sequence).
- Fat-suppressed sequences suppress fat signal, collapsing the top of the histogram.
- Fluid-sensitive sequences raise joint fluid to the highest intensities.
- The RSNA gold set is multi-center, multi-scanner (see CONTEXT.md).

### 4.2 Tissue Signal Ordering — PD-FS / T2-FS, Sagittal Knee

From clinical MRI physics and literature above:

| Rank (bright->dark) | Tissue | Notes |
|---|---|---|
| 1 (highest) | Joint fluid / effusion | Hyperintense on T2/PD-FS |
| 2 | Bone marrow edema | Hyperintense on fluid-sensitive |
| 3 | Hyaline cartilage | Intermediate-high; best on PD-FS, DESS |
| 4 | Subcutaneous fat | Suppressed on FS; bright on non-FS |
| 5 | Muscle | Intermediate, relatively stable |
| 6 | Fibrocartilage (meniscus) | Low on T2; intermediate on PD |
| 7 | Cortical bone | Very low (near-null signal) |
| 8 | Background / air | Zero or near-zero |

On non-fat-suppressed T1w sequences the order shifts: fat rises to rank 1-2.

### 4.3 Proposed Percentile Windows

Two parameter sets for the two dominant sequence categories:

#### Set A — Fluid-Sensitive / Fat-Suppressed (PD-FS, T2-FS, STIR, DESS)

| Channel | Tissue | Low-pct | High-pct | Rationale |
|---|---|---|---|---|
| R (Red) | Muscle | p20 | p60 | Intermediate rank; below cartilage/fluid (>p60) and above background (<p20) |
| G (Green) | Bone (cortical) | p1 | p20 | Near-zero signal; p1 excludes true air/background voxels |
| B (Blue) | Cartilage (hyaline) | p55 | p85 | Intermediate-high; fluid and edema dominate above ~p85 |

#### Set B — Non-Fat-Suppressed (T1w, PDw without FS)

| Channel | Tissue | Low-pct | High-pct | Rationale |
|---|---|---|---|---|
| R (Red) | Muscle | p25 | p55 | Fat now occupies top histogram; upper clip lowered |
| G (Green) | Bone (cortical) | p1 | p15 | Cortical still dark; medullary fat bright on T1 so tighter clip |
| B (Blue) | Cartilage | p40 | p70 | Cartilage intermediate; below fat/marrow (>p70) on non-FS |

IMPORTANT: These are starting estimates, NOT validated constants. See Section 6 for the
required calibration step.

### 4.4 Why Not Fixed Absolute Pixel Values?

nnU-Net (Isensee 2021) uses dataset-level p0.5-p99.5 foreground clip for all MRI.
Mills et al. demonstrate that percentile clipping outperforms fixed absolute clip for
multi-center 3D knee MRI across domains (cross-scanner generalisability). Fixed absolute
thresholds would require a calibrated quantitative MRI sequence (e.g., T2 mapping in ms),
which is not what RSNA provides.

---

## 5. Per-Channel Computation Pipeline

For each selected sagittal volume V of shape (H, W, D):

    Step 1: Slope/intercept correct each slice (Section 3).
    Step 2: Sort slices by ImagePositionPatient[0].
    Step 3: Determine sequence type -> choose Set A or Set B.
    Step 4: Compute foreground mask: fg = V > np.percentile(V, 1)
    Step 5: Compute per-volume percentile thresholds from foreground voxels only:
               fg_vals = V[fg]
               lo_R, hi_R = np.percentile(fg_vals, [20, 60])   # muscle, Set A example
               lo_G, hi_G = np.percentile(fg_vals, [ 1, 20])   # bone
               lo_B, hi_B = np.percentile(fg_vals, [55, 85])   # cartilage
    Step 6: Clip and normalise each channel:
               def ch(V, lo, hi):
                   return (np.clip(V, lo, hi) - lo) / (hi - lo + 1e-8)  # -> [0,1]
    Step 7: Average across depth (AIP):
               R = ch(V, lo_R, hi_R).mean(axis=-1)   # shape (H, W)
               G = ch(V, lo_G, hi_G).mean(axis=-1)
               B = ch(V, lo_B, hi_B).mean(axis=-1)
    Step 8: Stack and convert to uint8:
               rgb = np.stack([R, G, B], axis=-1)          # (H, W, 3) float [0,1]
               rgb_u8 = (rgb * 255).clip(0,255).astype(np.uint8)
    Step 9: Resize to model input size (224x224 or 256x256), bilinear.

Use float32 accumulation throughout; never sum all slices then divide (overflow risk with
large 16-bit volumes).

---

## 6. Required Calibration Step (Before Finalising Values)

1. Load 10-15 random gold-subset volumes (mix of FS and non-FS series).
2. Plot the foreground intensity histogram of each volume.
3. Overlay vertical lines at the proposed percentile boundaries.
4. Visually inspect: joint fluid should dominate the top histogram tail on FS sequences;
   cortical bone should cluster near the bottom.
5. Adjust low-pct / high-pct values if a tissue's signal mass falls outside the window.
6. Save final values as named constants in make_2_5d.py.

This is standard practice (nnU-Net fingerprint extraction; Nyúl 2000 landmark selection)
and is not optional for a heterogeneous multi-scanner dataset.

---

## 7. Open Risks

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | Non-standard sequences (STIR, DESS, GRE) may not fit the FS/non-FS binary | Wrong parameter set applied | Audit SeriesDescription; add a DESS-specific Set C if needed |
| 2 | Coil intensity gradient (bright at image edges) inflates high percentiles | Tissue windows shift inward | Otsu-threshold body mask before computing foreground percentiles |
| 3 | Slice ordering on disk != spatial order | AIP averages scrambled slices | Always sort by ImagePositionPatient[0] (verified for sagittal = x-axis) |
| 4 | Multiple sagittal series per study (e.g., PD-FS + T1) — should they be fused? | Information loss if only one used | Start single-series; multi-series fusion is a follow-up experiment |
| 5 | AIP washes out localised pathology (ACL mid-substance) | Reduced detectability | Consider central-50%-slices-only AIP; or also test MIP for comparison |
| 6 | 16-bit stored pixel values with float32 accumulation | Numerical precision | Use per-slice mean accumulation, not running sum |

---

## 8. Deliverables

- make_2_5d.py — implements Sections 3-5 for the 58 gold studies.
- calibrate_windows.ipynb — histogram visualisation for Section 6.
- rgb_summary_images/ — one PNG per study (58 images).
- Qualitative check: inspect 5-10 images by eye for tissue-channel correspondence.
- Quantitative proxy: train EfficientNet-B0 + Attention-MIL on the 3-channel AIP images
  (5-fold OOF) vs. single-series baseline (Approach B OOF AUC = 0.5359).
