"""
probe_quantitative_sequences.py
================================
Run on Kaggle to determine whether any series in the RSNA Knee dataset are
quantitative MRI sequences (T2 map, T1 map, ADC map, etc.) that encode
physical units (milliseconds, mm²/s) rather than arbitrary scanner integers.

KEY DICOM INDICATORS of a quantitative sequence
------------------------------------------------
1. (0008,103E)  SeriesDescription     — keywords: "T2 MAP", "T2MAP", "T2*",
                                        "T1 MAP", "T1MAP", "ADC", "DESS",
                                        "MESE", "MOLLI", "DESPOT"
2. (0028,1054)  RescaleType           — "MS" (milliseconds) means T1/T2 map;
                                        "US" (arbitrary), "OD", "HU" all non-quant
3. (0018,0023)  MRAcquisitionType     — "2D" / "3D" (not directly diagnostic)
4. (0018,0020)  ScanningSequence      — "SE"=spin-echo, "GR"=gradient-echo;
                                        T2* mapping always uses gradient echo
5. (0008,0008)  ImageType             — contains "T2_MAP", "ADC" etc. on some vendors
6. (0018,9089)  DiffusionBValue       — non-zero => DWI/ADC acquisition
7. (0028,1052)  RescaleIntercept  \
   (0028,1053)  RescaleSlope       /  — if RescaleType == "MS" and slope != 1,
                                        pixel = pixel*slope+intercept in ms

STRATEGY
--------
- Sample up to MAX_STUDIES studies (random, reproducible seed).
- For each study, read ONE slice per series (the middle slice is enough for metadata).
- Record the above tags + intensity range.
- Flag series as quantitative if ANY of the criteria trigger.
- Output: CSV + human-readable summary printed to stdout.
"""

import os
import random
import csv
import pathlib
import pydicom

# Optional import for compressed pixel data; not required for metadata header inspection
try:
    import pylibjpeg  # noqa: F401
except ImportError:
    pylibjpeg = None

DATA_DIR   = pathlib.Path("/kaggle/input/competitions/rsna-knee-abnormality-detection/train_series")
OUT_CSV    = pathlib.Path("/kaggle/working/quant_sequence_probe.csv")
MAX_STUDIES = 300          # covers ~6.8% of all 4407 studies — sufficient to detect rare sequences
SEED        = 42

# Keywords that appear in SeriesDescription / ImageType for quantitative sequences
QUANT_KEYWORDS = [
    "T2 MAP", "T2MAP", "T2_MAP", "T2*",
    "T1 MAP", "T1MAP", "T1_MAP",
    "ADC", "DWI",
    "DESS",                            # quantitative-ish (T2* from dual echo)
    "MESE",                            # multi-echo spin echo = T2 mapping source
    "MOLLI", "DESPOT",                 # T1 mapping sequences
    "SYNTHETIC MR", "SYNT",
    "QUANTITATIVE",
]

def get_tag(ds, keyword, default=""):
    try:
        val = getattr(ds, keyword, None)
        return str(val).strip() if val is not None else default
    except Exception:
        return default

def is_quantitative(series_desc, image_type, rescale_type, b_value):
    sd = series_desc.upper()
    it = image_type.upper()
    rt = rescale_type.upper()
    for kw in QUANT_KEYWORDS:
        if kw in sd or kw in it:
            return True, kw
    if rt in ("MS",):                  # milliseconds → T1/T2 map
        return True, f"RescaleType={rescale_type}"
    if b_value and b_value not in ("", "0", "None"):
        return True, f"DiffusionBValue={b_value}"
    return False, ""

def main():
    study_dirs = sorted(DATA_DIR.iterdir())
    random.seed(SEED)
    sampled = random.sample(study_dirs, min(MAX_STUDIES, len(study_dirs)))

    rows = []
    quant_hits = []

    for study_dir in sampled:
        study_uid = study_dir.name
        for series_dir in sorted(study_dir.iterdir()):
            series_uid = series_dir.name
            dcm_files = sorted(series_dir.glob("*.dcm"))
            if not dcm_files:
                continue
            # pick middle slice for metadata
            dcm_path = dcm_files[len(dcm_files) // 2]
            try:
                ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            except Exception as e:
                rows.append({
                    "StudyInstanceUID": study_uid,
                    "SeriesInstanceUID": series_uid,
                    "SeriesDescription": "READ_ERROR",
                    "ImageType": "",
                    "RescaleType": "",
                    "DiffusionBValue": "",
                    "RescaleSlope": "",
                    "RescaleIntercept": "",
                    "IntensityMin": "",
                    "IntensityMax": "",
                    "NumSlices": len(dcm_files),
                    "IsQuantitative": False,
                    "QuantReason": str(e),
                })
                continue

            series_desc   = get_tag(ds, "SeriesDescription")
            image_type    = get_tag(ds, "ImageType")
            rescale_type  = get_tag(ds, "RescaleType")
            rescale_slope = get_tag(ds, "RescaleSlope", "1.0")
            rescale_inter = get_tag(ds, "RescaleIntercept", "0.0")
            b_value       = get_tag(ds, "DiffusionBValue")

            # intensity range of this one slice (attempt pixel read only if needed)
            try:
                ds_full = pydicom.dcmread(str(dcm_path), stop_before_pixels=False)
                arr = ds_full.pixel_array.astype("float32")
                slope = float(rescale_slope) if rescale_slope else 1.0
                inter = float(rescale_inter) if rescale_inter else 0.0
                arr   = arr * slope + inter
                i_min, i_max = float(arr.min()), float(arr.max())
            except Exception:
                i_min, i_max = "", ""

            is_quant, reason = is_quantitative(series_desc, image_type, rescale_type, b_value)

            row = {
                "StudyInstanceUID":  study_uid,
                "SeriesInstanceUID": series_uid,
                "SeriesDescription": series_desc,
                "ImageType":         image_type,
                "RescaleType":       rescale_type,
                "DiffusionBValue":   b_value,
                "RescaleSlope":      rescale_slope,
                "RescaleIntercept":  rescale_inter,
                "IntensityMin":      round(i_min, 2) if i_min != "" else "",
                "IntensityMax":      round(i_max, 2) if i_max != "" else "",
                "NumSlices":         len(dcm_files),
                "IsQuantitative":    is_quant,
                "QuantReason":       reason,
            }
            rows.append(row)
            if is_quant:
                quant_hits.append(row)

    # Write CSV
    fieldnames = list(rows[0].keys()) if rows else []
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    total_series = len(rows)
    print(f"\n{'='*70}")
    print(f"QUANTITATIVE SEQUENCE PROBE — {MAX_STUDIES} sampled studies")
    print(f"{'='*70}")
    print(f"Total series sampled  : {total_series}")
    print(f"Quantitative hits     : {len(quant_hits)}")
    print(f"Proportion            : {len(quant_hits)/total_series*100:.2f}%")

    if quant_hits:
        print("\nQUANTITATIVE SERIES FOUND:")
        for h in quant_hits:
            print(f"  Study: {h['StudyInstanceUID'][:30]}...")
            print(f"  Series: {h['SeriesInstanceUID'][:30]}...")
            print(f"  SeriesDescription : {h['SeriesDescription']}")
            print(f"  RescaleType       : {h['RescaleType']}")
            print(f"  IntensityRange    : [{h['IntensityMin']}, {h['IntensityMax']}]")
            print(f"  Reason            : {h['QuantReason']}")
            print()
    else:
        print("\nNO quantitative sequences detected in this sample.")
        print("All series appear to be qualitative (arbitrary scanner units).")
        print("Conclusion: percentile-based normalization is required.")

    # Unique SeriesDescriptions (regardless of quantitative status)
    all_descs = sorted(set(r["SeriesDescription"] for r in rows if r["SeriesDescription"]))
    print(f"\nAll unique SeriesDescription values ({len(all_descs)} total):")
    for d in all_descs:
        print(f"  {d!r}")

    print(f"\nFull results saved to: {OUT_CSV}")

if __name__ == "__main__":
    main()
