"""
Formats 7bench.csv into 14 clearly defined, side-by-side evaluation boxes:
- 7 models x 2 boxes each = 14 boxes total
- Left Box: 5-Fold OOF Validation (N=49)
- Right Box: Holdout Test 5-Fold Ensemble (N=9)
- Structured headers, visual dividers, and clean column names
"""

import pathlib
import pandas as pd

SRC_CSV = pathlib.Path(__file__).parent / "7bench.csv"

# Load raw dataframe
df = pd.read_csv(SRC_CSV)
models = df["Model"].unique()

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

csv_lines = []

# Section 1: Executive Leaderboard across all 7 models
csv_lines.append("# ====================================================================================================================================================================================================================")
csv_lines.append("# EXECUTIVE BENCHMARK LEADERBOARD: 7 VISION BACKBONES (SORTED BY 5-FOLD OOF MACRO ROC-AUC)")
csv_lines.append("# ====================================================================================================================================================================================================================")
csv_lines.append("Rank,Model,OOF_Macro_AUC,OOF_PR_AUC,OOF_F1_0.50,OOF_Calib_F1,Test_Macro_AUC,Test_PR_AUC,Test_F1_0.50,Test_Frozen_Opt_F1")

macro_df = df[df["Pathology"] == "OVERALL_MACRO"].sort_values(by="OOF_ROC_AUC", ascending=False).reset_index(drop=True)
for rank, r in macro_df.iterrows():
    csv_lines.append(f"{rank+1},{r['Model']},{r['OOF_ROC_AUC']:.4f},{r['OOF_PR_AUC']:.4f},{r['OOF_F1']:.4f},{r['OOF_Calib_F1']:.4f},{r['Test_ROC_AUC']:.4f},{r['Test_PR_AUC']:.4f},{r['Test_F1']:.4f},{r['Test_Frozen_Opt_F1']:.4f}")

csv_lines.append("")
csv_lines.append("")

# Section 2: 14 Grouped Boxes (2 per model)
box_counter = 1
for m_idx, m in enumerate(models):
    m_sub = df[df["Model"] == m].reset_index(drop=True)
    box_oof_num = box_counter
    box_test_num = box_counter + 1
    box_counter += 2

    csv_lines.append("# ====================================================================================================================================================================================================================")
    csv_lines.append(f"# MODEL [{m_idx+1}/7]: {m.upper()}  -->  BOX {box_oof_num}: 5-FOLD OOF VALIDATION (N=49)  ||  BOX {box_test_num}: HOLDOUT TEST ENSEMBLE (N=9)")
    csv_lines.append("# ====================================================================================================================================================================================================================")

    # Super-header row
    oof_super = f"[--- BOX {box_oof_num}: {m} (5-FOLD OOF VALIDATION | N=49) ---]"
    test_super = f"[--- BOX {box_test_num}: {m} (HOLDOUT TEST 5-FOLD ENSEMBLE | N=9) ---]"
    super_row = [oof_super] + [""] * 22 + ["|", test_super] + [""] * 22
    csv_lines.append(",".join(super_row))

    # Column header row
    col_row = ["Pathology"] + oof_metric_names + ["|", "Pathology"] + test_metric_names
    csv_lines.append(",".join(col_row))

    # 15 Data rows
    for _, r in m_sub.iterrows():
        p = r["Pathology"]
        oof_vals = [f"{r[c]}" for c in oof_raw_cols]
        test_vals = [f"{r[c]}" for c in test_raw_cols]
        row_str = f"{p}," + ",".join(oof_vals) + f",|,{p}," + ",".join(test_vals)
        csv_lines.append(row_str)

    csv_lines.append("")
    csv_lines.append("")

formatted_csv_content = "\n".join(csv_lines) + "\n"

with open(SRC_CSV, "w", encoding="utf-8") as f:
    f.write(formatted_csv_content)

print(f"Successfully formatted {SRC_CSV} into 14 distinct side-by-side boxes!")
