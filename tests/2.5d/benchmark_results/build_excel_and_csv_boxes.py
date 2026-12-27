"""
Generates:
1. tests/2.5d/7bench.csv: Clean CSV without any markdown '# ===' syntax, cleanly dividing the 14 boxes.
2. tests/2.5d/7bench_14_boxes.xlsx: Real Excel workbook with 2px solid black borders around each of the 14 boxes.
3. tests/2.5d/7bench_14_boxes.html: HTML viewer updated with 2px solid black box borders.
"""

import pathlib
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = pathlib.Path(__file__).parent
RAW_CSV = ROOT / "7bench_stacked_boxes.csv"
OUT_CSV = ROOT / "7bench.csv"
OUT_XLSX = ROOT / "7bench_14_boxes.xlsx"
OUT_HTML = ROOT / "7bench_14_boxes.html"

# Load source data
df = pd.read_csv(RAW_CSV)
models = df["Model"].unique()

oof_metrics = [
    "Pathology", "Total", "Positives", "Prevalence", "TP", "FP", "TN", "FN",
    "ROC_AUC", "PR_AUC", "Accuracy", "Balanced_Acc", "Sensitivity", "Specificity",
    "Precision", "NPV", "F1", "F2", "MCC", "Brier", "LogLoss", "Decision_Threshold", "Calibrated_F1"
]

oof_headers = [
    "Pathology", "Total", "Pos", "Prev", "TP", "FP", "TN", "FN",
    "ROC_AUC", "PR_AUC", "Accuracy", "Balanced_Acc", "Sensitivity", "Specificity",
    "Precision", "NPV", "F1", "F2", "MCC", "Brier", "LogLoss", "Opt_Thresh", "Calib_F1"
]

test_headers = [
    "Pathology", "Total", "Pos", "Prev", "TP", "FP", "TN", "FN",
    "ROC_AUC", "PR_AUC", "Accuracy", "Balanced_Acc", "Sensitivity", "Specificity",
    "Precision", "NPV", "F1", "F2", "MCC", "Brier", "LogLoss", "Frozen_Thresh", "Frozen_Opt_F1"
]

# ==============================================================================
# 1. Clean CSV generation (NO markdown `# ===` characters!)
# ==============================================================================
csv_lines = []

# Executive Leaderboard
csv_lines.append("EXECUTIVE BENCHMARK LEADERBOARD: 7 VISION BACKBONES (SORTED BY 5-FOLD OOF MACRO ROC-AUC)")
csv_lines.append("Rank,Model,OOF_Macro_AUC,OOF_PR_AUC,OOF_F1_0.50,OOF_Calib_F1,Test_Macro_AUC,Test_PR_AUC,Test_F1_0.50,Test_Frozen_Opt_F1")

leaderboard = []
for m in models:
    sub_oof = df[(df["Model"] == m) & (df["Split"] == "5-Fold OOF") & (df["Pathology"] == "OVERALL_MACRO")].iloc[0]
    sub_test = df[(df["Model"] == m) & (df["Split"] == "Holdout Test") & (df["Pathology"] == "OVERALL_MACRO")].iloc[0]
    leaderboard.append({
        "Model": m,
        "OOF_Macro_AUC": sub_oof["ROC_AUC"],
        "OOF_PR_AUC": sub_oof["PR_AUC"],
        "OOF_F1": sub_oof["F1"],
        "OOF_Calib_F1": sub_oof["Calibrated_F1"],
        "Test_Macro_AUC": sub_test["ROC_AUC"],
        "Test_PR_AUC": sub_test["PR_AUC"],
        "Test_F1": sub_test["F1"],
        "Test_Frozen_Opt_F1": sub_test["Calibrated_F1"]
    })

lead_df = pd.DataFrame(leaderboard).sort_values(by="OOF_Macro_AUC", ascending=False).reset_index(drop=True)
for rank, r in lead_df.iterrows():
    csv_lines.append(f"{rank+1},{r['Model']},{r['OOF_Macro_AUC']:.4f},{r['OOF_PR_AUC']:.4f},{r['OOF_F1']:.4f},{r['OOF_Calib_F1']:.4f},{r['Test_Macro_AUC']:.4f},{r['Test_PR_AUC']:.4f},{r['Test_F1']:.4f},{r['Test_Frozen_Opt_F1']:.4f}")

csv_lines.append("")
csv_lines.append("")

box_count = 1
for m_idx, m in enumerate(models):
    oof_data = df[(df["Model"] == m) & (df["Split"] == "5-Fold OOF")].reset_index(drop=True)
    test_data = df[(df["Model"] == m) & (df["Split"] == "Holdout Test")].reset_index(drop=True)

    box_oof = box_count
    box_test = box_count + 1
    box_count += 2

    # Model Title
    csv_lines.append(f"MODEL [{m_idx+1}/7]: {m.upper()} --- BOX {box_oof}: 5-FOLD OOF VALIDATION (N=49) | BOX {box_test}: HOLDOUT TEST ENSEMBLE (N=9)")
    
    # Super-header row
    super_oof = f"BOX {box_oof}: {m} 5-FOLD OOF VALIDATION (N=49)"
    super_test = f"BOX {box_test}: {m} HOLDOUT TEST 5-FOLD ENSEMBLE (N=9)"
    super_line = [super_oof] + [""] * 22 + ["|", super_test] + [""] * 22
    csv_lines.append(",".join(super_line))

    # Headers
    col_line = oof_headers + ["|"] + test_headers
    csv_lines.append(",".join(col_line))

    # 15 Data rows
    for i in range(len(oof_data)):
        r_o = oof_data.iloc[i]
        r_t = test_data.iloc[i]
        
        o_vals = [str(r_o[c]) if c in ["Pathology", "Total", "Positives", "TP", "FP", "TN", "FN"] else f"{r_o[c]:.4f}" if isinstance(r_o[c], float) else str(r_o[c]) for c in oof_metrics]
        t_vals = [str(r_t[c]) if c in ["Pathology", "Total", "Positives", "TP", "FP", "TN", "FN"] else f"{r_t[c]:.4f}" if isinstance(r_t[c], float) else str(r_t[c]) for c in oof_metrics]
        
        row_str = ",".join(o_vals) + ",|," + ",".join(t_vals)
        csv_lines.append(row_str)

    csv_lines.append("")
    csv_lines.append("")

with open(OUT_CSV, "w", encoding="utf-8") as f:
    f.write("\n".join(csv_lines) + "\n")
print(f"Saved clean, non-markdown {OUT_CSV}")


# ==============================================================================
# 2. Excel Workbook Generation with 2px Solid Black Borders
# ==============================================================================
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "14_Benchmark_Boxes"
ws.views.sheetView[0].showGridLines = True

# Styling definitions
font_title = Font(name="Calibri", size=13, bold=True, color="000000")
font_super = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
font_header = Font(name="Calibri", size=9, bold=True, color="000000")
font_data = Font(name="Calibri", size=9, color="000000")
font_summary = Font(name="Calibri", size=9, bold=True, color="000000")

fill_super_oof = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")  # Dark Blue
fill_super_test = PatternFill(start_color="2E75B6", end_color="2E75B6", fill_type="solid") # Steel Blue
fill_header = PatternFill(start_color="E7E6E6", end_color="E7E6E6", fill_type="solid")     # Light Grey
fill_summary = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")    # Soft Grey

align_center = Alignment(horizontal="center", vertical="center")
align_left = Alignment(horizontal="left", vertical="center")
align_right = Alignment(horizontal="right", vertical="center")

# Border definitions (medium = 2px solid border in Excel)
side_med = Side(border_style="medium", color="000000")
side_thin = Side(border_style="thin", color="D9D9D9")
side_double = Side(border_style="double", color="000000")

def apply_box_borders(ws, start_row, start_col, end_row, end_col):
    """Draws a 2px solid black border around the outer edges of a box, with thin grid inside."""
    for r in range(start_row, end_row + 1):
        for c in range(start_col, end_col + 1):
            cell = ws.cell(row=r, column=c)
            top = side_med if r == start_row else side_thin
            bottom = side_med if r == end_row else side_thin
            left = side_med if c == start_col else side_thin
            right = side_med if c == end_col else side_thin
            
            # Keep existing double bottom on header if present
            if r == start_row + 1 and cell.border and cell.border.bottom == side_double:
                bottom = side_double
            cell.border = Border(top=top, bottom=bottom, left=left, right=right)

current_row = 2

# Leaderboard in Excel
ws.cell(row=current_row, column=1, value="EXECUTIVE BENCHMARK LEADERBOARD: 7 VISION BACKBONES").font = font_title
current_row += 1

lead_cols = ["Rank", "Model", "OOF Macro AUC", "OOF PR-AUC", "OOF F1 (0.50)", "OOF Calib F1", "Test Macro AUC", "Test PR-AUC", "Test F1 (0.50)", "Test Frozen Opt F1"]
for c_idx, col_name in enumerate(lead_cols, start=1):
    cell = ws.cell(row=current_row, column=c_idx, value=col_name)
    cell.font = font_header
    cell.fill = fill_header
    cell.alignment = align_center

lead_start_row = current_row
current_row += 1

for rank, r in lead_df.iterrows():
    ws.cell(row=current_row, column=1, value=rank+1).alignment = align_center
    ws.cell(row=current_row, column=2, value=r['Model']).alignment = align_left
    ws.cell(row=current_row, column=3, value=round(r['OOF_Macro_AUC'], 4)).number_format = "0.0000"
    ws.cell(row=current_row, column=4, value=round(r['OOF_PR_AUC'], 4)).number_format = "0.0000"
    ws.cell(row=current_row, column=5, value=round(r['OOF_F1'], 4)).number_format = "0.0000"
    ws.cell(row=current_row, column=6, value=round(r['OOF_Calib_F1'], 4)).number_format = "0.0000"
    ws.cell(row=current_row, column=7, value=round(r['Test_Macro_AUC'], 4)).number_format = "0.0000"
    ws.cell(row=current_row, column=8, value=round(r['Test_PR_AUC'], 4)).number_format = "0.0000"
    ws.cell(row=current_row, column=9, value=round(r['Test_F1'], 4)).number_format = "0.0000"
    ws.cell(row=current_row, column=10, value=round(r['Test_Frozen_Opt_F1'], 4)).number_format = "0.0000"
    current_row += 1

apply_box_borders(ws, lead_start_row, 1, current_row - 1, 10)
current_row += 3

# 14 Boxes (2 per model)
box_counter = 1
for m_idx, m in enumerate(models):
    oof_data = df[(df["Model"] == m) & (df["Split"] == "5-Fold OOF")].reset_index(drop=True)
    test_data = df[(df["Model"] == m) & (df["Split"] == "Holdout Test")].reset_index(drop=True)

    box_oof = box_counter
    box_test = box_counter + 1
    box_counter += 2

    # Model Title Row
    model_title = f"MODEL [{m_idx+1}/7]: {m.upper()} --- BOX {box_oof} (OOF) & BOX {box_test} (HOLDOUT TEST)"
    ws.cell(row=current_row, column=1, value=model_title).font = font_title
    current_row += 1

    box_start_row = current_row

    # Super-Header Row
    # Box A: OOF (Col 1 to 23)
    ws.merge_cells(start_row=current_row, start_column=1, end_row=current_row, end_column=23)
    cell_oof = ws.cell(row=current_row, column=1, value=f"BOX {box_oof}: {m} --- 5-FOLD OUT-OF-FOLD VALIDATION (N=49)")
    cell_oof.font = font_super
    cell_oof.fill = fill_super_oof
    cell_oof.alignment = align_center

    # Separator Col 24 (Blank)
    ws.cell(row=current_row, column=24, value="")

    # Box B: Test (Col 25 to 47)
    ws.merge_cells(start_row=current_row, start_column=25, end_row=current_row, end_column=47)
    cell_test = ws.cell(row=current_row, column=25, value=f"BOX {box_test}: {m} --- HOLDOUT TEST 5-FOLD ENSEMBLE (N=9)")
    cell_test.font = font_super
    cell_test.fill = fill_super_test
    cell_test.alignment = align_center

    current_row += 1

    # Column Headers Row
    # OOF Headers (Cols 1-23)
    for c_idx, h in enumerate(oof_headers, start=1):
        c = ws.cell(row=current_row, column=c_idx, value=h)
        c.font = font_header
        c.fill = fill_header
        c.alignment = align_center

    # Separator Col 24
    ws.cell(row=current_row, column=24, value="")

    # Test Headers (Cols 25-47)
    for c_idx, h in enumerate(test_headers, start=25):
        c = ws.cell(row=current_row, column=c_idx, value=h)
        c.font = font_header
        c.fill = fill_header
        c.alignment = align_center

    current_row += 1

    # 15 Data Rows
    for i in range(len(oof_data)):
        r_o = oof_data.iloc[i]
        r_t = test_data.iloc[i]
        is_summary = "OVERALL" in str(r_o["Pathology"])
        row_font = font_summary if is_summary else font_data
        row_fill = fill_summary if is_summary else None

        # OOF Values (Cols 1-23)
        for c_idx, m_col in enumerate(oof_metrics, start=1):
            val = r_o[m_col]
            cell = ws.cell(row=current_row, column=c_idx, value=val)
            cell.font = row_font
            if row_fill: cell.fill = row_fill
            if isinstance(val, float):
                cell.number_format = "0.0000"
                cell.alignment = align_right
            elif isinstance(val, int):
                cell.alignment = align_right
            else:
                cell.alignment = align_left

        # Separator Col 24
        ws.cell(row=current_row, column=24, value="")

        # Test Values (Cols 25-47)
        for c_idx, m_col in enumerate(oof_metrics, start=25):
            val = r_t[m_col]
            cell = ws.cell(row=current_row, column=c_idx, value=val)
            cell.font = row_font
            if row_fill: cell.fill = row_fill
            if isinstance(val, float):
                cell.number_format = "0.0000"
                cell.alignment = align_right
            elif isinstance(val, int):
                cell.alignment = align_right
            else:
                cell.alignment = align_left

        current_row += 1

    box_end_row = current_row - 1

    # Apply 2px solid black border around Box A (OOF: Cols 1-23)
    apply_box_borders(ws, box_start_row, 1, box_end_row, 23)
    
    # Apply 2px solid black border around Box B (Test: Cols 25-47)
    apply_box_borders(ws, box_start_row, 25, box_end_row, 47)

    current_row += 3

# Auto-adjust column widths
ws.column_dimensions[get_column_letter(24)].width = 3  # Narrow separator
for col in range(1, 48):
    if col == 24: continue
    col_letter = get_column_letter(col)
    max_len = max(len(str(ws.cell(row=r, column=col).value or '')) for r in range(1, min(current_row, 50)))
    ws.column_dimensions[col_letter].width = max(max_len + 2, 8)

wb.save(OUT_XLSX)
print(f"Saved Excel Workbook with 2px solid black borders: {OUT_XLSX}")
