"""
Generates organized views of 7bench.csv:
1. 7bench_14_boxes.html: Interactive modern dashboard with 14 side-by-side boxes (OOF vs Test per model)
2. 7bench_14_boxes.md: Clean Markdown tables grouped into 14 distinct boxes
3. 7bench_stacked_boxes.csv: 25-column clean CSV with separate OOF and Test blocks per model
"""

import pathlib
import pandas as pd

SRC_CSV = pathlib.Path(__file__).parent / "7bench.csv"
OUT_DIR = pathlib.Path(__file__).parent

df = pd.read_csv(SRC_CSV)
models = df["Model"].unique()

# ==========================================
# 1. Generate Stacked 25-Column CSV
# ==========================================
stacked_rows = []
for _, row in df.iterrows():
    m = row["Model"]
    p = row["Pathology"]
    # OOF row
    stacked_rows.append({
        "Model": m,
        "Split": "5-Fold OOF",
        "Pathology": p,
        "Total": row["OOF_Total"],
        "Positives": row["OOF_Pos"],
        "Prevalence": row["OOF_Prev"],
        "TP": row["OOF_TP"],
        "FP": row["OOF_FP"],
        "TN": row["OOF_TN"],
        "FN": row["OOF_FN"],
        "ROC_AUC": row["OOF_ROC_AUC"],
        "PR_AUC": row["OOF_PR_AUC"],
        "Accuracy": row["OOF_Accuracy"],
        "Balanced_Acc": row["OOF_Balanced_Acc"],
        "Sensitivity": row["OOF_Sensitivity"],
        "Specificity": row["OOF_Specificity"],
        "Precision": row["OOF_Precision"],
        "NPV": row["OOF_NPV"],
        "F1": row["OOF_F1"],
        "F2": row["OOF_F2"],
        "MCC": row["OOF_MCC"],
        "Brier": row["OOF_Brier"],
        "LogLoss": row["OOF_LogLoss"],
        "Decision_Threshold": row["OOF_Opt_Threshold"],
        "Calibrated_F1": row["OOF_Calib_F1"]
    })
    # Test row
    stacked_rows.append({
        "Model": m,
        "Split": "Holdout Test",
        "Pathology": p,
        "Total": row["Test_Total"],
        "Positives": row["Test_Pos"],
        "Prevalence": row["Test_Prev"],
        "TP": row["Test_TP"],
        "FP": row["Test_FP"],
        "TN": row["Test_TN"],
        "FN": row["Test_FN"],
        "ROC_AUC": row["Test_ROC_AUC"],
        "PR_AUC": row["Test_PR_AUC"],
        "Accuracy": row["Test_Accuracy"],
        "Balanced_Acc": row["Test_Balanced_Acc"],
        "Sensitivity": row["Test_Sensitivity"],
        "Specificity": row["Test_Specificity"],
        "Precision": row["Test_Precision"],
        "NPV": row["Test_NPV"],
        "F1": row["Test_F1"],
        "F2": row["Test_F2"],
        "MCC": row["Test_MCC"],
        "Brier": row["Test_Brier"],
        "LogLoss": row["Test_LogLoss"],
        "Decision_Threshold": row["OOF_Opt_Threshold"],  # Frozen from OOF
        "Calibrated_F1": row["Test_Frozen_Opt_F1"]
    })

df_stacked = pd.DataFrame(stacked_rows)
df_stacked.to_csv(OUT_DIR / "7bench_stacked_boxes.csv", index=False)
print("Saved 7bench_stacked_boxes.csv (210 rows x 25 columns)")

# ==========================================
# 2. Generate Markdown Report with 14 Boxes
# ==========================================
md_lines = [
    "# Multi-Backbone Benchmark Suite — 14 Grouped Evaluation Boxes",
    "",
    "> **Architecture Overview:**",
    "> - 7 Pretrained Vision Backbones evaluated under identical conditions (Frozen backbone + GAP+GMP head + Unweighted BCE).",
    "> - Each model has **two structured boxes side-by-side**: Box A (5-Fold Out-of-Fold Cross-Validation, N=49) and Box B (Holdout Test Ensemble, N=9).",
    "> - Total = **14 evaluation boxes**.",
    "",
    "## Quick Executive Leaderboard (Macro Averages across All 7 Models)",
    "",
    "| Rank | Model Backbone | 5-Fold OOF Macro AUC | 5-Fold OOF PR-AUC | OOF F1 (0.50) | OOF Calib F1 | Holdout Test Macro AUC | Test PR-AUC | Test F1 (0.50) | Test Frozen F1 |",
    "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
]

macro_df = df[df["Pathology"] == "OVERALL_MACRO"].sort_values(by="OOF_ROC_AUC", ascending=False).reset_index(drop=True)
for rank, r in macro_df.iterrows():
    md_lines.append(
        f"| {rank+1} | **{r['Model']}** | `{r['OOF_ROC_AUC']:.4f}` | `{r['OOF_PR_AUC']:.4f}` | `{r['OOF_F1']:.4f}` | `{r['OOF_Calib_F1']:.4f}` | `{r['Test_ROC_AUC']:.4f}` | `{r['Test_PR_AUC']:.4f}` | `{r['Test_F1']:.4f}` | `{r['Test_Frozen_Opt_F1']:.4f}` |"
    )

md_lines.append("\n---\n")

for m_idx, m in enumerate(models):
    m_sub = df[df["Model"] == m]
    md_lines.append(f"## Model [{m_idx+1}/7]: {m}\n")
    md_lines.append(f"### 📦 Box {m_idx*2 + 1}: {m} — 5-Fold OOF Cross-Validation (N=49)\n")
    md_lines.append("| Pathology | Pos / Total | Prev | ROC-AUC | PR-AUC | Sens (Rec) | Spec | Prec | F1 (0.50) | MCC | Brier | Opt Thresh | Calib F1 |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in m_sub.iterrows():
        p_bold = f"**{r['Pathology']}**" if "OVERALL" in r['Pathology'] else r['Pathology']
        md_lines.append(
            f"| {p_bold} | {r['OOF_Pos']}/{r['OOF_Total']} | {r['OOF_Prev']:.1%} | {r['OOF_ROC_AUC']:.4f} | {r['OOF_PR_AUC']:.4f} | {r['OOF_Sensitivity']:.2f} | {r['OOF_Specificity']:.2f} | {r['OOF_Precision']:.2f} | {r['OOF_F1']:.4f} | {r['OOF_MCC']:.3f} | {r['OOF_Brier']:.4f} | {r['OOF_Opt_Threshold']:.2f} | **{r['OOF_Calib_F1']:.4f}** |"
        )
    md_lines.append("\n")

    md_lines.append(f"### 📦 Box {m_idx*2 + 2}: {m} — Holdout Test 5-Fold Ensemble (N=9)\n")
    md_lines.append("| Pathology | Pos / Total | Prev | ROC-AUC | PR-AUC | Sens (Rec) | Spec | Prec | F1 (0.50) | MCC | Brier | Frozen Thresh | Frozen Opt F1 |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in m_sub.iterrows():
        p_bold = f"**{r['Pathology']}**" if "OVERALL" in r['Pathology'] else r['Pathology']
        md_lines.append(
            f"| {p_bold} | {r['Test_Pos']}/{r['Test_Total']} | {r['Test_Prev']:.1%} | {r['Test_ROC_AUC']:.4f} | {r['Test_PR_AUC']:.4f} | {r['Test_Sensitivity']:.2f} | {r['Test_Specificity']:.2f} | {r['Test_Precision']:.2f} | {r['Test_F1']:.4f} | {r['Test_MCC']:.3f} | {r['Test_Brier']:.4f} | {r['OOF_Opt_Threshold']:.2f} | **{r['Test_Frozen_Opt_F1']:.4f}** |"
        )
    md_lines.append("\n---\n")

with open(OUT_DIR / "7bench_14_boxes.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines))
print("Saved 7bench_14_boxes.md")

# ==========================================
# 3. Generate Interactive HTML Dashboard
# ==========================================
html_models = []
for m_idx, m in enumerate(models):
    m_sub = df[df["Model"] == m]
    
    # OOF rows
    oof_rows_html = ""
    for _, r in m_sub.iterrows():
        is_summary = "OVERALL" in r['Pathology']
        tr_class = "summary-row" if is_summary else ""
        oof_rows_html += f"""
        <tr class="{tr_class}">
            <td><strong>{r['Pathology']}</strong></td>
            <td>{r['OOF_Pos']}/{r['OOF_Total']} ({r['OOF_Prev']:.0%})</td>
            <td class="num font-bold">{r['OOF_ROC_AUC']:.4f}</td>
            <td class="num">{r['OOF_PR_AUC']:.4f}</td>
            <td class="num">{r['OOF_Sensitivity']:.2f}</td>
            <td class="num">{r['OOF_Specificity']:.2f}</td>
            <td class="num">{r['OOF_Precision']:.2f}</td>
            <td class="num">{r['OOF_F1']:.4f}</td>
            <td class="num">{r['OOF_MCC']:.3f}</td>
            <td class="num badge-col"><span class="badge thresh">{r['OOF_Opt_Threshold']:.2f}</span></td>
            <td class="num badge-col"><span class="badge calib">{r['OOF_Calib_F1']:.4f}</span></td>
        </tr>
        """
        
    # Test rows
    test_rows_html = ""
    for _, r in m_sub.iterrows():
        is_summary = "OVERALL" in r['Pathology']
        tr_class = "summary-row" if is_summary else ""
        test_rows_html += f"""
        <tr class="{tr_class}">
            <td><strong>{r['Pathology']}</strong></td>
            <td>{r['Test_Pos']}/{r['Test_Total']} ({r['Test_Prev']:.0%})</td>
            <td class="num font-bold">{r['Test_ROC_AUC']:.4f}</td>
            <td class="num">{r['Test_PR_AUC']:.4f}</td>
            <td class="num">{r['Test_Sensitivity']:.2f}</td>
            <td class="num">{r['Test_Specificity']:.2f}</td>
            <td class="num">{r['Test_Precision']:.2f}</td>
            <td class="num">{r['Test_F1']:.4f}</td>
            <td class="num">{r['Test_MCC']:.3f}</td>
            <td class="num badge-col"><span class="badge thresh">{r['OOF_Opt_Threshold']:.2f}</span></td>
            <td class="num badge-col"><span class="badge calib">{r['Test_Frozen_Opt_F1']:.4f}</span></td>
        </tr>
        """

    macro_row = m_sub[m_sub['Pathology'] == 'OVERALL_MACRO'].iloc[0]
    
    html_models.append(f"""
    <section class="model-section" id="{m.lower().replace('-', '').replace(' ', '')}">
        <div class="model-header">
            <div class="model-title-group">
                <span class="model-badge">Model {m_idx+1} of 7</span>
                <h2>{m}</h2>
            </div>
            <div class="model-kpis">
                <div class="kpi-chip">
                    <span class="label">OOF Macro AUC</span>
                    <span class="val highlight">{macro_row['OOF_ROC_AUC']:.4f}</span>
                </div>
                <div class="kpi-chip">
                    <span class="label">OOF Calib F1</span>
                    <span class="val">{macro_row['OOF_Calib_F1']:.4f}</span>
                </div>
                <div class="kpi-chip">
                    <span class="label">Test Macro AUC</span>
                    <span class="val highlight">{macro_row['Test_ROC_AUC']:.4f}</span>
                </div>
                <div class="kpi-chip">
                    <span class="label">Test Frozen F1</span>
                    <span class="val">{macro_row['Test_Frozen_Opt_F1']:.4f}</span>
                </div>
            </div>
        </div>

        <div class="boxes-container">
            <!-- Box A: OOF -->
            <div class="benchmark-box box-oof">
                <div class="box-header">
                    <div class="box-badge oof">BOX {m_idx*2 + 1}</div>
                    <div class="box-title">
                        <h3>5-Fold Out-of-Fold Cross-Validation</h3>
                        <span class="sub">Study Cohort: N = 49 patients | Out-of-Fold Ensembled Folds</span>
                    </div>
                </div>
                <div class="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>Pathology</th>
                                <th>Cases (Prev)</th>
                                <th>ROC-AUC</th>
                                <th>PR-AUC</th>
                                <th>Sens</th>
                                <th>Spec</th>
                                <th>Prec</th>
                                <th>F1@0.5</th>
                                <th>MCC</th>
                                <th>Opt T</th>
                                <th>Calib F1</th>
                            </tr>
                        </thead>
                        <tbody>
                            {oof_rows_html}
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- Box B: Test -->
            <div class="benchmark-box box-test">
                <div class="box-header">
                    <div class="box-badge test">BOX {m_idx*2 + 2}</div>
                    <div class="box-title">
                        <h3>Holdout Test Evaluation</h3>
                        <span class="sub">Study Cohort: N = 9 patients | 5-Fold Model Ensemble</span>
                    </div>
                </div>
                <div class="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>Pathology</th>
                                <th>Cases (Prev)</th>
                                <th>ROC-AUC</th>
                                <th>PR-AUC</th>
                                <th>Sens</th>
                                <th>Spec</th>
                                <th>Prec</th>
                                <th>F1@0.5</th>
                                <th>MCC</th>
                                <th>Frozen T</th>
                                <th>Frozen F1</th>
                            </tr>
                        </thead>
                        <tbody>
                            {test_rows_html}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </section>
    """)

full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>7-Backbone Benchmark Suite — 14 Grouped Evaluation Boxes</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg: #090d16;
            --card-bg: #111827;
            --card-border: #1f2937;
            --oof-color: #3b82f6;
            --test-color: #10b981;
            --accent: #8b5cf6;
            --text: #f3f4f6;
            --text-muted: #9ca3af;
            --row-alt: #161f30;
            --highlight: #38bdf8;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            background: var(--bg);
            color: var(--text);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            line-height: 1.5;
            padding: 30px;
        }}
        header {{
            max-width: 1700px;
            margin: 0 auto 35px auto;
            border-bottom: 1px solid var(--card-border);
            padding-bottom: 25px;
        }}
        .header-badge {{
            display: inline-block;
            background: rgba(139, 92, 246, 0.15);
            color: #a78bfa;
            border: 1px solid rgba(139, 92, 246, 0.3);
            font-size: 12px;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 9999px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 12px;
        }}
        h1 {{
            font-size: 30px;
            font-weight: 800;
            color: #fff;
            letter-spacing: -0.5px;
            margin-bottom: 10px;
        }}
        p.subtitle {{
            color: var(--text-muted);
            font-size: 15px;
            max-width: 1000px;
        }}
        .nav-chips {{
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 20px;
        }}
        .nav-chip {{
            background: #1e293b;
            color: #cbd5e1;
            padding: 7px 14px;
            border-radius: 8px;
            text-decoration: none;
            font-size: 13px;
            font-weight: 600;
            border: 1px solid #334155;
            transition: all 0.2s ease;
        }}
        .nav-chip:hover {{
            background: var(--oof-color);
            color: #fff;
            border-color: var(--oof-color);
        }}
        .main-container {{
            max-width: 1700px;
            margin: 0 auto;
            display: flex;
            flex-direction: column;
            gap: 40px;
        }}
        .model-section {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        }}
        .model-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 15px;
            margin-bottom: 22px;
            padding-bottom: 16px;
            border-bottom: 1px solid #1f2937;
        }}
        .model-title-group h2 {{
            font-size: 22px;
            font-weight: 800;
            color: #fff;
        }}
        .model-badge {{
            font-size: 11px;
            font-weight: 700;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .model-kpis {{
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
        }}
        .kpi-chip {{
            background: #182234;
            border: 1px solid #283548;
            border-radius: 8px;
            padding: 6px 12px;
            display: flex;
            flex-direction: column;
        }}
        .kpi-chip .label {{
            font-size: 10px;
            font-weight: 600;
            color: #94a3b8;
            text-transform: uppercase;
        }}
        .kpi-chip .val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 14px;
            font-weight: 700;
            color: #f1f5f9;
        }}
        .kpi-chip .val.highlight {{
            color: var(--highlight);
        }}
        .boxes-container {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }}
        @media (max-width: 1300px) {{
            .boxes-container {{ grid-template-columns: 1fr; }}
        }}
        .benchmark-box {{
            background: #0d131f;
            border: 1px solid #1f2a3c;
            border-radius: 12px;
            padding: 16px;
            overflow: hidden;
        }}
        .box-oof {{ border-top: 4px solid var(--oof-color); }}
        .box-test {{ border-top: 4px solid var(--test-color); }}
        .box-header {{
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 14px;
        }}
        .box-badge {{
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 0.5px;
        }}
        .box-badge.oof {{ background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid #3b82f6; }}
        .box-badge.test {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; }}
        .box-title h3 {{
            font-size: 15px;
            font-weight: 700;
            color: #fff;
        }}
        .box-title .sub {{
            font-size: 11px;
            color: #94a3b8;
        }}
        .table-wrapper {{
            overflow-x: auto;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
        }}
        th {{
            background: #141c2b;
            color: #94a3b8;
            font-weight: 700;
            text-align: left;
            padding: 8px 9px;
            border-bottom: 1px solid #233045;
            white-space: nowrap;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.3px;
        }}
        td {{
            padding: 7px 9px;
            border-bottom: 1px solid #172133;
            color: #cbd5e1;
            white-space: nowrap;
        }}
        td.num {{
            font-family: 'JetBrains Mono', monospace;
            text-align: right;
            font-size: 11.5px;
        }}
        td.font-bold {{
            font-weight: 700;
            color: #fff;
        }}
        tr:hover td {{
            background: rgba(255, 255, 255, 0.03);
        }}
        tr.summary-row {{
            background: #151e2e;
            border-top: 1px solid #283850;
            font-weight: 700;
        }}
        tr.summary-row td {{
            color: #fff;
            border-bottom: 1px solid #283850;
        }}
        .badge {{
            display: inline-block;
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 10.5px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
        }}
        .badge.thresh {{
            background: #1e293b;
            color: #94a3b8;
            border: 1px solid #334155;
        }}
        .badge.calib {{
            background: rgba(56, 189, 248, 0.15);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }}
    </style>
</head>
<body>
    <header>
        <span class="header-badge">Experimental Diagnostics & Results</span>
        <h1>Multi-Backbone 2.5D Knee MRI Benchmark — 14 Grouped Evaluation Boxes</h1>
        <p class="subtitle">
            Rigorous side-by-side performance breakdown across 7 vision backbones evaluated under the identical Tissue-Windowed 2.5D AIP protocol.
            Each backbone is structured into two side-by-side boxes: <strong>5-Fold Out-of-Fold Cross-Validation (N=49)</strong> and <strong>Holdout Test 5-Fold Ensemble (N=9)</strong>.
        </p>
        <div class="nav-chips">
            {"".join([f'<a class="nav-chip" href="#{m.lower().replace("-", "").replace(" ", "")}">{m}</a>' for m in models])}
        </div>
    </header>

    <div class="main-container">
        {"".join(html_models)}
    </div>
</body>
</html>
"""

with open(OUT_DIR / "7bench_14_boxes.html", "w", encoding="utf-8") as f:
    f.write(full_html)
print("Saved 7bench_14_boxes.html")
