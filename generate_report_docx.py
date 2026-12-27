import os
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def style_table(table, col_widths=None, header_bg="1F497D", alt_bg="F2F4F7"):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Set borders
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="CCCCCC"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F497D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E0E0E0"/>'
        f'<w:insideV w:val="none"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)
    
    for row_idx, row in enumerate(table.rows):
        # Repeat header row on every page
        if row_idx == 0:
            trPr = row._tr.get_or_add_trPr()
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
            
        for col_idx, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=120, bottom=120, left=140, right=140)
            
            if row_idx == 0:
                set_cell_background(cell, header_bg)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        r.font.bold = True
                        r.font.color.rgb = RGBColor(255, 255, 255)
                        r.font.size = Pt(9.5)
                        r.font.name = "Calibri"
            else:
                if row_idx % 2 == 1:
                    set_cell_background(cell, "FFFFFF")
                else:
                    set_cell_background(cell, alt_bg)
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(9)
                        r.font.name = "Calibri"
                        
            if col_widths and col_idx < len(col_widths):
                cell.width = col_widths[col_idx]

def create_report_docx():
    doc = docx.Document()
    
    # Page setup - 0.8 inch margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)
        
    summary_dir = Path("rsna_data/summary")
    
    # Title
    title = doc.add_paragraph()
    title_run = title.add_run("RSNA Knee Abnormality Detection\nComprehensive Challenge Summary & Gold Cohort Report")
    title_run.font.size = Pt(22)
    title_run.font.bold = True
    title_run.font.color.rgb = RGBColor(31, 73, 125) # Dark Blue
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(4)
    
    # Subtitle
    sub = doc.add_paragraph()
    sub_run = sub.add_run("Executive Technical Reference, Global Dataset Profiling, and Gold Subset Analysis (Report 2)")
    sub_run.font.size = Pt(11)
    sub_run.font.italic = True
    sub_run.font.color.rgb = RGBColor(100, 100, 100)
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(18)
    
    def add_heading_1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(text)
        r.font.size = Pt(15)
        r.font.bold = True
        r.font.color.rgb = RGBColor(31, 73, 125)
        return p

    def add_heading_2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(43, 92, 143)
        return p

    def add_paragraph(text, bold_prefix=None, space_after=6):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            r_b = p.add_run(bold_prefix)
            r_b.font.bold = True
            r_b.font.size = Pt(10)
            r_b.font.name = "Calibri"
        r = p.add_run(text)
        r.font.size = Pt(10)
        r.font.name = "Calibri"
        return p

    def add_figure(img_name, fig_num, caption, width=Inches(5.8)):
        img_path = summary_dir / img_name
        if img_path.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(3)
            p_img.add_run().add_picture(str(img_path), width=width)
            
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_after = Pt(12)
            r_cap = p_cap.add_run(f"Figure {fig_num}: {caption}")
            r_cap.font.size = Pt(9)
            r_cap.font.bold = True
            r_cap.font.italic = True
            r_cap.font.color.rgb = RGBColor(80, 80, 80)

    # -------------------------------------------------------------
    # SECTION 1: COMPETITION DETAILS
    # -------------------------------------------------------------
    add_heading_1("1. Competition Overview & Problem Formulation")
    
    add_heading_2("1.1 Task and Objectives")
    add_paragraph("The objective of the RSNA Knee Abnormality Detection Challenge is to develop automated computer vision and multimodal algorithms that, given a complete knee Magnetic Resonance Imaging (MRI) examination (comprising multiple 3D DICOM series) and an associated original free-text radiology report, accurately predict the multi-label probability of 12 distinct knee abnormalities at the study level.")
    add_paragraph("The target abnormalities are non-mutually exclusive, meaning a single patient examination frequently presents with multiple co-occurring ligament tears, meniscal lesions, degenerative changes, and acute osseous injuries.")
    
    add_heading_2("1.2 Clinical Background & Motivation")
    add_paragraph("Knee trauma and osteoarthritis (OA) represent major public health challenges globally. Acute knee trauma accounts for 15% to 40% of all sports-related injuries, while knee osteoarthritis affects over 654 million individuals worldwide. MRI serves as the clinical gold standard for non-invasive evaluation of internal knee structures due to its superior soft-tissue contrast. However, expert musculoskeletal (MSK) subspecialist radiologists are scarce, leading to diagnostic delays, inter-observer variability, and potential misinterpretation. This competition represents the first RSNA challenge where imaging studies are natively paired with authentic radiology reports across multiple healthcare systems.")

    add_heading_2("1.3 Target Abnormalities & Clinical Definitions")
    add_paragraph("Table 1 summarizes the 12 target pathologies evaluated in this competition, categorized by anatomical structure and clinical presentation.")

    # Table 1
    p_t1 = doc.add_paragraph()
    r_t1 = p_t1.add_run("Table 1: Target Knee Pathology Classes & Clinical Definitions")
    r_t1.font.bold = True
    r_t1.font.size = Pt(9.5)
    r_t1.font.color.rgb = RGBColor(31, 73, 125)
    
    table1 = doc.add_table(rows=13, cols=3)
    t1_data = [
        ["Label Name", "Anatomical Structure", "Clinical Description & Pathological Findings"],
        ["ACL", "Cruciate Ligaments", "Anterior cruciate ligament tear (partial, full-thickness, or chronic disruption/graft failure)."],
        ["MCL", "Collateral Ligaments", "Medial collateral ligament sprain, partial tear, or complete rupture."],
        ["Medial Meniscus", "Menisci", "Medial meniscus tear (radial, horizontal, complex, bucket-handle, or root tear) / degeneration."],
        ["Lateral Meniscus", "Menisci", "Lateral meniscus tear, maceration, or degeneration."],
        ["Medial OA", "Articular Cartilage", "Medial tibiofemoral osteoarthritis, joint space narrowing, subchondral sclerosis, osteophytes."],
        ["Lateral OA", "Articular Cartilage", "Lateral tibiofemoral osteoarthritis, chondromalacia, and cartilage defect."],
        ["PF OA", "Patellofemoral Joint", "Patellofemoral osteoarthritis, trochlear dysplasia, and patellar cartilage wear."],
        ["Effusion", "Joint Cavity", "Pathological fluid accumulation within the intra-articular cavity or suprapatellar recess."],
        ["Synovitis", "Synovium", "Synovial thickening, active inflammation, pannus formation, or synovial proliferation."],
        ["Baker's", "Popliteal Fossa", "Baker's cyst (popliteal cyst / distended gastrocnemius-semimembranosus bursa)."],
        ["Contusion", "Bone Marrow", "Bone contusion, bone marrow edema pattern, trabecular microfracture, or bone bruise."],
        ["Fracture", "Cortical Bone", "Cortical bone fracture (patella, tibial plateau, femoral condyle, or avulsion injury)."]
    ]
    for r_i, row in enumerate(t1_data):
        for c_i, val in enumerate(row):
            table1.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table1, [Inches(1.5), Inches(1.6), Inches(3.7)])

    add_heading_2("1.4 Evaluation Metrics & Efficiency Track Formula")
    add_paragraph("The primary evaluation metric for the Main Leaderboard is the macro-averaged Area Under the Receiver Operating Characteristic Curve (Macro ROC-AUC) computed across all 12 target pathologies:")
    
    p_eq1 = doc.add_paragraph()
    p_eq1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_eq1 = p_eq1.add_run("Macro ROC-AUC = (1 / 12) * ∑ [AUC_i]  (for i = 1 to 12)")
    r_eq1.font.bold = True
    r_eq1.font.size = Pt(10.5)
    r_eq1.font.color.rgb = RGBColor(31, 73, 125)

    add_paragraph("For the Efficiency Track, models are evaluated on a combined trade-off between predictive accuracy and scoring runtime over the hidden test set (~1,300 studies, with a hard maximum runtime of 9 hours = 32,400 seconds). The objective is to MINIMIZE the Efficiency Score:")
    
    p_eq2 = doc.add_paragraph()
    p_eq2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_eq2 = p_eq2.add_run("Efficiency Score = [ Macro ROC-AUC / (Benchmark AUC - Max AUC) ] + [ RuntimeSeconds / 32,400 ]")
    r_eq2.font.bold = True
    r_eq2.font.size = Pt(10.5)
    r_eq2.font.color.rgb = RGBColor(180, 50, 50)

    # -------------------------------------------------------------
    # SECTION 2: GLOBAL DATASET ANATOMY & COMPARISON
    # -------------------------------------------------------------
    add_heading_1("2. Training Dataset Architecture & Gold Cohort Profiling")
    
    add_heading_2("2.1 Data Volume & Global Scale")
    add_paragraph("The complete training archive comprises 4,407 unique examinations across 24,371 series and approximately 819,640 DICOM slice files (569.76 GB). Exactly 58 studies (1.32%) possess expert human ground truth annotations. Table 2 details the comparative scale between the full training corpus and the gold-standard annotated subset.")

    # Table 2
    p_t2 = doc.add_paragraph()
    r_t2 = p_t2.add_run("Table 2: Dataset Scale & Global Comparison (Full Training Corpus vs. 58 Gold Studies)")
    r_t2.font.bold = True
    r_t2.font.size = Pt(9.5)
    r_t2.font.color.rgb = RGBColor(31, 73, 125)
    
    table2 = doc.add_table(rows=8, cols=4)
    t2_data = [
        ["Dataset Dimension", "Full Training Set", "Gold Human-Annotated Subset", "Gold Proportion (%)"],
        ["Total Studies (Patients proxy)", "4,407", "58", "1.32%"],
        ["Total Series (3D MRI Stacks)", "24,371", "336", "1.38%"],
        ["Estimated Total 2D Slices", "~819,640", "~10,315", "~1.26%"],
        ["Average Series per Study", "5.53 (median 5, range 3–14)", "5.79 (median 5, range 4–9)", "N/A"],
        ["Average Slices per Series", "34.2 (median 30, range 11–320)", "30.7 (median 30, range 11–136)", "N/A"],
        ["Free-Text Radiology Reports", "4,407 (100% available, 9 langs)", "58 (100% available)", "1.32%"],
        ["Ground-Truth Pathology Labels", "0 (NaN for 4,349 studies)", "12 labels × 58 = 696 binary tags", "100% Complete"]
    ]
    for r_i, row in enumerate(t2_data):
        for c_i, val in enumerate(row):
            table2.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table2, [Inches(2.2), Inches(2.1), Inches(1.8), Inches(1.1)])

    add_heading_2("2.2 Ground Truth Prevalence & Multi-Label Co-Occurrence")
    add_paragraph("Within the 58 gold ground-truth studies, positive findings are distributed across acute and chronic conditions. Effusion (60.3%), Synovitis (46.6%), and Medial Meniscus tears (44.8%) represent the most prevalent findings, whereas MCL tears (15.5%) and Lateral OA (19.0%) are the rarest.")

    # Table 3
    p_t3 = doc.add_paragraph()
    r_t3 = p_t3.add_run("Table 3: Pathology Label Prevalence in the 58 Gold Studies Subset")
    r_t3.font.bold = True
    r_t3.font.size = Pt(9.5)
    r_t3.font.color.rgb = RGBColor(31, 73, 125)
    
    table3 = doc.add_table(rows=13, cols=4)
    t3_data = [
        ["Pathology", "Positive Count (N)", "Gold Prevalence (%)", "Train Corpus Prevalence (assuming 58)"],
        ["ACL", "24", "41.4%", "0.54%"],
        ["MCL", "9", "15.5%", "0.20%"],
        ["Medial Meniscus", "26", "44.8%", "0.59%"],
        ["Lateral Meniscus", "23", "39.7%", "0.52%"],
        ["Medial OA", "15", "25.9%", "0.34%"],
        ["Lateral OA", "11", "19.0%", "0.25%"],
        ["PF OA", "21", "36.2%", "0.48%"],
        ["Effusion", "35", "60.3%", "0.79%"],
        ["Synovitis", "27", "46.6%", "0.61%"],
        ["Baker's", "12", "20.7%", "0.27%"],
        ["Contusion", "19", "32.8%", "0.43%"],
        ["Fracture", "18", "31.0%", "0.41%"]
    ]
    for r_i, row in enumerate(t3_data):
        for c_i, val in enumerate(row):
            table3.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table3, [Inches(2.0), Inches(1.5), Inches(1.8), Inches(1.9)])

    add_figure("label_prevalence.png", 1, "Prevalence of 12 Target Pathology Abnormalities across the 58 Gold Studies.")

    add_paragraph("Pathology findings demonstrate significant co-occurrence. Exactly 50 of the 58 gold studies (86.2%) contain 2 or more positive labels (maximum 9 positive findings in a single examination). Table 4 details the empirical co-occurrence matrix.")

    # Table 4
    p_t4 = doc.add_paragraph()
    r_t4 = p_t4.add_run("Table 4: Pathology Co-Occurrence Matrix (N=58 Gold Studies)")
    r_t4.font.bold = True
    r_t4.font.size = Pt(9.5)
    r_t4.font.color.rgb = RGBColor(31, 73, 125)
    
    table4 = doc.add_table(rows=13, cols=13)
    t4_data = [
        ["", "ACL", "MCL", "MM", "LM", "MOA", "LOA", "PFOA", "Eff", "Syn", "Bak", "Cnt", "Frx"],
        ["ACL", "24", "5", "13", "9", "3", "4", "5", "18", "10", "4", "13", "11"],
        ["MCL", "5", "9", "2", "4", "0", "1", "1", "5", "3", "0", "4", "4"],
        ["Med Men", "13", "2", "26", "12", "12", "5", "10", "19", "15", "9", "8", "9"],
        ["Lat Men", "9", "4", "12", "23", "11", "9", "10", "16", "13", "8", "5", "7"],
        ["Med OA", "3", "0", "12", "11", "15", "6", "10", "10", "10", "8", "1", "2"],
        ["Lat OA", "4", "1", "5", "9", "6", "11", "7", "9", "9", "6", "1", "2"],
        ["PF OA", "5", "1", "10", "10", "10", "7", "21", "14", "14", "7", "3", "4"],
        ["Effusion", "18", "5", "19", "16", "10", "9", "14", "35", "22", "8", "13", "13"],
        ["Synovitis", "10", "3", "15", "13", "10", "9", "14", "22", "27", "8", "10", "9"],
        ["Baker's", "4", "0", "9", "8", "8", "6", "7", "8", "8", "12", "3", "2"],
        ["Contusion", "13", "4", "8", "5", "1", "1", "3", "13", "10", "3", "19", "10"],
        ["Fracture", "11", "4", "9", "7", "2", "2", "4", "13", "9", "2", "10", "18"]
    ]
    for r_i, row in enumerate(t4_data):
        for c_i, val in enumerate(row):
            table4.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table4, [Inches(0.9)] + [Inches(0.52)]*12)

    add_figure("label_cooccurrence.png", 2, "Pathology Co-Occurrence Heatmap across 58 Gold Labeled Studies.")

    # Table 5
    p_t5 = doc.add_paragraph()
    r_t5 = p_t5.add_run("Table 5: Positive Labels per Study Frequency Distribution (N=58 Gold Studies)")
    r_t5.font.bold = True
    r_t5.font.size = Pt(9.5)
    r_t5.font.color.rgb = RGBColor(31, 73, 125)
    
    table5 = doc.add_table(rows=10, cols=3)
    t5_data = [
        ["Positive Labels Count per Study", "Gold Studies (N)", "Proportion (%)"],
        ["1 Positive Finding", "8", "13.8%"],
        ["2 Positive Findings", "7", "12.1%"],
        ["3 Positive Findings", "11", "19.0%"],
        ["4 Positive Findings", "7", "12.1%"],
        ["5 Positive Findings", "9", "15.5%"],
        ["6 Positive Findings", "7", "12.1%"],
        ["7 Positive Findings", "5", "8.6%"],
        ["8 Positive Findings", "1", "1.7%"],
        ["9 Positive Findings", "3", "5.2%"]
    ]
    for r_i, row in enumerate(t5_data):
        for c_i, val in enumerate(row):
            table5.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table5, [Inches(3.0), Inches(2.0), Inches(1.8)])

    add_figure("positive_labels_per_study.png", 3, "Frequency of Multi-Label Positive Pathology Counts per Study.")

    # -------------------------------------------------------------
    # SECTION 3: SERIES & IMAGING CHARACTERISTICS
    # -------------------------------------------------------------
    add_heading_1("3. Series, Plane & Sequence Acquisition Analysis")
    
    add_heading_2("3.1 Series Counts per Examination")
    add_paragraph("Examinations contain between 3 and 14 series (median 5). In the 58 gold studies, exactly 41.4% have 5 series, 20.7% have 6 series, and 13.8% have 4 series. All gold studies have between 4 and 9 series.")

    # Table 6
    p_t6 = doc.add_paragraph()
    r_t6 = p_t6.add_run("Table 6: Series Count per Study Distribution (Full Training Set vs. Gold Subset)")
    r_t6.font.bold = True
    r_t6.font.size = Pt(9.5)
    r_t6.font.color.rgb = RGBColor(31, 73, 125)
    
    table6 = doc.add_table(rows=9, cols=5)
    t6_data = [
        ["Series Count / Study", "Full Train (N)", "Train %", "Gold Subset (N)", "Gold %"],
        ["3 series", "85", "1.9%", "0", "0.0%"],
        ["4 series", "808", "18.3%", "8", "13.8%"],
        ["5 series", "1,720", "39.0%", "24", "41.4%"],
        ["6 series", "988", "22.4%", "12", "20.7%"],
        ["7 series", "465", "10.6%", "6", "10.3%"],
        ["8 series", "208", "4.7%", "2", "3.5%"],
        ["9 series", "88", "2.0%", "6", "10.3%"],
        ["10–14 series", "45", "1.0%", "0", "0.0%"]
    ]
    for r_i, row in enumerate(t6_data):
        for c_i, val in enumerate(row):
            table6.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table6, [Inches(1.8), Inches(1.4), Inches(1.1), Inches(1.4), Inches(1.1)])

    add_figure("series_per_study.png", 4, "Series per Study Frequency Histogram in Full Training Set.")
    add_figure("gold_series_per_study.png", 6, "Series per Study Frequency in the 58 Gold Human-Annotated Studies.")

    add_heading_2("3.2 Anatomical Plane & Fluid Sensitivity Collinearity")
    add_paragraph("Crucially, Fluid_Sensitive and Fat_Suppression are 100% collinear across all 24,371 series (every fluid-sensitive series has fat suppression enabled, and vice-versa). 100% of examinations in both train and gold subsets contain all three primary anatomical planes (Sagittal, Coronal, and Axial).")

    # Table 7
    p_t7 = doc.add_paragraph()
    r_t7 = p_t7.add_run("Table 7: Anatomical Plane & Acquisition Contrast Breakdown")
    r_t7.font.bold = True
    r_t7.font.size = Pt(9.5)
    r_t7.font.color.rgb = RGBColor(31, 73, 125)
    
    table7 = doc.add_table(rows=7, cols=5)
    t7_data = [
        ["Acquisition Feature", "Train Series (N)", "Train %", "Gold Series (N)", "Gold %"],
        ["Sagittal Plane", "9,864", "40.5%", "136", "40.5%"],
        ["Coronal Plane", "8,609", "35.3%", "119", "35.4%"],
        ["Axial Plane", "5,898", "24.2%", "81", "24.1%"],
        ["Fluid Sensitive = 1 (Fat Suppressed)", "14,010", "57.5%", "192", "57.1%"],
        ["Fluid Sensitive = 0 (T1-weighted)", "10,361", "42.5%", "144", "42.9%"],
        ["Sagittal + Fluid Sensitive", "5,992", "24.6%", "83", "24.7%"]
    ]
    for r_i, row in enumerate(t7_data):
        for c_i, val in enumerate(row):
            table7.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table7, [Inches(2.5), Inches(1.3), Inches(1.0), Inches(1.3), Inches(1.0)])

    add_figure("sequence_distributions.png", 5, "Acquisition Contrast and Anatomical Plane Distributions across Series.")

    add_heading_2("3.3 Slices per Series Distribution")
    add_paragraph("Slice counts average 34.2 slices per series (median 30). Sagittal and Axial sequences exhibit longer tails due to thin-slice high-resolution acquisitions.")

    # Table 8
    p_t8 = doc.add_paragraph()
    r_t8 = p_t8.add_run("Table 8: Slice Count Statistics by Anatomical Plane")
    r_t8.font.bold = True
    r_t8.font.size = Pt(9.5)
    r_t8.font.color.rgb = RGBColor(31, 73, 125)
    
    table8 = doc.add_table(rows=4, cols=6)
    t8_data = [
        ["Anatomical Plane", "Sampled Series (N)", "Mean Slices", "Median Slices", "Min Slices", "Max Slices"],
        ["Sagittal", "234", "35.5", "29", "11", "320"],
        ["Coronal", "198", "27.9", "30", "15", "48"],
        ["Axial", "143", "40.8", "32", "12", "200"]
    ]
    for r_i, row in enumerate(t8_data):
        for c_i, val in enumerate(row):
            table8.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table8, [Inches(1.8), Inches(1.3), Inches(1.1), Inches(1.1), Inches(1.0), Inches(1.0)])

    add_figure("slices_per_series.png", 7, "Slice Counts per Series Density Distribution across Anatomical Planes.")

    # -------------------------------------------------------------
    # SECTION 4: SERIES-LEVEL CLINICAL PLANE MAPPING (OPTION B)
    # -------------------------------------------------------------
    add_heading_1("4. Option B: Clinical Anatomical Plane Label Mapping")
    add_paragraph("To facilitate series-level multi-instance learning (MIL) and plane-specific feature extraction, study-level labels are attributed based on clinical radiologic plane specialization:")
    add_paragraph("• Sagittal Series (N=136): Evaluates ACL, Medial Meniscus, Lateral Meniscus, and Joint Effusion (max 4).")
    add_paragraph("• Coronal Series (N=119): Evaluates MCL, Medial OA, Lateral OA, and Cortical Fracture (max 4).")
    add_paragraph("• Axial Series (N=81): Evaluates Patellofemoral OA, Synovitis, Baker's Cyst, and Bone Contusion (max 4).")

    # Table 11
    p_t11 = doc.add_paragraph()
    r_t11 = p_t11.add_run("Table 11: Option B Series-Level Label Attribution across the 336 Gold Series")
    r_t11.font.bold = True
    r_t11.font.size = Pt(9.5)
    r_t11.font.color.rgb = RGBColor(31, 73, 125)
    
    table11 = doc.add_table(rows=6, cols=6)
    t11_data = [
        ["Mapped Positives / Series", "Sagittal (N=136)", "Coronal (N=119)", "Axial (N=81)", "Total Gold Series", "Proportion (%)"],
        ["0 Positive Labels", "26", "32", "18", "76", "22.6%"],
        ["1 Positive Label", "42", "45", "26", "113", "33.6%"],
        ["2 Positive Labels", "38", "29", "21", "88", "26.2%"],
        ["3 Positive Labels", "24", "10", "13", "47", "14.0%"],
        ["4 Positive Labels", "6", "3", "3", "12", "3.6%"]
    ]
    for r_i, row in enumerate(t11_data):
        for c_i, val in enumerate(row):
            table11.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table11, [Inches(2.3), Inches(1.1), Inches(1.1), Inches(1.0), Inches(1.3), Inches(1.0)])

    add_figure("gold_series_mapped_labels.png", 8, "Positive Labels per Series under Option B Clinical Plane Mapping (N=336 Gold Series).")

    # -------------------------------------------------------------
    # SECTION 5: RADIOLOGY REPORTS & MULTILINGUAL ANALYSIS
    # -------------------------------------------------------------
    add_heading_1("5. Radiology Reports & Multilingual Natural Language Processing")
    add_paragraph("Every study in the dataset (4,407 / 4,407 = 100%) includes an authentic free-text radiology report. Reports span 9 distinct natural languages, reflecting international clinical practice. English comprises 39.4% of reports, followed by Spanish (15.5%), Turkish (12.4%), and Croatian (9.2%).")

    # Table 9
    p_t9 = doc.add_paragraph()
    r_t9 = p_t9.add_run("Table 9: Multilingual Free-Text Report Distribution (Full Training Set)")
    r_t9.font.bold = True
    r_t9.font.size = Pt(9.5)
    r_t9.font.color.rgb = RGBColor(31, 73, 125)
    
    table9 = doc.add_table(rows=10, cols=3)
    t9_data = [
        ["Language (ISO Code)", "Report Count (N)", "Proportion (%)"],
        ["English (en)", "1,736", "39.4%"],
        ["Spanish (es)", "682", "15.5%"],
        ["Turkish (tr)", "546", "12.4%"],
        ["Croatian (hr)", "406", "9.2%"],
        ["Greek (el)", "321", "7.3%"],
        ["German (de)", "262", "5.9%"],
        ["Bulgarian (bg)", "220", "5.0%"],
        ["Dutch (nl)", "153", "3.5%"],
        ["French (fr)", "81", "1.8%"]
    ]
    for r_i, row in enumerate(t9_data):
        for c_i, val in enumerate(row):
            table9.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table9, [Inches(2.5), Inches(2.2), Inches(2.1)])

    add_figure("language_distribution.png", 9, "Distribution of Detected Languages across 4,407 Free-Text Reports.")
    add_figure("report_length_distribution.png", 10, "Report Character Length Distribution.")

    # -------------------------------------------------------------
    # SECTION 6: DICOM METADATA & TECHNICAL SPECS
    # -------------------------------------------------------------
    add_heading_1("6. DICOM Metadata Specifications & Transfer Syntaxes")
    add_paragraph("All DICOM files are filtered strictly to 86 allowlisted metadata elements. Transfer syntaxes include uncompressed Explicit VR Little Endian (1.2.840.10008.1.2.1), JPEG Lossless (1.2.840.10008.1.2.4.70), JPEG 2000 (1.2.840.10008.1.2.4.90), and Implicit VR Little Endian (1.2.840.10008.1.2). The pylibjpeg decoding backend is mandatory for robust pixel decompression.")

    # Table 10
    p_t10 = doc.add_paragraph()
    r_t10 = p_t10.add_run("Table 10: Summary Statistics of DICOM Attributes (Representative Sample)")
    r_t10.font.bold = True
    r_t10.font.size = Pt(9.5)
    r_t10.font.color.rgb = RGBColor(31, 73, 125)
    
    table10 = doc.add_table(rows=7, cols=6)
    t10_data = [
        ["Attribute Name", "Count", "Mean", "Std Dev", "Min", "Max"],
        ["Rows (Matrix Height)", "40", "520.0", "192.4", "320", "960"],
        ["Columns (Matrix Width)", "40", "520.0", "192.4", "320", "960"],
        ["Slice Thickness (mm)", "40", "3.09", "0.40", "2.50", "4.00"],
        ["Pixel Spacing X (mm)", "40", "0.355", "0.113", "0.184", "0.563"],
        ["Pixel Spacing Y (mm)", "40", "0.355", "0.113", "0.184", "0.563"],
        ["Bits Stored", "40", "12.5", "1.34", "12", "16"]
    ]
    for r_i, row in enumerate(t10_data):
        for c_i, val in enumerate(row):
            table10.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table10, [Inches(2.2), Inches(0.9), Inches(1.0), Inches(1.0), Inches(0.8), Inches(0.8)])

    # -------------------------------------------------------------
    # SECTION 7: TIMELINE & PRIZES
    # -------------------------------------------------------------
    add_heading_1("7. Competition Timeline & Prize Distribution")
    
    # Table 12
    p_t12 = doc.add_paragraph()
    r_t12 = p_t12.add_run("Table 12: Competition Operational Milestones")
    r_t12.font.bold = True
    r_t12.font.size = Pt(9.5)
    r_t12.font.color.rgb = RGBColor(31, 73, 125)
    
    table12 = doc.add_table(rows=5, cols=3)
    t12_data = [
        ["Milestone Phase", "Target Date", "Operational Significance"],
        ["Competition Launch", "July 30, 2026", "Public dataset release and baseline notebook availability."],
        ["Entry & Merger Deadline", "October 15, 2026", "Final date to accept rules and merge competition teams."],
        ["Final Submission Deadline", "October 22, 2026", "Final submission of notebook pipelines for private scoring."],
        ["Winners' Verification", "November 5, 2026", "Submission of reproducible code, model weights, and summary video."]
    ]
    for r_i, row in enumerate(t12_data):
        for c_i, val in enumerate(row):
            table12.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table12, [Inches(2.0), Inches(1.8), Inches(3.0)])

    # Table 13
    p_t13 = doc.add_paragraph()
    r_t13 = p_t13.add_run("Table 13: Prize Pool Structure ($77,000 Total)")
    r_t13.font.bold = True
    r_t13.font.size = Pt(9.5)
    r_t13.font.color.rgb = RGBColor(31, 73, 125)
    
    table13 = doc.add_table(rows=6, cols=3)
    t13_data = [
        ["Award Tier", "Main Leaderboard (Macro AUC)", "Efficiency Track (Combined Trade-off)"],
        ["1st Place", "$9,000", "$7,000"],
        ["2nd Place", "$7,000", "$6,000"],
        ["3rd Place", "$6,500", "$5,000"],
        ["4th – 5th Place", "$6,000 / $5,500", "—"],
        ["6th – 10th Place", "$5,000 each ($25,000 total)", "—"]
    ]
    for r_i, row in enumerate(t13_data):
        for c_i, val in enumerate(row):
            table13.rows[r_i].cells[c_i].paragraphs[0].text = val
    style_table(table13, [Inches(1.8), Inches(2.5), Inches(2.5)])

    # Save document
    out_docx_path = summary_dir / "report_2.docx"
    doc.save(str(out_docx_path))
    print(f"Successfully created: {out_docx_path.resolve()}")

if __name__ == "__main__":
    create_report_docx()
