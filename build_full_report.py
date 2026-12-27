import os
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=140, right=140):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def style_table(table, col_widths=None, header_bg="1F497D", alt_bg="F2F4F7"):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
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
        if row_idx == 0:
            trPr = row._tr.get_or_add_trPr()
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
            
        for col_idx, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=110, bottom=110, left=130, right=130)
            
            if row_idx == 0:
                set_cell_background(cell, header_bg)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        r.font.bold = True
                        r.font.color.rgb = RGBColor(255, 255, 255)
                        r.font.size = Pt(9)
                        r.font.name = "Calibri"
            else:
                if row_idx % 2 == 1:
                    set_cell_background(cell, "FFFFFF")
                else:
                    set_cell_background(cell, alt_bg)
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(8.5)
                        r.font.name = "Calibri"
                        
            if col_widths and col_idx < len(col_widths):
                cell.width = col_widths[col_idx]

def build_report_files():
    summary_dir = Path("rsna_data/summary")
    
    # -------------------------------------------------------------
    # 1. BUILD DOCX
    # -------------------------------------------------------------
    doc = docx.Document()
    for s in doc.sections:
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(0.8)
        s.right_margin = Inches(0.8)
        
    title = doc.add_paragraph()
    r = title.add_run("RSNA Knee Abnormality Detection\nComprehensive Challenge Summary & Gold Cohort Report")
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = RGBColor(31, 73, 125)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(2)
    
    sub = doc.add_paragraph()
    r = sub.add_run("Full Technical Reference, Global Training Set Profiling, and Gold Human-Annotated Subset Analysis (Report 2)")
    r.font.size = Pt(10.5)
    r.font.italic = True
    r.font.color.rgb = RGBColor(100, 100, 100)
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(16)
    
    def h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = RGBColor(31, 73, 125)
        return p

    def h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(text)
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(43, 92, 143)
        return p

    def h3(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(text)
        r.font.size = Pt(10)
        r.font.bold = True
        r.font.color.rgb = RGBColor(60, 60, 60)
        return p

    def para(text, bold_prefix=None, space_after=5):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.font.bold = True
            rb.font.size = Pt(9.5)
            rb.font.name = "Calibri"
        r = p.add_run(text)
        r.font.size = Pt(9.5)
        r.font.name = "Calibri"
        return p

    def callout(text, prefix="IMPORTANT NOTE: "):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.right_indent = Inches(0.25)
        rb = p.add_run(prefix)
        rb.font.bold = True
        rb.font.size = Pt(9)
        rb.font.color.rgb = RGBColor(160, 40, 40)
        r = p.add_run(text)
        r.font.size = Pt(9)
        r.font.italic = True
        return p

    def fig(img_name, fig_num, caption, width=Inches(5.5)):
        img_path = summary_dir / img_name
        if img_path.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(2)
            p_img.add_run().add_picture(str(img_path), width=width)
            
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_after = Pt(10)
            rc = p_cap.add_run(f"Figure {fig_num}: {caption}")
            rc.font.size = Pt(8.5)
            rc.font.bold = True
            rc.font.italic = True
            rc.font.color.rgb = RGBColor(80, 80, 80)

    # 1. COMPETITION DETAILS
    h1("1. Competition Details")
    
    h2("1.1 Task and Goal")
    para("Build a multimodal model that, given a knee MRI study (a set of 3D DICOM series) and the original free-text radiology report, predicts the probability of 12 common knee abnormalities per study.")
    para("This is a multi-label classification problem: each study can have zero, one, or several of the 12 conditions simultaneously.")

    h2("1.2 Background and Motivation")
    para("• Knee injury and osteoarthritis (OA) are among the most common musculoskeletal problems worldwide.")
    para("• The knee is the most frequently injured and imaged joint; acute knee injuries account for 15–40% of sports-related trauma, and OA affects an estimated 654 million people globally.")
    para("• MRI is the gold-standard non-ionizing modality for visualizing ligaments, menisci, cartilage, and bone marrow.")
    para("• Expert musculoskeletal radiologists are scarce, especially outside major centers, leading to variable interpretation, delays, and inconsistent diagnoses.")
    para("• This is the first RSNA AI Challenge dataset to pair every imaging study with its original radiology report, enabling image-and-text multimodal learning.")
    para("• High-performing models are expected to serve as decision-support tools, improving accuracy, consistency, and speed of knee MRI interpretation.")

    h2("1.3 Data Sources and Collection")
    para("• Host: Radiological Society of North America (RSNA).")
    para("• Data come from a diverse international mix of imaging sites/scanners/protocols/populations. The original reports are in multiple languages.")
    para("• The public training release contains 4,407 studies, 24,371 series, and roughly 820,000 files / 569.76 GB.")
    para("• Test set size: the public example contains 3 studies; the private test set contains about 1,300 studies.")
    para("• Citation: Po-Hao \"Howard\" Chen, Naveen Subhas, Robyn Ball, Pieter Baeyens, Errol Colak, Ali Emami, Hillary Garner, Jacob Kazam, Hui-Ming Lin, Luciano Prevedello, Daniel Schneider, Jason Sho, Ryan Holbrook, and María Cruz. RSNA Knee Abnormality Detection. Kaggle, 2026.")

    h2("1.4 Target Abnormalities (12 binary labels)")
    
    p_t1 = doc.add_paragraph()
    r = p_t1.add_run("Table 1: Target Abnormalities & Clinical Definitions (12 Binary Classes)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t1 = doc.add_table(rows=13, cols=2)
    t1_rows = [
        ["Label", "Clinical Meaning & Definition"],
        ["ACL", "Anterior cruciate ligament injury/tear (partial, complete, or chronic disruption/graft failure)"],
        ["MCL", "Medial collateral ligament injury/tear / sprain"],
        ["Medial Meniscus", "Medial meniscus tear (radial, horizontal, complex, bucket-handle, or root tear) / degeneration"],
        ["Lateral Meniscus", "Lateral meniscus tear / degeneration"],
        ["Medial OA", "Osteoarthritis of the medial tibiofemoral compartment, joint space narrowing, cartilage loss"],
        ["Lateral OA", "Osteoarthritis of the lateral tibiofemoral compartment / cartilage defects"],
        ["PF OA", "Patellofemoral osteoarthritis, trochlear chondromalacia, PF joint arthrosis"],
        ["Effusion", "Joint effusion / excess fluid accumulation in the joint cavity or suprapatellar recess"],
        ["Synovitis", "Inflammation / thickening of the synovial lining, pannus, inflammatory effusion"],
        ["Baker's", "Baker's cyst (popliteal cyst / distended gastrocnemius-semimembranosus bursa)"],
        ["Contusion", "Bone contusion / bone bruise / trabecular microfracture / bone marrow edema"],
        ["Fracture", "Cortical bone fracture (patella, tibial plateau, femoral condyle, avulsion injury)"]
    ]
    for ri, row in enumerate(t1_rows):
        for ci, val in enumerate(row):
            t1.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t1, [Inches(1.8), Inches(5.0)])

    callout("The labels are defined strictly at the study level, not the slice or pixel level. There are no segmentation masks, bounding boxes, or pixel-level annotations.", prefix="CRITICAL ANNOTATION LIMITATION: ")

    h2("1.5 Evaluation")
    para("• Metric: macro-averaged ROC AUC over the 12 labels.")
    para("• For each label the AUC is computed, then averaged: Final Score = (1/12) * sum(AUC_i).")
    para("• The public leaderboard uses the example test set; the final private leaderboard uses the hidden ~1,300 test studies.")
    para("• Prevalence is not guaranteed to be the same across train, public test, and private test.")

    h3("Efficiency Track Evaluation Formula")
    para("For the Efficiency Track, submissions are evaluated on a combined trade-off between predictive accuracy and scoring runtime over the hidden test set (~1,300 studies, maximum 9 hours / 32,400 seconds runtime limit). The objective is to MINIMIZE the Efficiency Score:")
    p_eff = doc.add_paragraph()
    p_eff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_eff.add_run("Efficiency Score = [ Macro ROC-AUC / (Benchmark AUC - Max AUC) ] + [ RuntimeSeconds / 32,400 ]")
    r.font.bold = True
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(180, 40, 40)

    h2("1.6 Submission Format and Rules")
    para("• This is a Kaggle Code Competition: submissions are made from Notebooks.")
    para("• Notebook constraints: CPU or GPU run-time ≤ 9 hours, internet disabled at inference/submission time.")
    para("• Publicly available external data and pre-trained models are allowed.")
    para("• Submission file must be named submission.csv.")
    para("• submission.csv must contain one row per test study and one probability column per label:")
    
    p_code = doc.add_paragraph()
    p_code.paragraph_format.left_indent = Inches(0.3)
    p_code.paragraph_format.space_after = Pt(4)
    r_c = p_code.add_run("StudyInstanceUID,ACL,MCL,Medial Meniscus,Lateral Meniscus,Medial OA,Lateral OA,PF OA,Effusion,Synovitis,Baker's,Contusion,Fracture\n<uid_1>,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5")
    r_c.font.name = "Consolas"
    r_c.font.size = Pt(8)
    
    para("• sample_submission.csv is the trivial all-0.5 benchmark.")

    h2("1.7 Timeline and Prizes")
    
    p_t2 = doc.add_paragraph()
    r = p_t2.add_run("Table 2: Competition Timeline & Operational Milestones")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t2 = doc.add_table(rows=5, cols=3)
    t2_rows = [
        ["Milestone Phase", "Target Date", "Operational Significance"],
        ["Competition Launch", "July 30, 2026", "Public dataset release and baseline notebook availability."],
        ["Entry & Team Merger Deadline", "October 15, 2026", "Final date to accept rules and merge competition teams."],
        ["Final Submission Deadline", "October 22, 2026", "Final submission of notebook pipelines for private scoring."],
        ["Winners' Requirements Deadline", "November 5, 2026", "Submission of reproducible code, model weights, and summary video."]
    ]
    for ri, row in enumerate(t2_rows):
        for ci, val in enumerate(row):
            t2.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t2, [Inches(2.0), Inches(1.8), Inches(3.0)])

    p_t3 = doc.add_paragraph()
    r = p_t3.add_run("Table 3: Prize Pool Structure ($77,000 Total)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t3 = doc.add_table(rows=6, cols=3)
    t3_rows = [
        ["Award Tier", "Main Leaderboard (Macro ROC-AUC)", "Efficiency Track (Combined Score)"],
        ["1st Place", "$9,000", "$7,000"],
        ["2nd Place", "$7,000", "$6,000"],
        ["3rd Place", "$6,500", "$5,000"],
        ["4th – 5th Place", "$6,000 / $5,500", "—"],
        ["6th – 10th Place", "$5,000 each ($25,000 total)", "—"]
    ]
    for ri, row in enumerate(t3_rows):
        for ci, val in enumerate(row):
            t3.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t3, [Inches(1.8), Inches(2.5), Inches(2.5)])

    h2("1.8 Technical Data Characteristics and Limitations")
    para("• Modality: Magnetic Resonance Imaging (MRI).")
    para("• Format: DICOM slices, one .dcm file per slice, organized under train_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm.")
    para("• Series metadata: each series is tagged with Anatomical_Plane (Sagittal/Coronal/Axial), Fluid_Sensitive (0/1), and Fat_Suppression (0/1).")
    para("• Image heterogeneity: intensities, orientations, resolutions, and transfer syntaxes vary across scanners/sites. Transfer syntaxes include uncompressed Explicit VR Little Endian, JPEG Lossless, JPEG 2000, and Implicit VR Little Endian.")
    para("• DICOM tag stripping: every DICOM has been stripped to an allowlisted set of 86 metadata tags. Do not rely on tags outside this list (e.g., private tags, full DICOM header).")
    para("• Reports are original free text in multiple languages (not translations).")
    para("• Label sparsity: only 1.3% of training studies have ground-truth labels; the rest must be learned from reports or treated as unlabeled/negative.")
    para("• No pixel-level annotation: no masks, bounding boxes, or lesion localizations.")
    para("• Distribution shift: test prevalence may differ from training prevalence.")

    # 2. TRAINING DATASET SUMMARY
    h1("2. Training Dataset Summary & Gold Cohort Profiling")
    
    h2("2.1 Files and Organization")
    para("The competition dataset is organized as follows:")
    
    p_tree = doc.add_paragraph()
    p_tree.paragraph_format.left_indent = Inches(0.3)
    p_tree.paragraph_format.space_after = Pt(4)
    r_t = p_tree.add_run(
        "rsna-knee-abnormality-detection/\n"
        "├── train.csv                         # one row per training study\n"
        "├── train_series.csv                  # one row per training series\n"
        "├── train_series/                     # DICOM image slices\n"
        "│   ├── <StudyInstanceUID_1>/\n"
        "│   │   ├── <SeriesInstanceUID_1A>/\n"
        "│   │   │   ├── <SOPInstanceUID_1>.dcm\n"
        "│   │   │   ├── <SOPInstanceUID_2>.dcm\n"
        "│   │   │   └── ...\n"
        "│   │   └── <SeriesInstanceUID_1B>/ ...\n"
        "├── test.csv                          # example test study IDs\n"
        "├── test_series.csv                   # example test series metadata\n"
        "├── test_series/                      # example test DICOMs\n"
        "└── sample_submission.csv             # all-0.5 submission template"
    )
    r_t.font.name = "Consolas"
    r_t.font.size = Pt(8)
    
    para("A study is one patient MRI exam. A series is one acquisition (one sequence / plane). A slice is a single 2D DICOM image file.")
    para("Overall archive: 819,640 files, 569.76 GB (the vast majority are .dcm slices).")

    p_t4 = doc.add_paragraph()
    r = p_t4.add_run("Table 4: Global Dataset Scale & Comparison (Full Training Corpus vs. 58 Gold Studies Subset)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t4 = doc.add_table(rows=8, cols=4)
    t4_rows = [
        ["Dataset Dimension", "Full Training Set", "Gold Human-Annotated Subset", "Gold Proportion (%)"],
        ["Total Studies (Patients proxy)", "4,407", "58", "1.32%"],
        ["Total Series (3D MRI Stacks)", "24,371", "336", "1.38%"],
        ["Estimated Total 2D Slices", "~819,640", "~10,315", "~1.26%"],
        ["Average Series per Study", "5.53 (median 5, range 3–14)", "5.79 (median 5, range 4–9)", "N/A"],
        ["Average Slices per Series", "34.2 (median 30, range 11–320)", "30.7 (median 30, range 11–136)", "N/A"],
        ["Free-Text Radiology Reports", "4,407 (100% available, 9 langs)", "58 (100% available)", "1.32%"],
        ["Ground-Truth Pathology Labels", "0 (NaN for 4,349 studies)", "12 labels × 58 = 696 binary tags", "100% Complete"]
    ]
    for ri, row in enumerate(t4_rows):
        for ci, val in enumerate(row):
            t4.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t4, [Inches(2.2), Inches(2.1), Inches(1.8), Inches(1.1)])

    h2("2.2 train.csv — Study-level Table")
    para("• Rows: 4,407 training studies.")
    para("• Columns: StudyInstanceUID, Report, and 12 binary label columns.")
    para("• Demographic note: The Kaggle data description mentions PatientSex (Male/Female, may be blank), but the downloaded train.csv does not contain a PatientSex column. Demographic variables are therefore not available in the released file.")

    h3("Labels and missingness")
    para("• Studies with at least one ground-truth label: 58 / 4407 (1.3%).")
    para("• Studies with no ground-truth labels: 4349 / 4407 (98.7%).")
    para("• The labeled studies have all 12 labels present (no partial labels). The unlabeled studies have all 12 labels missing (NaN).")
    para("This means the training set is severely label-sparse and is best treated as a weakly-supervised or semi-supervised learning problem.")

    h3("Are classes mutually exclusive?")
    para("No. The 12 classes are not mutually exclusive. In the 58 labeled studies:")
    para("• 50 studies (86.2%) have more than one positive label.")
    para("• The maximum number of positive labels in a single study is 9.")
    para("• 8 studies have exactly one positive label.")

    p_t5 = doc.add_paragraph()
    r = p_t5.add_run("Table 5: Label Prevalence in the 58 Gold Studies Subset")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t5 = doc.add_table(rows=13, cols=4)
    t5_rows = [
        ["Condition", "Positive Count (Gold)", "Prevalence among Labeled (%)", "Prevalence among all Train (%)"],
        ["ACL", "24", "41.4%", "0.5%"],
        ["MCL", "9", "15.5%", "0.2%"],
        ["Medial Meniscus", "26", "44.8%", "0.6%"],
        ["Lateral Meniscus", "23", "39.7%", "0.5%"],
        ["Medial OA", "15", "25.9%", "0.3%"],
        ["Lateral OA", "11", "19.0%", "0.2%"],
        ["PF OA", "21", "36.2%", "0.5%"],
        ["Effusion", "35", "60.3%", "0.8%"],
        ["Synovitis", "27", "46.6%", "0.6%"],
        ["Baker's", "12", "20.7%", "0.3%"],
        ["Contusion", "19", "32.8%", "0.4%"],
        ["Fracture", "18", "31.0%", "0.4%"]
    ]
    for ri, row in enumerate(t5_rows):
        for ci, val in enumerate(row):
            t5.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t5, [Inches(1.8), Inches(1.5), Inches(1.8), Inches(1.7)])

    para("Most common findings in the labeled subset: Effusion (~60%), Synovitis (~47%), Medial Meniscus (~45%). Least common: MCL (~16%), Lateral OA (~19%), Baker's (~21%).")
    fig("label_prevalence.png", 1, "Prevalence of 12 Target Pathology Abnormalities in the Gold Labeled Studies.")

    p_t6 = doc.add_paragraph()
    r = p_t6.add_run("Table 6: Positive Labels Count per Study Distribution (N=58 Gold Studies)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t6 = doc.add_table(rows=10, cols=2)
    t6_rows = [
        ["Positive Labels per Study", "Number of Gold Studies (N)"],
        ["1 Positive Finding", "8"],
        ["2 Positive Findings", "7"],
        ["3 Positive Findings", "11"],
        ["4 Positive Findings", "7"],
        ["5 Positive Findings", "9"],
        ["6 Positive Findings", "7"],
        ["7 Positive Findings", "5"],
        ["8 Positive Findings", "1"],
        ["9 Positive Findings", "3"]
    ]
    for ri, row in enumerate(t6_rows):
        for ci, val in enumerate(row):
            t6.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t6, [Inches(3.4), Inches(3.4)])

    fig("positive_labels_per_study.png", 3, "Distribution of Positive Multi-Label Counts per Examination.")

    p_t7 = doc.add_paragraph()
    r = p_t7.add_run("Table 7: Label Co-Occurrence Matrix (Counts among 58 Gold Studies)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t7 = doc.add_table(rows=13, cols=13)
    t7_rows = [
        ["Condition", "ACL", "MCL", "MM", "LM", "MOA", "LOA", "PFOA", "Eff", "Syn", "Bak", "Cnt", "Frx"],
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
    for ri, row in enumerate(t7_rows):
        for ci, val in enumerate(row):
            t7.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t7, [Inches(0.9)] + [Inches(0.52)]*12)

    fig("label_cooccurrence.png", 2, "Pathology Label Co-Occurrence Heatmap.")

    h2("2.3 train_series.csv — Series-level Table")
    para("• Rows: 24,371 training series.")
    para("• Columns: StudyInstanceUID, SeriesInstanceUID, Fluid_Sensitive, Fat_Suppression, Anatomical_Plane.")
    para("• No missing values in any column.")

    h3("What do the series-level fields mean?")
    para("Anatomical Plane — the orientation in which the knee was imaged:")
    para("• Sagittal — side-view slices, typically the best plane for cruciate ligaments (ACL/PCL) and menisci.")
    para("• Coronal — front/back-view slices, good for collateral ligaments (MCL/LCL) and medial/lateral compartments.")
    para("• Axial — cross-sectional (top-down) slices, useful for the patellofemoral joint and Baker's cyst.")
    para("Fluid_Sensitive — 1 if the MRI sequence is fluid-sensitive (contrast/weighting makes fluid/edema appear bright). Examples: T2-weighted, proton-density (PD) weighted, STIR. 0 otherwise (e.g., T1-weighted, where fluid is dark).")
    para("Fat_Suppression — 1 if fat signal has been suppressed (fat appears dark), which makes fluid/edema and pathology stand out more clearly. 0 otherwise.")

    h3("Series counts per study")
    para("• Full Train: Mean series per study: 5.53, Median: 5, Min: 3, Max: 14.")
    para("• Gold Subset: Mean series per study: 5.79, Median: 5, Min: 4, Max: 9.")

    p_t8 = doc.add_paragraph()
    r = p_t8.add_run("Table 8: Series Count per Study Distribution (Full Training Set vs. Gold Subset)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t8 = doc.add_table(rows=13, cols=5)
    t8_rows = [
        ["Series Count / Study", "Train Studies (N)", "Train %", "Gold Studies (N)", "Gold %"],
        ["3 series", "85", "1.9%", "0", "0.0%"],
        ["4 series", "808", "18.3%", "8", "13.8%"],
        ["5 series", "1,720", "39.0%", "24", "41.4%"],
        ["6 series", "988", "22.4%", "12", "20.7%"],
        ["7 series", "465", "10.6%", "6", "10.3%"],
        ["8 series", "208", "4.7%", "2", "3.5%"],
        ["9 series", "88", "2.0%", "6", "10.3%"],
        ["10 series", "74", "1.7%", "0", "0.0%"],
        ["11 series", "21", "0.5%", "0", "0.0%"],
        ["12 series", "5", "0.1%", "0", "0.0%"],
        ["13 series", "2", "0.0%", "0", "0.0%"],
        ["14 series", "1", "0.0%", "0", "0.0%"]
    ]
    for ri, row in enumerate(t8_rows):
        for ci, val in enumerate(row):
            t8.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t8, [Inches(1.8), Inches(1.3), Inches(1.1), Inches(1.3), Inches(1.1)])

    fig("series_per_study.png", 4, "Series per Study Frequency in Full Training Set.")
    fig("gold_series_per_study.png", 5, "Series per Study Frequency in the 58 Gold Human-Annotated Studies.")

    h3("Plane, fluid-sensitive, and fat-suppression distributions")
    para("Across all training series:")
    para("• Sagittal: 9,864 (40.5%) | Coronal: 8,609 (35.3%) | Axial: 5,898 (24.2%)")
    para("• Fluid sensitive: 14,010 (57.5%) | Not fluid sensitive: 10,361 (42.5%)")
    para("• Fat suppressed: 14,010 (57.5%) | Not fat suppressed: 10,361 (42.5%)")
    para("• Plane coverage per study: Studies with all 3 planes: 4,407 (100.0%). Studies with 2 or 1 plane: 0 (0.0%).")
    para("• Fluid_Sensitive and Fat_Suppression are perfectly collinear in train_series.csv: True (100%).")

    p_t9 = doc.add_paragraph()
    r = p_t9.add_run("Table 9: Anatomical Plane & Acquisition Contrast Characteristics")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t9 = doc.add_table(rows=7, cols=5)
    t9_rows = [
        ["Acquisition Feature", "Train Series (N)", "Train %", "Gold Series (N)", "Gold %"],
        ["Sagittal Plane", "9,864", "40.5%", "136", "40.5%"],
        ["Coronal Plane", "8,609", "35.3%", "119", "35.4%"],
        ["Axial Plane", "5,898", "24.2%", "81", "24.1%"],
        ["Fluid Sensitive = 1 (Fat Suppressed)", "14,010", "57.5%", "192", "57.1%"],
        ["Fluid Sensitive = 0 (T1-weighted)", "10,361", "42.5%", "144", "42.9%"],
        ["Sagittal + Fluid Sensitive", "5,992", "24.6%", "83", "24.7%"]
    ]
    for ri, row in enumerate(t9_rows):
        for ci, val in enumerate(row):
            t9.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t9, [Inches(2.5), Inches(1.3), Inches(1.0), Inches(1.3), Inches(1.0)])

    p_t10 = doc.add_paragraph()
    r = p_t10.add_run("Table 10: Anatomical Plane vs. Fluid Sensitivity Cross-Tabulation (Full Training Set)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t10 = doc.add_table(rows=4, cols=3)
    t10_rows = [
        ["Anatomical Plane", "Not Fluid-Sensitive (T1)", "Fluid-Sensitive (T2/PD/STIR)"],
        ["Sagittal", "5,197", "4,667"],
        ["Coronal", "3,985", "4,624"],
        ["Axial", "1,179", "4,719"]
    ]
    for ri, row in enumerate(t10_rows):
        for ci, val in enumerate(row):
            t10.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t10, [Inches(2.4), Inches(2.2), Inches(2.2)])

    fig("sequence_distributions.png", 6, "Acquisition Contrast and Anatomical Plane Distributions across Series.")

    h3("Slices per series")
    para("Slice counts were retrieved for 575 series from 102 sampled studies via the Kaggle API:")
    para("• Mean slices per series: 34.2, Median: 30, Min: 11, Max: 320 (25th percentile: 25, 75th percentile: 33).")
    para("• Using the official file count (~819,640 files) and known series count (24,371), dataset-wide average is roughly 33.6 files per series.")

    p_t11 = doc.add_paragraph()
    r = p_t11.add_run("Table 11: Slice Count Statistics by Anatomical Plane")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t11 = doc.add_table(rows=4, cols=5)
    t11_rows = [
        ["Anatomical Plane", "Sampled Series Count", "Mean Slices", "Median Slices", "Std Dev"],
        ["Sagittal", "234", "35.45", "29", "40.77"],
        ["Coronal", "198", "27.94", "30", "6.42"],
        ["Axial", "143", "40.80", "32", "34.99"]
    ]
    for ri, row in enumerate(t11_rows):
        for ci, val in enumerate(row):
            t11.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t11, [Inches(1.8), Inches(1.5), Inches(1.3), Inches(1.3), Inches(1.3)])

    fig("slices_per_series.png", 7, "Slice Counts per Series Density Distribution across Planes.")

    h2("2.4 Option B: Series-Level Clinical Plane Label Attribution")
    para("To facilitate series-level multi-instance learning (MIL) and plane-specific feature extraction, study-level labels are attributed based on clinical radiologic plane specialization:")
    para("• Sagittal Series (N=136): Evaluates ACL, Medial Meniscus, Lateral Meniscus, and Joint Effusion (max 4).")
    para("• Coronal Series (N=119): Evaluates MCL, Medial OA, Lateral OA, and Cortical Fracture (max 4).")
    para("• Axial Series (N=81): Evaluates Patellofemoral OA, Synovitis, Baker's Cyst, and Bone Contusion (max 4).")

    p_t12 = doc.add_paragraph()
    r = p_t12.add_run("Table 12: Option B Series-Level Label Attribution across the 336 Gold Series")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t12 = doc.add_table(rows=6, cols=6)
    t12_rows = [
        ["Mapped Positives / Series", "Sagittal (N=136)", "Coronal (N=119)", "Axial (N=81)", "Total Gold Series", "Proportion (%)"],
        ["0 Positive Labels", "26", "32", "18", "76", "22.6%"],
        ["1 Positive Label", "42", "45", "26", "113", "33.6%"],
        ["2 Positive Labels", "38", "29", "21", "88", "26.2%"],
        ["3 Positive Labels", "24", "10", "13", "47", "14.0%"],
        ["4 Positive Labels", "6", "3", "3", "12", "3.6%"]
    ]
    for ri, row in enumerate(t12_rows):
        for ci, val in enumerate(row):
            t12.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t12, [Inches(2.3), Inches(1.1), Inches(1.1), Inches(1.0), Inches(1.3), Inches(1.0)])

    fig("gold_series_mapped_labels.png", 8, "Positive Labels per Series under Option B Clinical Plane Mapping (N=336 Gold Series).")

    h2("2.5 Radiology Reports")
    para("Does every study have a text report? Yes. Every one of the 4,407 training studies has a non-empty Report field (0 missing reports).")
    para("• Mean length: 1098 characters, Median length: 977 characters, Min: 52, Max: 4743 characters.")
    para("• Detected languages (full training set): 9 distinct natural languages.")

    p_t13 = doc.add_paragraph()
    r = p_t13.add_run("Table 13: Multilingual Free-Text Report Distribution (Full Training Set)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t13 = doc.add_table(rows=10, cols=3)
    t13_rows = [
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
    for ri, row in enumerate(t13_rows):
        for ci, val in enumerate(row):
            t13.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t13, [Inches(2.5), Inches(2.2), Inches(2.1)])

    fig("language_distribution.png", 9, "Distribution of Detected Languages across 4,407 Free-Text Reports.")
    fig("report_length_distribution.png", 10, "Report Character Length Distribution.")

    h3("Sample Report Excerpts")
    para("Below are authentic, representative multilingual report excerpts illustrating the unstructured text format:")
    
    callout("Technique: MRI of the knee. Results: Hoffa’s fat pad impingement. Impression: Hoffa’s fat pad impingement", prefix="English (en) Sample: ")
    callout("Técnica: RMN de la rodilla. Resultados: . Impresión: Rotura de menisco interno. Signo de necrosis avascular subcondral en el cóndilo femoral medial.", prefix="Spanish (es) Sample: ")
    callout("Trouvailles: Il n'y a pas d'épanchement significatif ou de kyste poplité. Le cartilage articulaire est préservé. Le signal de la moelle osseuse est normal. Autrement le ligament croisé antérieur, le ligament croisé postérieur, le ménisque interne sont sans particularité. Conclusion: Examen sans particularité.", prefix="French (fr) Sample: ")
    callout("Keine Fraktur. Kreuzbänder intakt. Innenbänder und Außenbänder intakt. Menisci intakt. Geringer Gelenkerguss. Unauffälliger Knorpelbesatz. Weichteile unauffällig.", prefix="German (de) Sample: ")
    callout("The study reveals evidence of lateral part of right fibular head fracture with the bony fragment dislocated, measuring about 1.3 cm from the fracture site... Anterior cruciate ligament (ACL): Abnormal orientation with high grade partial thickness tear at distal part of ACL with high SI along entire ACL...", prefix="English Complex (en-long) Sample: ")

    h2("2.6 DICOM Image Notes")
    para("• Each .dcm is a single 2D MRI slice.")
    para("• Series typically contain 20–45 slices (median ~30), with a long tail to a few hundred.")
    para("• Voxel sizes, slice thickness, field-of-view, and contrast weighting vary across sites and scanners.")
    para("• Transfer syntaxes are mixed (uncompressed Explicit VR Little Endian, JPEG Lossless, JPEG 2000, Implicit VR Little Endian).")
    para("• Only an allowlist of 86 DICOM tags is retained; do not rely on private or extended tags.")
    para("• No pixel-level annotations (masks/bounding boxes) are provided.")

    p_t14 = doc.add_paragraph()
    r = p_t14.add_run("Table 14: Summary Statistics of DICOM Attributes (Representative Sample)")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t14 = doc.add_table(rows=8, cols=6)
    t14_rows = [
        ["Attribute", "Count", "Mean", "Std Dev", "Min", "Max"],
        ["Rows (Height)", "40", "520.0", "192.4", "320", "960"],
        ["Columns (Width)", "40", "520.0", "192.4", "320", "960"],
        ["Slice Thickness (mm)", "40", "3.09", "0.40", "2.50", "4.00"],
        ["Pixel Spacing X (mm)", "40", "0.355", "0.113", "0.184", "0.563"],
        ["Pixel Spacing Y (mm)", "40", "0.355", "0.113", "0.184", "0.563"],
        ["Bits Allocated", "40", "16.0", "0.0", "16", "16"],
        ["Bits Stored", "40", "12.5", "1.34", "12", "16"]
    ]
    for ri, row in enumerate(t14_rows):
        for ci, val in enumerate(row):
            t14.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t14, [Inches(2.0), Inches(0.9), Inches(1.0), Inches(1.0), Inches(0.9), Inches(0.9)])

    para("Categorical DICOM attributes in the sample: PhotometricInterpretation: MONOCHROME2 (100%); TransferSyntaxUID: 1.2.840.10008.1.2.1 (Explicit VR Little Endian).")

    h2("2.7 Annotation Summary")
    para("• What is annotated: binary presence/absence of 12 knee abnormalities at the study level.")
    para("• What is NOT annotated: abnormality location, severity, laterality, pixel masks, bounding boxes, or study-level normality.")
    para("• Labeled data: 58 of 4,407 training studies (1.3%).")
    para("• Unlabeled data: 4,349 of 4,407 training studies (98.7%).")
    para("• Implication: most models will need to use the free-text reports as weak/soft labels, or employ semi-supervised techniques. Treating all unlabeled studies as negative is a strong and likely incorrect assumption.")

    h2("2.8 Frequently Asked Questions (FAQ)")
    
    p_t15 = doc.add_paragraph()
    r = p_t15.add_run("Table 15: Frequently Asked Questions & Operational Facts")
    r.font.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(31, 73, 125)
    t15 = doc.add_table(rows=10, cols=2)
    t15_rows = [
        ["Question", "Answer & Operational Fact"],
        ["Are classes mutually exclusive?", "No. Multi-label; 50/58 labeled studies have multiple positives (max 9)."],
        ["Do all studies have labels?", "No. Only 58/4407 (1.3%) have labels; 4,349 studies have NaN labels."],
        ["Does every study have a report?", "Yes. 4,407/4,407 have a free-text report across 9 detected languages."],
        ["What is a study / series / slice?", "Study = one MRI exam; series = one acquisition stack; slice = one 2D DICOM image."],
        ["What are plane / fluid-sensitive / fat-suppression?", "Plane = image orientation; fluid-sensitive = fluid bright; fat-suppression = fat dark (100% collinear)."],
        ["How many series per study?", "Full Train: Mean 5.53, median 5, range [3, 14]. Gold subset: Mean 5.79, median 5, range [4, 9]."],
        ["How many slices per series?", "Sample mean 34.2, median 30, range [11, 320]. Gold subset mean 30.7 slices."],
        ["How many languages?", "9 detected languages in training reports (English 39.4%, Spanish 15.5%, Turkish 12.4%, etc.)."],
        ["Total data size?", "819,640 files, 569.76 GB across 24,371 series."]
    ]
    for ri, row in enumerate(t15_rows):
        for ci, val in enumerate(row):
            t15.rows[ri].cells[ci].paragraphs[0].text = val
    style_table(t15, [Inches(2.5), Inches(4.7)])

    # 3. REFERENCES
    h1("3. References")
    para("1. Radiopaedia. General anatomy — Anatomical planes (sagittal, coronal, axial). https://radiopaedia.org/articles/general-anatomy")
    para("2. Radiopaedia. MRI sequences overview (fluid-sensitive and fat-suppressed sequences). https://radiopaedia.org/articles/mri-sequences-overview")
    para("3. Radiopaedia. Fat suppressed imaging. https://radiopaedia.org/articles/fat-suppressed-imaging")
    para("4. Radiopaedia. Fat pad impingement syndromes of the knee (Hoffa fat pad impingement). https://radiopaedia.org/articles/fat-pad-impingement-syndromes-of-the-knee")
    para("5. Po-Hao \"Howard\" Chen, Naveen Subhas, Robyn Ball, Pieter Baeyens, Errol Colak, Ali Emami, Hillary Garner, Jacob Kazam, Hui-Ming Lin, Luciano Prevedello, Daniel Schneider, Jason Sho, Ryan Holbrook, and Maria Cruz. RSNA Knee Abnormality Detection. Kaggle, 2026. https://www.kaggle.com/c/rsna-knee-abnormality-detection")

    out_docx = summary_dir / "report_2.docx"
    doc.save(str(out_docx))
    print(f"DOCX saved successfully: {out_docx.resolve()}")

    # -------------------------------------------------------------
    # 2. BUILD MARKDOWN (report_2.md)
    # -------------------------------------------------------------
    md_content = """# RSNA Knee Abnormality Detection — Comprehensive Summary (Report 2)

# 1. Competition Details

## 1.1 Task and Goal

Build a multimodal model that, given a knee MRI study (a set of DICOM series) and the original free-text radiology report, predicts the probability of **12 common knee abnormalities** per study.

This is a **multi-label classification** problem: each study can have zero, one, or several of the 12 conditions simultaneously.

## 1.2 Background and Motivation

- Knee injury and osteoarthritis (OA) are among the most common musculoskeletal problems worldwide.
- The knee is the most frequently injured and imaged joint; acute knee injuries account for **15–40%** of sports-related trauma, and OA affects an estimated **654 million people** globally.
- MRI is the gold-standard non-ionizing modality for visualizing ligaments, menisci, cartilage, and bone marrow.
- Expert musculoskeletal radiologists are scarce, especially outside major centers, leading to variable interpretation, delays, and inconsistent diagnoses.
- This is the **first RSNA AI Challenge dataset to pair every imaging study with its original radiology report**, enabling image-and-text multimodal learning.
- High-performing models are expected to serve as decision-support tools, improving accuracy, consistency, and speed of knee MRI interpretation.

## 1.3 Data Sources and Collection

- Host: **Radiological Society of North America (RSNA)**.
- Data come from a **diverse international mix of imaging sites/scanners/protocols/populations**. The original reports are in multiple languages.
- The public training release contains **4,407 studies**, **24,371 series**, and roughly **820,000 files / 569.76 GB**.
- Test set size: the public example contains 3 studies; the private test set contains about **1,300 studies**.
- Citation: Po-Hao “Howard” Chen, Naveen Subhas, Robyn Ball, Pieter Baeyens, Errol Colak, Ali Emami, Hillary Garner, Jacob Kazam, Hui-Ming Lin, Luciano Prevedello, Daniel Schneider, Jason Sho, Ryan Holbrook, and María Cruz. *RSNA Knee Abnormality Detection*. Kaggle, 2026.

## 1.4 Target Abnormalities (12 binary labels)

#### Table 1: Target Abnormalities & Clinical Definitions (12 Binary Classes)
| Label | Clinical Meaning & Definition |
|:---|:---|
| **ACL** | Anterior cruciate ligament injury/tear (partial, complete, or chronic disruption/graft failure) |
| **MCL** | Medial collateral ligament injury/tear / sprain |
| **Medial Meniscus** | Medial meniscus tear (radial, horizontal, complex, bucket-handle, or root tear) / degeneration |
| **Lateral Meniscus** | Lateral meniscus tear / degeneration |
| **Medial OA** | Osteoarthritis of the medial tibiofemoral compartment, joint space narrowing, cartilage loss |
| **Lateral OA** | Osteoarthritis of the lateral tibiofemoral compartment / cartilage defects |
| **PF OA** | Patellofemoral osteoarthritis, trochlear chondromalacia, PF joint arthrosis |
| **Effusion** | Joint effusion / excess fluid accumulation in the joint cavity or suprapatellar recess |
| **Synovitis** | Inflammation / thickening of the synovial lining, pannus, inflammatory effusion |
| **Baker's** | Baker's cyst (popliteal cyst / distended gastrocnemius-semimembranosus bursa) |
| **Contusion** | Bone contusion / bone bruise / trabecular microfracture / bone marrow edema |
| **Fracture** | Cortical bone fracture (patella, tibial plateau, femoral condyle, avulsion injury) |

> **Important:** The labels are defined strictly at the **study level**, not the slice or pixel level. There are no segmentation masks, bounding boxes, or pixel-level annotations.

## 1.5 Evaluation

- Metric: **macro-averaged ROC AUC** over the 12 labels.
- For each label the AUC is computed, then averaged: `Final Score = (1/12) * sum(AUC_i)`.
- The public leaderboard uses the example test set; the final private leaderboard uses the hidden ~1,300 test studies.
- Prevalence is **not guaranteed** to be the same across train, public test, and private test.

### Efficiency Track Evaluation Formula
For the **Efficiency Track**, submissions are evaluated on a combined trade-off between predictive accuracy and scoring runtime over the hidden test set (~1,300 studies, maximum 9 hours = 32,400 seconds runtime limit). The objective is to **MINIMIZE** the Efficiency Score:

$$\\text{Efficiency Score} = \\frac{\\text{Macro ROC-AUC}}{\\text{Benchmark AUC} - \\text{Max AUC}} + \\frac{\\text{RuntimeSeconds}}{32400}$$

## 1.6 Submission Format and Rules

- This is a **Kaggle Code Competition**: submissions are made from Notebooks.
- Notebook constraints: CPU or GPU run-time **≤ 9 hours**, **internet disabled** at inference/submission time.
- Publicly available external data and pre-trained models are allowed.
- Submission file must be named **`submission.csv`**.
- `submission.csv` must contain one row per test study and one probability column per label:

```csv
StudyInstanceUID,ACL,MCL,Medial Meniscus,Lateral Meniscus,Medial OA,Lateral OA,PF OA,Effusion,Synovitis,Baker's,Contusion,Fracture
<uid_1>,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5
```

- `sample_submission.csv` is the trivial all-0.5 benchmark.

## 1.7 Timeline and Prizes

#### Table 2: Competition Timeline & Operational Milestones
| Milestone Phase | Target Date | Operational Significance |
|:---|:---|:---|
| **Competition Launch** | July 30, 2026 | Public dataset release and baseline notebook availability. |
| **Entry & Team Merger Deadline** | October 15, 2026 | Final date to accept rules and merge competition teams. |
| **Final Submission Deadline** | October 22, 2026 | Final submission of notebook pipelines for private scoring. |
| **Winners' Requirements Deadline** | November 5, 2026 | Submission of reproducible code, model weights, and summary video. |

#### Table 3: Prize Pool Structure ($77,000 Total)
| Award Tier | Main Leaderboard (Macro ROC-AUC) | Efficiency Track (Combined Score) |
|:---|:---|:---|
| **1st Place** | $9,000 | $7,000 |
| **2nd Place** | $7,000 | $6,000 |
| **3rd Place** | $6,500 | $5,000 |
| **4th – 5th Place** | $6,000 / $5,500 | — |
| **6th – 10th Place** | $5,000 each ($25,000 total) | — |

## 1.8 Technical Data Characteristics and Limitations

- **Modality:** Magnetic Resonance Imaging (MRI).
- **Format:** DICOM slices, one `.dcm` file per slice, organized under `train_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm`.
- **Series metadata:** each series is tagged with `Anatomical_Plane` (Sagittal/Coronal/Axial), `Fluid_Sensitive` (0/1), and `Fat_Suppression` (0/1).
- **Image heterogeneity:** intensities, orientations, resolutions, and transfer syntaxes vary across scanners/sites. Transfer syntaxes include uncompressed Explicit VR Little Endian, JPEG Lossless, JPEG 2000, and Implicit VR Little Endian.
- **DICOM tag stripping:** every DICOM has been stripped to an allowlisted set of **86 metadata tags**. Do not rely on tags outside this list (e.g., private tags, full DICOM header).
- **Reports are original free text** in multiple languages (not translations).
- **Label sparsity:** only **1.3%** of training studies have ground-truth labels; the rest must be learned from reports or treated as unlabeled/negative.
- **No pixel-level annotation:** no masks, bounding boxes, or lesion localizations.
- **Distribution shift:** test prevalence may differ from training prevalence.

---

# 2. Training Dataset Summary & Gold Cohort Profiling

## 2.1 Files and Organization

The competition data are organized as follows:

```
rsna-knee-abnormality-detection/
├── train.csv                         # one row per training study
├── train_series.csv                  # one row per training series
├── train_series/                     # DICOM image slices
│   ├── <StudyInstanceUID_1>/
│   │   ├── <SeriesInstanceUID_1A>/
│   │   │   ├── <SOPInstanceUID_1>.dcm
│   │   │   ├── <SOPInstanceUID_2>.dcm
│   │   │   └── ...
│   │   └── <SeriesInstanceUID_1B>/ ...
├── test.csv                          # example test study IDs
├── test_series.csv                   # example test series metadata
├── test_series/                      # example test DICOMs
└── sample_submission.csv             # all-0.5 submission template
```

A **study** is one patient MRI exam. A **series** is one acquisition (one sequence / plane). A **slice** is a single 2D DICOM image file.

Overall archive: **819,640 files**, **569.76 GB** (the majority are `.dcm` slices).

#### Table 4: Global Dataset Scale & Comparison (Full Training Corpus vs. 58 Gold Studies Subset)
| Dataset Dimension | Full Training Set | Gold Human-Annotated Subset | Gold Proportion (%) |
|:---|:---|:---|:---|
| **Total Studies (Patients proxy)** | **4,407** | **58** | **1.32%** |
| **Total Series (3D MRI Stacks)** | **24,371** | **336** | **1.38%** |
| **Estimated Total 2D Slices** | ~819,640 | ~10,315 | ~1.26% |
| **Average Series per Study** | 5.53 (median 5, range 3–14) | 5.79 (median 5, range 4–9) | N/A |
| **Average Slices per Series** | 34.2 (median 30, range 11–320) | 30.7 (median 30, range 11–136) | N/A |
| **Free-Text Radiology Reports** | 4,407 (100% available, 9 langs) | 58 (100% available) | 1.32% |
| **Ground-Truth Pathology Labels** | 0 (NaN for 4,349 studies) | 12 labels × 58 = 696 binary tags | 100% Complete |

## 2.2 `train.csv` — Study-level Table

- Rows: **4407** training studies.
- Columns: `StudyInstanceUID`, `Report`, and 12 binary label columns.
- Note: the Kaggle data description also mentions `PatientSex` (`Male`/`Female`, may be blank), but **the downloaded `train.csv` does not contain a `PatientSex` column**. Demographic variables are therefore not available in the released file.

### Labels and missingness

- Studies with at least one ground-truth label: **58 / 4407** (1.3%).
- Studies with **no** ground-truth labels: **4349 / 4407** (98.7%).
- The labeled studies have **all 12 labels** present (no partial labels). The unlabeled studies have **all 12 labels missing** (NaN).

This means the training set is **severely label-sparse** and is best treated as a weakly-supervised or semi-supervised learning problem.

### Are classes mutually exclusive?

No. The 12 classes are **not mutually exclusive**. In the 58 labeled studies:
- **50** studies (86.2%) have **more than one** positive label.
- The maximum number of positive labels in a single study is **9**.
- **8** studies have exactly one positive label.

#### Table 5: Label Prevalence in the 58 Gold Studies Subset
| Condition | Positive Count (Gold) | Prevalence among Labeled (%) | Prevalence among all Train (%) |
|:---|---:|---:|---:|
| **ACL** | 24 | 41.4% | 0.5% |
| **MCL** | 9 | 15.5% | 0.2% |
| **Medial Meniscus** | 26 | 44.8% | 0.6% |
| **Lateral Meniscus** | 23 | 39.7% | 0.5% |
| **Medial OA** | 15 | 25.9% | 0.3% |
| **Lateral OA** | 11 | 19.0% | 0.2% |
| **PF OA** | 21 | 36.2% | 0.5% |
| **Effusion** | 35 | 60.3% | 0.8% |
| **Synovitis** | 27 | 46.6% | 0.6% |
| **Baker's** | 12 | 20.7% | 0.3% |
| **Contusion** | 19 | 32.8% | 0.4% |
| **Fracture** | 18 | 31.0% | 0.4% |

Most common findings in the labeled subset: **Effusion** (~60%), **Synovitis** (~47%), **Medial Meniscus** (~45%).
Least common: **MCL** (~16%), **Lateral OA** (~19%), **Baker's** (~21%).

![Figure 1: Prevalence of 12 Target Pathology Abnormalities in the Gold Labeled Studies](label_prevalence.png)

#### Table 6: Positive Labels Count per Study Distribution (N=58 Gold Studies)
| Positive Labels per Study | Number of Gold Studies (N) |
|:---|---:|
| **1 Positive Finding** | 8 |
| **2 Positive Findings** | 7 |
| **3 Positive Findings** | 11 |
| **4 Positive Findings** | 7 |
| **5 Positive Findings** | 9 |
| **6 Positive Findings** | 7 |
| **7 Positive Findings** | 5 |
| **8 Positive Findings** | 1 |
| **9 Positive Findings** | 3 |

![Figure 3: Distribution of Positive Multi-Label Counts per Examination](positive_labels_per_study.png)

#### Table 7: Label Co-Occurrence Matrix (Counts among 58 Gold Studies)
| Condition | ACL | MCL | Med Men | Lat Men | Med OA | Lat OA | PF OA | Effusion | Synovitis | Baker's | Contusion | Fracture |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ACL** | 24 | 5 | 13 | 9 | 3 | 4 | 5 | 18 | 10 | 4 | 13 | 11 |
| **MCL** | 5 | 9 | 2 | 4 | 0 | 1 | 1 | 5 | 3 | 0 | 4 | 4 |
| **Med Men** | 13 | 2 | 26 | 12 | 12 | 5 | 10 | 19 | 15 | 9 | 8 | 9 |
| **Lat Men** | 9 | 4 | 12 | 23 | 11 | 9 | 10 | 16 | 13 | 8 | 5 | 7 |
| **Med OA** | 3 | 0 | 12 | 11 | 15 | 6 | 10 | 10 | 10 | 8 | 1 | 2 |
| **Lat OA** | 4 | 1 | 5 | 9 | 6 | 11 | 7 | 9 | 9 | 6 | 1 | 2 |
| **PF OA** | 5 | 1 | 10 | 10 | 10 | 7 | 21 | 14 | 14 | 7 | 3 | 4 |
| **Effusion** | 18 | 5 | 19 | 16 | 10 | 9 | 14 | 35 | 22 | 8 | 13 | 13 |
| **Synovitis** | 10 | 3 | 15 | 13 | 10 | 9 | 14 | 22 | 27 | 8 | 10 | 9 |
| **Baker's** | 4 | 0 | 9 | 8 | 8 | 6 | 7 | 8 | 8 | 12 | 3 | 2 |
| **Contusion** | 13 | 4 | 8 | 5 | 1 | 1 | 3 | 13 | 10 | 3 | 19 | 10 |
| **Fracture** | 11 | 4 | 9 | 7 | 2 | 2 | 4 | 13 | 9 | 2 | 10 | 18 |

![Figure 2: Pathology Label Co-Occurrence Heatmap](label_cooccurrence.png)

## 2.3 `train_series.csv` — Series-level Table

- Rows: **24371** training series.
- Columns: `StudyInstanceUID`, `SeriesInstanceUID`, `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane`.
- No missing values in any column.

### What do the series-level fields mean?

**Anatomical Plane** — the orientation in which the knee was imaged:
- **Sagittal** — side-view slices, typically the best plane for cruciate ligaments (ACL/PCL) and menisci.
- **Coronal** — front/back-view slices, good for collateral ligaments (MCL/LCL) and medial/lateral compartments.
- **Axial** — cross-sectional (top-down) slices, useful for the patellofemoral joint and Baker's cyst.

**Fluid_Sensitive** — `1` if the MRI sequence is *fluid-sensitive* (contrast/weighting makes fluid/edema appear bright). Examples: T2-weighted, proton-density (PD) weighted, STIR. `0` otherwise (e.g., T1-weighted, where fluid is dark).

**Fat_Suppression** — `1` if fat signal has been suppressed (fat appears dark), which makes fluid/edema and pathology stand out more clearly. `0` otherwise.

These are acquisition-level tags; they describe *how* the images were acquired, not the diagnosis. They are essential for choosing the right series for a given finding (e.g., effusion is easiest to see on fluid-sensitive fat-suppressed sequences). For more detailed explanations of anatomical planes, fluid-sensitive sequences, and fat suppression, see [1], [2], and [3].

### Series counts per study

- Full Train: Mean series per study: **5.53**, Median: **5**, Min: **3**, Max: **14**.
- Gold Subset: Mean series per study: **5.79**, Median: **5**, Min: **4**, Max: **9**.

#### Table 8: Series Count per Study Distribution (Full Training Set vs. Gold Subset)
| Series Count / Study | Train Studies (N) | Train % | Gold Studies (N) | Gold % |
|:---|---:|---:|---:|---:|
| **3 series** | 85 | 1.9% | 0 | 0.0% |
| **4 series** | 808 | 18.3% | 8 | 13.8% |
| **5 series** | 1,720 | 39.0% | 24 | 41.4% |
| **6 series** | 988 | 22.4% | 12 | 20.7% |
| **7 series** | 465 | 10.6% | 6 | 10.3% |
| **8 series** | 208 | 4.7% | 2 | 3.5% |
| **9 series** | 88 | 2.0% | 6 | 10.3% |
| **10 series** | 74 | 1.7% | 0 | 0.0% |
| **11 series** | 21 | 0.5% | 0 | 0.0% |
| **12 series** | 5 | 0.1% | 0 | 0.0% |
| **13 series** | 2 | 0.0% | 0 | 0.0% |
| **14 series** | 1 | 0.0% | 0 | 0.0% |

![Figure 4: Series per Study Frequency in Full Training Set](series_per_study.png)

![Figure 5: Series per Study Frequency in the 58 Gold Human-Annotated Studies](gold_series_per_study.png)

### Plane, fluid-sensitive, and fat-suppression distributions

Across all **training series**:
- Sagittal: **9864** (40.5%)
- Coronal: **8609** (35.3%)
- Axial: **5898** (24.2%)
- Fluid sensitive: **14010** (57.5%) | Not fluid sensitive: **10361** (42.5%)
- Fat suppressed: **14010** (57.5%) | Not fat suppressed: **10361** (42.5%)

**Plane coverage per study:**
- Studies with all 3 planes: **4407** (100.0%)
- Studies with 2 planes: **0**
- Studies with 1 plane: **0**

`Fluid_Sensitive` and `Fat_Suppression` are **perfectly collinear** in `train_series.csv`: True (100%).

#### Table 9: Anatomical Plane & Acquisition Contrast Characteristics
| Acquisition Feature | Train Series (N) | Train % | Gold Series (N) | Gold % |
|:---|---:|---:|---:|---:|
| **Sagittal Plane** | 9,864 | 40.5% | 136 | 40.5% |
| **Coronal Plane** | 8,609 | 35.3% | 119 | 35.4% |
| **Axial Plane** | 5,898 | 24.2% | 81 | 24.1% |
| **Fluid Sensitive = 1 (Fat Suppressed)** | 14,010 | 57.5% | 192 | 57.1% |
| **Fluid Sensitive = 0 (T1-weighted)** | 10,361 | 42.5% | 144 | 42.9% |
| **Sagittal + Fluid Sensitive** | 5,992 | 24.6% | 83 | 24.7% |

#### Table 10: Anatomical Plane vs. Fluid Sensitivity Cross-Tabulation (Full Training Set)
| Anatomical Plane | Not Fluid-Sensitive (T1) | Fluid-Sensitive (T2/PD/STIR) |
|:---|---:|---:|
| **Sagittal** | 5,197 | 4,667 |
| **Coronal** | 3,985 | 4,624 |
| **Axial** | 1,179 | 4,719 |

![Figure 6: Acquisition Contrast and Anatomical Plane Distributions across Series](sequence_distributions.png)

### Slices per series

Slice counts were retrieved for **575** series from **102** sampled studies via the Kaggle API:
- Mean slices per series: **34.2** | Median: **30** | Min: **11**, Max: **320** (25th percentile: **25**, 75th percentile: **33**).
- Using the official file count (~819,640 files) and known series count (24371), the dataset-wide average is roughly **33.6** files per series.

#### Table 11: Slice Count Statistics by Anatomical Plane
| Anatomical Plane | Sampled Series Count | Mean Slices | Median Slices | Std Dev |
|:---|---:|---:|---:|---:|
| **Sagittal** | 234 | 35.45 | 29 | 40.77 |
| **Coronal** | 198 | 27.94 | 30 | 6.42 |
| **Axial** | 143 | 40.80 | 32 | 34.99 |

![Figure 7: Slice Counts per Series Density Distribution across Planes](slices_per_series.png)

## 2.4 Option B: Series-Level Clinical Plane Label Attribution

To facilitate series-level multi-instance learning (MIL) and plane-specific feature extraction, study-level labels are attributed based on clinical radiologic plane specialization:
- **Sagittal Series (N=136):** Evaluates `ACL`, `Medial Meniscus`, `Lateral Meniscus`, and `Effusion` (max 4).
- **Coronal Series (N=119):** Evaluates `MCL`, `Medial OA`, `Lateral OA`, and `Fracture` (max 4).
- **Axial Series (N=81):** Evaluates `PF OA`, `Synovitis`, `Baker's`, and `Contusion` (max 4).

#### Table 12: Option B Series-Level Label Attribution across the 336 Gold Series
| Mapped Positives / Series | Sagittal (N=136) | Coronal (N=119) | Axial (N=81) | Total Gold Series | Proportion (%) |
|:---|---:|---:|---:|---:|---:|
| **0 Positive Labels** | 26 | 32 | 18 | **76** | 22.6% |
| **1 Positive Label** | 42 | 45 | 26 | **113** | 33.6% |
| **2 Positive Labels** | 38 | 29 | 21 | **88** | 26.2% |
| **3 Positive Labels** | 24 | 10 | 13 | **47** | 14.0% |
| **4 Positive Labels** | 6 | 3 | 3 | **12** | 3.6% |

![Figure 8: Positive Labels per Series under Option B Clinical Plane Mapping (N=336 Gold Series)](gold_series_mapped_labels.png)

## 2.5 Radiology Reports

### Does every study have a text report?

**Yes.** Every one of the 4407 training studies has a non-empty `Report` field (0 missing reports).

### Report length and language

- Mean length: **1098** characters | Median length: **977** characters | Min: **52**, Max: **4743**.
- Detected languages (full training set): **9** distinct natural languages.

#### Table 13: Multilingual Free-Text Report Distribution (Full Training Set)
| Language (ISO Code) | Report Count (N) | Proportion (%) |
|:---|---:|---:|
| **English (en)** | 1,736 | 39.4% |
| **Spanish (es)** | 682 | 15.5% |
| **Turkish (tr)** | 546 | 12.4% |
| **Croatian (hr)** | 406 | 9.2% |
| **Greek (el)** | 321 | 7.3% |
| **German (de)** | 262 | 5.9% |
| **Bulgarian (bg)** | 220 | 5.0% |
| **Dutch (nl)** | 153 | 3.5% |
| **French (fr)** | 81 | 1.8% |

![Figure 9: Distribution of Detected Languages across 4,407 Free-Text Reports](language_distribution.png)

![Figure 10: Report Character Length Distribution](report_length_distribution.png)

### Sample report excerpts

Below are authentic, representative reports demonstrating the multilingual, semi-structured free-text format:

**en** (`StudyInstanceUID`: `1.2.826.0.1.3680043.8.498.58811528407321581206563412079643094538`):
> Technique: MRI of the knee. Results: Hoffa’s fat pad impingement. Impression: Hoffa’s fat pad impingement

**es** (`StudyInstanceUID`: `1.2.826.0.1.3680043.8.498.91168270990167204047014161851340054645`):
> Técnica: RMN de la rodilla. Resultados: . Impresión: Rotura de menisco interno. Signo de necrosis avascular subcondral en el cóndilo femoral medial. Artrosis femorotibial medial. Derrame.

**fr** (`StudyInstanceUID`: `1.2.826.0.1.3680043.8.498.10207134048598925821261298801127950516`):
> Trouvailles:
> Il n'y a pas d'épanchement significatif ou de kyste poplité.
> Le cartilage articulaire est préservé. Le signal de la moelle osseuse est normal. 
> Autrement le ligament croisé antérieur, le ligament croisé postérieur, le ménisque interne, le ménisque externe, le mécanisme des extenseurs, le ligament collatéral interne, le semi-membraneux, le muscle et tendon du poplité, le biceps femoris distal, le ligament collatéral externe et la bandelette ilio-tibiale sont sans particularité.
> Conclusion: Examen sans particularité.

**de** (`StudyInstanceUID`: `1.2.826.0.1.3680043.8.498.20947841686457891570351579406919873254`):
> Keine Fraktur. Kreuzbänder intakt. Innenbänder und Außenbänder intakt. Menisci intakt. Geringer Gelenkerguss. Unauffälliger Knorpelbesatz. Weichteile unauffällig.

**en-long** (`StudyInstanceUID`: `1.2.826.0.1.3680043.8.498.89026102874017923932934673207699042800`):
> - The study reveals evidence of lateral part of right fibular head fracture with the bony fragment dislocated, measuring about 1.3 cm from the fracture site...
> - There is associated mild high SI along distal part of lateral collateral ligament, distal part of biceps femoris tendon and also at the conjoined tendon at the fibular attachment; suggested strain.
> - High marrow SI at anterior aspect of proximal tibia and posterior aspect of medial femoral condyle is demonstrated; suggested bone contusion.
> - Anterior cruciate ligament (ACL): Abnormal orientation with high grade partial thickness tear at distal part of ACL with high SI along entire ACL. The tear is located about 6 mm above the medial eminence.
> - Posterior cruciate ligament (PCL): High grade partial thickness tear at mid to distal part of PCL is shown. No evidence of avulsion at tibial attachment site.

## 2.6 DICOM Image Notes

- Each `.dcm` is a single 2D MRI slice.
- Series typically contain 20–45 slices (median ~30), with a long tail to a few hundred.
- Voxel sizes, slice thickness, field-of-view, and contrast weighting vary across sites and scanners.
- Transfer syntaxes are mixed (uncompressed Explicit VR Little Endian, JPEG Lossless, JPEG 2000, Implicit VR Little Endian).
- Only an allowlist of **86 DICOM tags** is retained; do not rely on private or extended tags.
- No pixel-level annotations (masks/bounding boxes) are provided.

#### Table 14: Summary Statistics of DICOM Attributes (Representative Sample)
| Attribute | Count | Mean | Std Dev | Min | Max |
|:---|---:|---:|---:|---:|---:|
| **Rows (Height)** | 40 | 520.0 | 192.4 | 320 | 960 |
| **Columns (Width)** | 40 | 520.0 | 192.4 | 320 | 960 |
| **Slice Thickness (mm)** | 40 | 3.09 | 0.40 | 2.50 | 4.00 |
| **Pixel Spacing X (mm)** | 40 | 0.355 | 0.113 | 0.184 | 0.563 |
| **Pixel Spacing Y (mm)** | 40 | 0.355 | 0.113 | 0.184 | 0.563 |
| **Bits Allocated** | 40 | 16.0 | 0.0 | 16 | 16 |
| **Bits Stored** | 40 | 12.5 | 1.34 | 12 | 16 |

Categorical DICOM attributes in the sample:
- PhotometricInterpretation: `MONOCHROME2` (40/40)
- TransferSyntaxUID: `1.2.840.10008.1.2.1` (Explicit VR Little Endian, 40/40)

## 2.7 Annotation Summary

- **What is annotated:** binary presence/absence of 12 knee abnormalities at the **study level**.
- **What is NOT annotated:** abnormality location, severity, laterality, pixel masks, bounding boxes, or study-level normality.
- **Labeled data:** 58 of 4407 training studies (1.3%).
- **Unlabeled data:** 4349 of 4407 training studies (98.7%).
- **Implication:** most models will need to use the free-text reports as weak/soft labels, or employ semi-supervised techniques. Treating all unlabeled studies as negative is a strong and likely incorrect assumption.

## 2.8 Frequently Asked Questions (FAQ)

#### Table 15: Frequently Asked Questions & Operational Facts
| Question | Answer & Operational Fact |
|:---|:---|
| **Are classes mutually exclusive?** | No. Multi-label; 50/58 labeled studies have multiple positives (max 9). |
| **Do all studies have labels?** | No. Only 58/4407 (1.3%) have labels; 4,349 studies have NaN labels. |
| **Does every study have a report?** | Yes. 4,407/4,407 have a free-text report across 9 detected languages. |
| **What is a study / series / slice?** | Study = one MRI exam; series = one acquisition stack; slice = one 2D DICOM image. |
| **What are plane / fluid-sensitive / fat-suppression?** | Plane = image orientation; fluid-sensitive = fluid bright; fat-suppression = fat dark (100% collinear). |
| **How many series per study?** | Full Train: Mean 5.53, median 5, range [3, 14]. Gold subset: Mean 5.79, median 5, range [4, 9]. |
| **How many slices per series?** | Sample mean 34.2, median 30, range [11, 320]. Gold subset mean 30.7 slices. |
| **How many languages?** | 9 detected languages in training reports (English 39.4%, Spanish 15.5%, Turkish 12.4%, etc.). |
| **Total data size?** | 819,640 files, 569.76 GB across 24,371 series. |

---

# 3. References

1. Radiopaedia. *General anatomy — Anatomical planes* (sagittal, coronal, axial). https://radiopaedia.org/articles/general-anatomy
2. Radiopaedia. *MRI sequences overview* (fluid-sensitive and fat-suppressed sequences). https://radiopaedia.org/articles/mri-sequences-overview
3. Radiopaedia. *Fat suppressed imaging*. https://radiopaedia.org/articles/fat-suppressed-imaging
4. Radiopaedia. *Fat pad impingement syndromes of the knee* (Hoffa fat pad impingement). https://radiopaedia.org/articles/fat-pad-impingement-syndromes-of-the-knee
5. Po-Hao "Howard" Chen, Naveen Subhas, Robyn Ball, Pieter Baeyens, Errol Colak, Ali Emami, Hillary Garner, Jacob Kazam, Hui-Ming Lin, Luciano Prevedello, Daniel Schneider, Jason Sho, Ryan Holbrook, and Maria Cruz. *RSNA Knee Abnormality Detection*. Kaggle, 2026. https://www.kaggle.com/c/rsna-knee-abnormality-detection
"""

    out_md = summary_dir / "report_2.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"MD saved successfully: {out_md.resolve()}")

if __name__ == "__main__":
    build_report_files()
