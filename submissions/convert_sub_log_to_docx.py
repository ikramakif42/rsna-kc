import re
import pathlib
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL

def set_cell_background(cell, hex_color):
    """Sets background color of a table cell."""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)

def set_cell_margins(cell, top=100, bottom=100, left=140, right=140):
    """Sets padding for a table cell (in dxa: 20 dxa = 1 pt)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_table_borders(table, color="D0D5DD", sz="4", val="single"):
    """Sets thin clean borders for the entire table."""
    tblPr = table._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="none"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(tblBorders)

def clean_text(text):
    """Cleans LaTeX notation and markdown artifacts for clean Word display."""
    text = text.replace(r"$p1\text{–}p99$", "p1–p99")
    text = text.replace(r"$p1–p99$", "p1–p99")
    text = text.replace(r"$\rightarrow$", "→")
    text = text.replace(r"\rightarrow", "→")
    text = text.replace(r"$\text{–}$", "–")
    text = text.replace("$", "")
    return text

def add_styled_paragraph_with_bold(p, raw_text, base_font_size=10.5):
    """Parses **bold** markdown tags inside text and adds runs."""
    clean = clean_text(raw_text)
    tokens = re.split(r'(\*\*.*?\*\*)', clean)
    for token in tokens:
        if not token:
            continue
        run = p.add_run()
        run.font.name = "Calibri"
        run.font.size = Pt(base_font_size)
        if token.startswith('**') and token.endswith('**'):
            run.bold = True
            run.text = token[2:-2]
        else:
            run.text = token

def build_docx():
    doc = docx.Document()

    # Page Margins: 0.75 in all around
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    # Set normal style font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(10.5)
    font.color.rgb = RGBColor(33, 37, 41)

    # Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4)
    run_title = p_title.add_run("RSNA Knee Challenge: Submission Log & Comparative Analysis")
    run_title.font.name = "Calibri"
    run_title.font.size = Pt(20)
    run_title.bold = True
    run_title.font.color.rgb = RGBColor(31, 56, 100)

    # Subtitle
    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(14)
    run_sub = p_sub.add_run("Executive tracking log and empirical benchmark analysis for all competition submissions.")
    run_sub.font.name = "Calibri"
    run_sub.font.size = Pt(11)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(108, 117, 125)

    # Read markdown
    md_path = pathlib.Path("submissions/sub_log.md")
    content = md_path.read_text(encoding="utf-8")

    # Split into sections by ##
    sections_raw = re.split(r'\n##\s+', content)

    for sec in sections_raw[1:]:
        lines = sec.strip().split('\n')
        sec_title = lines[0].strip()
        body_lines = lines[1:]

        # Add Section Heading
        p_h = doc.add_paragraph()
        p_h.paragraph_format.space_before = Pt(14)
        p_h.paragraph_format.space_after = Pt(6)
        p_h.paragraph_format.keep_with_next = True
        run_h = p_h.add_run(sec_title)
        run_h.font.name = "Calibri"
        run_h.font.size = Pt(13.5)
        run_h.bold = True
        run_h.font.color.rgb = RGBColor(31, 56, 100)

        # Parse lines
        in_table = False
        table_rows = []
        lead_paragraph = []

        for line in body_lines:
            line_str = line.strip()
            if not line_str or line_str == "---":
                continue

            # Table line
            if line_str.startswith('|') and line_str.endswith('|'):
                # Check if separator row
                if re.match(r'^\|[\s:\-\|]+$', line_str):
                    continue
                cells = [c.strip() for c in line_str.strip('|').split('|')]
                table_rows.append(cells)
                in_table = True
            elif line_str.startswith('- '):
                if in_table and table_rows:
                    # Flush table first
                    render_table(doc, table_rows)
                    table_rows = []
                    in_table = False

                # Bullet line
                bullet_text = line_str[2:].strip()
                p_bullet = doc.add_paragraph(style='List Bullet')
                p_bullet.paragraph_format.space_before = Pt(2)
                p_bullet.paragraph_format.space_after = Pt(4)
                p_bullet.paragraph_format.line_spacing = 1.15
                add_styled_paragraph_with_bold(p_bullet, bullet_text, base_font_size=10.0)
            else:
                if in_table and table_rows:
                    render_table(doc, table_rows)
                    table_rows = []
                    in_table = False

                p_desc = doc.add_paragraph()
                p_desc.paragraph_format.space_before = Pt(2)
                p_desc.paragraph_format.space_after = Pt(6)
                add_styled_paragraph_with_bold(p_desc, line_str, base_font_size=10.5)

        if in_table and table_rows:
            render_table(doc, table_rows)
            table_rows = []
            in_table = False

    output_path = pathlib.Path("submissions/sub_log.docx")
    try:
        doc.save(str(output_path))
        print(f"Successfully generated: {output_path.resolve()}")
    except PermissionError:
        alt_path = pathlib.Path("submissions/sub_log_latest.docx")
        doc.save(str(alt_path))
        print(f"[Notice] sub_log.docx is currently locked in Word. Saved to: {alt_path.resolve()}")


def render_table(doc, rows):
    if not rows:
        return
    num_rows = len(rows)
    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=num_rows, cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Calculate column widths based on number of columns
    total_width = 7.0  # available width in inches (8.5 - 2*0.75)
    if num_cols == 4:
        col_widths = [1.2, 1.3, 3.4, 1.1]
    elif num_cols == 6:
        col_widths = [0.6, 1.0, 1.3, 0.8, 1.1, 2.2]
    else:
        col_widths = [total_width / num_cols] * num_cols

    for r_idx, row_data in enumerate(rows):
        is_header = (r_idx == 0)
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if is_header:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

        for c_idx in range(num_cols):
            val = row_data[c_idx] if c_idx < len(row_data) else ""
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=120, bottom=120, left=140, right=140)

            if is_header:
                set_cell_background(cell, "1F3864")  # Dark Navy Header
            elif r_idx % 2 == 1:
                set_cell_background(cell, "FFFFFF")
            else:
                set_cell_background(cell, "F8F9FA")  # Subtle alternating shading

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)

            # Center alignment for rank, submission, scores
            if c_idx in [0, 3] if num_cols == 4 else [0, 1, 3, 4]:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

            clean = clean_text(val)
            tokens = re.split(r'(\*\*.*?\*\*)', clean)
            for token in tokens:
                if not token:
                    continue
                run = p.add_run()
                run.font.name = "Calibri"
                run.font.size = Pt(9.5 if num_cols > 4 else 10.0)
                if is_header:
                    run.bold = True
                    run.font.color.rgb = RGBColor(255, 255, 255)
                    run.text = token.replace('*', '')
                elif token.startswith('**') and token.endswith('**'):
                    run.bold = True
                    run.text = token[2:-2]
                else:
                    run.text = token

    p_spacer = doc.add_paragraph()
    p_spacer.paragraph_format.space_before = Pt(0)
    p_spacer.paragraph_format.space_after = Pt(6)

if __name__ == "__main__":
    build_docx()
