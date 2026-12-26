"""Single reproducible build script for AgriMind_Internship_Report.docx and PDF export.

Features:
- A4 layout (2.2 cm margins), thin black shadowed page border on every page.
- Calibri 12 pt justified body (1.3 line spacing), Cambria Bold 26 pt #0F4761 underlined chapter titles.
- Front matter (Cover, Certificate, Acknowledgement, About IIIT-A, Abstract, TOC) with no page numbers.
- Section break restarting footer numbering ("Page | N", 11 pt) at Chapter 1 (Executive Summary = Page 1).
- Automatic two-pass Microsoft Word PDF export & PyMuPDF TOC page-number convergence.
- Automatic PLACEHOLDERS.md extraction with exact page numbers from the compiled PDF.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
import pymupdf as fitz  # PyMuPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "report"
CONTENT_DIR = REPORT_DIR / "content"
FIGURES_DIR = REPORT_DIR / "figures"
ASSETS_DIR = REPORT_DIR / "assets"

DOCX_PATH = REPORT_DIR / "AgriMind_Internship_Report.docx"
PDF_PATH = REPORT_DIR / "AgriMind_Internship_Report.pdf"
PAGES_PNG_DIR = REPORT_DIR / "_page_previews"

TEAL_HEX = "0F4761"
TEAL_RGB = RGBColor(0x0F, 0x47, 0x61)
STEEL_RGB = RGBColor(0x2E, 0x5C, 0x8A)
BLACK_RGB = RGBColor(0x11, 0x11, 0x11)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)

BODY_FONT = "Calibri"
TITLE_FONT = "Cambria"

CHAPTER_FILES = [
    ("1", "EXECUTIVE SUMMARY", "03_ch1_executive_summary.md"),
    ("2", "INTRODUCTION", "04_ch2_introduction.md"),
    ("3", "SYSTEM OVERVIEW", "05_ch3_system_overview.md"),
    ("4", "ARCHITECTURAL DESIGN", "06_ch4_architectural_design.md"),
    ("5", "CORE FEATURES IMPLEMENTED", "07_ch5_core_features.md"),
    ("6", "DEVELOPMENT PROCESS AND METHODOLOGIES", "08_ch6_development_process.md"),
    ("7", "TESTING AND QUALITY ASSURANCE", "09_ch7_testing_and_qa.md"),
    ("8", "ROADMAP FOR FUTURE IMPROVEMENTS", "10_ch8_roadmap.md"),
    ("9", "CONCLUSION", "11_ch9_conclusion.md"),
    ("10", "REFERENCES AND APPENDICES", "12_ch10_references_appendices.md"),
]

# Placeholders to highlight in yellow (excludes real .md/.png/.py citations in brackets)
_PLACEHOLDER_PATTERN = re.compile(
    r"(\[(?:STUDENT NAME|ROLL NO|BRANCH|SEMESTER|UNIVERSITY|CITY|START DATE|END DATE|DURATION|"
    r"him/her|WEEK \d+|DATE|VERIFY[^\]]*|CITE:[^\]]*|Insert [^\]]+)\])"
)


# ---------------------------------------------------------------------------
# OXML helpers
# ---------------------------------------------------------------------------

def _configure_section_a4_and_border(section: Any) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.1)

    sect_pr = section._sectPr
    for existing in sect_pr.findall(qn("w:pgBorders")):
        sect_pr.remove(existing)

    pg_borders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        '<w:top w:val="single" w:sz="8" w:space="18" w:color="111111" w:shadow="1"/>'
        '<w:left w:val="single" w:sz="8" w:space="18" w:color="111111" w:shadow="1"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="18" w:color="111111" w:shadow="1"/>'
        '<w:right w:val="single" w:sz="8" w:space="18" w:color="111111" w:shadow="1"/>'
        "</w:pgBorders>"
    )
    sect_pr.append(pg_borders)


def _restart_page_numbering(section: Any, start: int = 1) -> None:
    sect_pr = section._sectPr
    for existing in sect_pr.findall(qn("w:pgNumType")):
        sect_pr.remove(existing)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:start"), str(start))
    sect_pr.append(pg_num)


def _add_page_number_footer(section: Any) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    r1 = p.add_run("Page | ")
    r1.font.name = BODY_FONT
    r1.font.size = Pt(11)
    r1.font.color.rgb = MUTED_RGB

    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))

    r_num = p.add_run()
    r_num.font.name = BODY_FONT
    r_num.font.size = Pt(11)
    r_num.font.color.rgb = MUTED_RGB
    r_num._r.append(fld_begin)
    r_num._r.append(instr)
    r_num._r.append(fld_sep)
    r_num._r.append(fld_end)


def _set_cell_borders(cell: Any, color: str = "CBD5E1", sz: str = "4") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:tcBorders")):
        tc_pr.remove(old)
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        "</w:tcBorders>"
    )
    tc_pr.append(borders)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:tcMar")):
        tc_pr.remove(old)
    mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tc_pr.append(mar)


def _prevent_row_split(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def _set_repeat_header(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def _remove_table_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


# ---------------------------------------------------------------------------
# Typography & inline formatting helpers
# ---------------------------------------------------------------------------

def _add_formatted_runs(
    p: Any,
    text: str,
    font_size: float = 12.0,
    base_color: RGBColor = BLACK_RGB,
    base_bold: bool = False,
    steel_phrases: tuple[str, ...] = (),
) -> None:
    """Render **bold**, `code`, steel-blue phrases, and yellow-highlighted [PLACEHOLDERS]."""
    # Tokenize **bold** and `code` first
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        is_bold = base_bold
        is_code = False
        content = tok
        if tok.startswith("**") and tok.endswith("**"):
            is_bold = True
            content = tok[2:-2]
        elif tok.startswith("`") and tok.endswith("`"):
            is_code = True
            content = tok[1:-1]

        # Sub-split for placeholders & steel-blue phrases (single capturing group only!)
        inner_ph = _PLACEHOLDER_PATTERN.pattern[1:-1]  # strip outer ()
        if steel_phrases:
            escaped = "|".join(re.escape(sp) for sp in steel_phrases)
            sub_pattern = re.compile(f"({inner_ph}|{escaped})")
        else:
            sub_pattern = _PLACEHOLDER_PATTERN

        parts = sub_pattern.split(content)
        for part in parts:
            if not part:
                continue
            run = p.add_run(part)
            run.font.name = "Consolas" if is_code else BODY_FONT
            run.font.size = Pt(font_size - 0.5 if is_code else font_size)
            run.bold = is_bold
            run.font.color.rgb = base_color

            if _PLACEHOLDER_PATTERN.fullmatch(part):
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
                if part in steel_phrases:
                    run.font.color.rgb = STEEL_RGB
                    run.bold = True
            elif part in steel_phrases:
                run.font.color.rgb = STEEL_RGB
                run.bold = True


def _add_chapter_title(doc: docx.Document, title_text: str, page_break: bool = True) -> Any:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title_text.upper())
    r.font.name = TITLE_FONT
    r.font.size = Pt(24)
    r.bold = True
    r.underline = True
    r.font.color.rgb = TEAL_RGB
    return p


def _add_subheading(doc: docx.Document, text: str, level: int = 2, underline: bool = False) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10 if level == 2 else 7)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    clean_text = text.replace("`", "")
    r = p.add_run(clean_text)
    r.font.name = BODY_FONT
    r.font.size = Pt(13 if level == 2 else 12)
    r.bold = True
    r.underline = underline
    r.font.color.rgb = BLACK_RGB
    return p


def _add_body_paragraph(
    doc: docx.Document,
    text: str,
    steel_phrases: tuple[str, ...] = (),
    space_after: float = 6.0,
) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    _add_formatted_runs(p, text, font_size=12.0, steel_phrases=steel_phrases)
    return p


def _add_bullet_paragraph(doc: docx.Document, text: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.first_line_indent = Cm(-0.32)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3.5)

    r_bul = p.add_run("• ")
    r_bul.font.name = BODY_FONT
    r_bul.font.size = Pt(12)
    r_bul.bold = True
    r_bul.font.color.rgb = TEAL_RGB
    _add_formatted_runs(p, text, font_size=12.0)
    return p


def _add_numbered_item(doc: docx.Document, number_str: str, text: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)

    r_num = p.add_run(f"{number_str}. ")
    r_num.font.name = BODY_FONT
    r_num.font.size = Pt(12)
    r_num.bold = True
    r_num.font.color.rgb = TEAL_RGB
    _add_formatted_runs(p, text, font_size=12.0)
    return p


def _resolve_asset_or_figure(filename: str) -> Path:
    asset_cand = ASSETS_DIR / filename
    if asset_cand.exists():
        return asset_cand
    return FIGURES_DIR / filename


def _add_figure(doc: docx.Document, filename: str, caption: str, fig_num: int, width_cm: float = 14.8) -> None:
    img_path = _resolve_asset_or_figure(filename)
    if not img_path.exists():
        raise FileNotFoundError(f"Missing report figure: {img_path}")

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True

    # Adjust width for naturally smaller/tall images so they fit cleanly on page
    from PIL import Image
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / max(1, w_px)
    target_w = width_cm
    if aspect > 0.85:
        target_w = min(width_cm, 12.0)
    if "placeholder_photo" in filename:
        target_w = 13.0
    if "code_" in filename:
        target_w = 15.2

    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(target_w))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r_cap = p_cap.add_run(f"Figure {fig_num}: {caption}")
    r_cap.font.name = BODY_FONT
    r_cap.font.size = Pt(10.5)
    r_cap.italic = True
    r_cap.font.color.rgb = MUTED_RGB


def _add_styled_table(
    doc: docx.Document,
    headers: list[str],
    rows: list[list[str]],
    caption: str | None = None,
    table_num: int | None = None,
    col_widths_cm: list[float] | None = None,
    font_size: float = 10.0,
) -> None:
    if caption and table_num is not None:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_cap.paragraph_format.space_before = Pt(8)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.keep_with_next = True
        r_cap = p_cap.add_run(f"Table {table_num}: {caption}")
        r_cap.font.name = BODY_FONT
        r_cap.font.size = Pt(11)
        r_cap.bold = True
        r_cap.font.color.rgb = TEAL_RGB

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Header row
    hdr_row = table.rows[0]
    _set_repeat_header(hdr_row)
    _prevent_row_split(hdr_row)
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_borders(cell, color="CBD5E1", sz="6")
        _set_cell_shading(cell, "E6F1F6")
        _set_cell_margins(cell, top=90, bottom=90, left=110, right=110)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        _add_formatted_runs(p, h_text, font_size=font_size, base_color=TEAL_RGB, base_bold=True)

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        _prevent_row_split(row)
        fill = "FFFFFF" if r_idx % 2 == 0 else "F8FAFC"
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_borders(cell, color="CBD5E1", sz="4")
            _set_cell_shading(cell, fill)
            _set_cell_margins(cell, top=75, bottom=75, left=110, right=110)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            _add_formatted_runs(p, val, font_size=font_size)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)


# ---------------------------------------------------------------------------
# Front Matter Builders
# ---------------------------------------------------------------------------

def _build_cover_page(doc: docx.Document) -> None:
    # Top IIIT Allahabad logo placeholder + institute line
    iiita_logo = _resolve_asset_or_figure("placeholder_iiita_logo.png")
    p_logo1 = doc.add_paragraph()
    p_logo1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo1.paragraph_format.space_before = Pt(12)
    p_logo1.paragraph_format.space_after = Pt(6)
    p_logo1.add_run().add_picture(str(iiita_logo), width=Cm(6.5))

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_after = Pt(24)
    r_inst = p_inst.add_run("INDIAN INSTITUTE OF INFORMATION TECHNOLOGY ALLAHABAD\nDepartment of Electronics and Communication Engineering")
    r_inst.font.name = TITLE_FONT
    r_inst.font.size = Pt(13)
    r_inst.bold = True
    r_inst.font.color.rgb = BLACK_RGB

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(10)
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run("A Project Report On")
    r_sub.font.name = TITLE_FONT
    r_sub.font.size = Pt(22)
    r_sub.bold = True
    r_sub.font.color.rgb = TEAL_RGB

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(22)
    r_title = p_title.add_run("AgriMind: Crop Health and Irrigation Advisor")
    r_title.font.name = TITLE_FONT
    r_title.font.size = Pt(28)
    r_title.bold = True
    r_title.font.color.rgb = TEAL_RGB

    univ_logo = _resolve_asset_or_figure("placeholder_univ_logo.png")
    p_logo2 = doc.add_paragraph()
    p_logo2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo2.paragraph_format.space_before = Pt(6)
    p_logo2.paragraph_format.space_after = Pt(28)
    p_logo2.add_run().add_picture(str(univ_logo), width=Cm(6.5))

    # Two-column Guided By / Submitted By block
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _remove_table_borders(tbl)
    left_cell, right_cell = tbl.rows[0].cells
    left_cell.width = Cm(8.2)
    right_cell.width = Cm(8.2)

    p_left = left_cell.paragraphs[0]
    p_left.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_left.paragraph_format.line_spacing = 1.3
    _add_formatted_runs(
        p_left,
        "**Guided By:**\n"
        "**Dr. Surya Prakash**\n"
        "Department of Electronics and Communication Engineering\n"
        "IIIT Allahabad, Prayagraj, Uttar Pradesh",
        font_size=11.5,
        steel_phrases=("Dr. Surya Prakash", "IIIT Allahabad"),
    )

    p_right = right_cell.paragraphs[0]
    p_right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_right.paragraph_format.line_spacing = 1.3
    _add_formatted_runs(
        p_right,
        "**Submitted By:**\n"
        "[STUDENT NAME]\n"
        "Roll / Reg. No.: [ROLL NO]\n"
        "[BRANCH], [SEMESTER]\n"
        "[UNIVERSITY], [CITY]",
        font_size=11.5,
        steel_phrases=("[STUDENT NAME]", "[UNIVERSITY]"),
    )


def _build_certificate_page(doc: docx.Document) -> None:
    _add_chapter_title(doc, "CERTIFICATE", page_break=True)
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(12)

    cert_text = (
        'On the basis of the declaration submitted by [STUDENT NAME], student of [BRANCH], '
        'Registration Number [ROLL NO], [SEMESTER] from [UNIVERSITY], I hereby certify that the '
        'project on **"AgriMind: Crop Health and Irrigation Advisor"** is submitted to the '
        'Department of Electronics and Communication Engineering, IIIT Allahabad, Prayagraj, '
        'Uttar Pradesh, in partial fulfilment of the requirement for the award of the degree of '
        'Bachelor of Technology, as a faithful record of work carried out by [him/her] under my '
        'guidance and supervision from [START DATE] to [END DATE] ([DURATION]).'
    )
    _add_body_paragraph(
        doc,
        cert_text,
        steel_phrases=(
            "[STUDENT NAME]",
            "[UNIVERSITY]",
            "Department of Electronics and Communication Engineering",
            "IIIT Allahabad",
        ),
        space_after=48.0,
    )

    p_sig = doc.add_paragraph()
    p_sig.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_sig.paragraph_format.line_spacing = 1.4
    _add_formatted_runs(
        p_sig,
        "\n\n_____________________________\n"
        "**Dr. Surya Prakash**\n"
        "Department of ECE, IIIT Allahabad\n"
        "Date: [DATE]",
        font_size=12.0,
        steel_phrases=("Dr. Surya Prakash", "IIIT Allahabad"),
    )


def _build_acknowledgement_page(doc: docx.Document) -> None:
    _add_chapter_title(doc, "ACKNOWLEDGEMENT", page_break=True)

    steel = (
        "Dr. Surya Prakash",
        "IIIT Allahabad",
        "Department of Electronics and Communication Engineering",
        "friends",
        "family",
        "[STUDENT NAME]",
        "[UNIVERSITY]",
    )
    paragraphs = [
        "I express my sincere gratitude to my project supervisor, Dr. Surya Prakash, Department of Electronics and Communication Engineering, IIIT Allahabad, for his invaluable guidance, insightful technical feedback, and continuous encouragement throughout the design and verification of AgriMind.",
        "I am deeply thankful to IIIT Allahabad and the Department of Electronics and Communication Engineering for providing an inspiring research environment, institutional resources, and the opportunity to undertake this internship project.",
        "I extend warm thanks to my friends and peers for their constructive discussions, collaborative testing, and helpful review comments during iterative system development.",
        "I am forever grateful to my family for their unwavering patience, moral support, and encouragement throughout my academic journey at [UNIVERSITY].",
        "Finally, I acknowledge the open-source maintainers and dataset contributors behind PyTorch, torchvision, scikit-learn, XGBoost, Gymnasium, Stable-Baselines3, FAISS, Sentence-Transformers, LangGraph, Groq, Streamlit, and Kaggle for making reproducible research tooling openly accessible.",
    ]
    for para in paragraphs:
        _add_body_paragraph(doc, para, steel_phrases=steel, space_after=10.0)

    p_sign = doc.add_paragraph()
    p_sign.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_sign.paragraph_format.space_before = Pt(24)
    p_sign.paragraph_format.line_spacing = 1.35
    _add_formatted_runs(
        p_sign,
        "**[STUDENT NAME]**\n"
        "Reg. No.: [ROLL NO]\n"
        "[BRANCH], [UNIVERSITY]",
        font_size=12.0,
        steel_phrases=("[STUDENT NAME]", "[UNIVERSITY]"),
    )


# ---------------------------------------------------------------------------
# Markdown Chapter Parser
# ---------------------------------------------------------------------------

def _render_markdown_chapter(
    doc: docx.Document,
    md_path: Path,
    counters: dict[str, int],
    page_break: bool = True,
) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        # H1 Chapter Title
        if line.startswith("# "):
            _add_chapter_title(doc, line[2:].strip(), page_break=page_break)
            i += 1
            continue

        # H2 / H3 Subheadings
        if line.startswith("## "):
            heading_txt = line[3:].strip()
            underline = False
            if heading_txt.endswith("{underline}"):
                heading_txt = heading_txt.replace("{underline}", "").strip()
                underline = True
            _add_subheading(doc, heading_txt, level=2, underline=underline)
            i += 1
            continue

        if line.startswith("### "):
            _add_subheading(doc, line[4:].strip(), level=3, underline=False)
            i += 1
            continue

        # Figure directive: [[FIGURE: filename | caption]]
        if line.startswith("[[FIGURE:"):
            inner = line[len("[[FIGURE:") : -2].strip()
            fname, cap = [part.strip() for part in inner.split("|", 1)]
            counters["fig"] += 1
            _add_figure(doc, fname, cap, counters["fig"])
            i += 1
            continue

        # Markdown Table
        if line.startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            # Check optional "Table N: ..." line immediately after
            caption = None
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and re.match(r"^Table\s+\d+:", lines[i].strip()):
                caption = re.sub(r"^Table\s+\d+:\s*", "", lines[i].strip())
                i += 1

            parsed_rows = [
                [c.strip() for c in row.strip("|").split("|")]
                for row in tbl_lines
            ]
            headers = parsed_rows[0]
            body_rows = [
                r for r in parsed_rows[1:]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)
            ]
            counters["table"] += 1
            # Compute balanced column widths totaling ~16.6 cm
            ncols = len(headers)
            col_widths = [round(16.6 / ncols, 2)] * ncols
            if ncols == 2:
                col_widths = [5.2, 11.4]
            elif ncols == 4:
                col_widths = [4.2, 4.8, 3.2, 4.4]
            _add_styled_table(
                doc,
                headers=headers,
                rows=body_rows,
                caption=caption,
                table_num=counters["table"],
                col_widths_cm=col_widths,
                font_size=9.5 if ncols >= 5 else 10.0,
            )
            continue

        # Bold-colon labels like "Features:" / "Benefits:" / "Functionalities:" / "Summary:"
        if line in {"Features:", "Benefits:", "Functionalities:", "Summary:"}:
            p_lbl = doc.add_paragraph()
            p_lbl.paragraph_format.space_before = Pt(5)
            p_lbl.paragraph_format.space_after = Pt(2)
            p_lbl.paragraph_format.keep_with_next = True
            r_lbl = p_lbl.add_run(line)
            r_lbl.font.name = BODY_FONT
            r_lbl.font.size = Pt(12)
            r_lbl.bold = True
            r_lbl.font.color.rgb = TEAL_RGB
            i += 1
            continue

        # Bullet list
        if line.startswith("- "):
            _add_bullet_paragraph(doc, line[2:].strip())
            i += 1
            continue

        # Numbered list
        num_match = re.match(r"^(\d+)\.\s+(.*)$", line)
        if num_match:
            _add_numbered_item(doc, num_match.group(1), num_match.group(2).strip())
            i += 1
            continue

        # Normal paragraph (keep_with_next if immediately followed by a figure)
        next_nonempty = ""
        for j in range(i + 1, len(lines)):
            if lines[j].strip():
                next_nonempty = lines[j].strip()
                break
        p_body = _add_body_paragraph(doc, line)
        if next_nonempty.startswith("[[FIGURE:"):
            p_body.paragraph_format.keep_with_next = True
        i += 1


# ---------------------------------------------------------------------------
# Document Assembly, Word COM PDF Export & TOC Convergence
# ---------------------------------------------------------------------------

def build_docx(toc_pages: dict[str, str] | None = None) -> None:
    doc = docx.Document()

    # Base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK_RGB

    # Section 1: Front Matter (no page numbers)
    sec1 = doc.sections[0]
    _configure_section_a4_and_border(sec1)
    sec1.footer.is_linked_to_previous = False

    counters = {"fig": 0, "table": 0}

    _build_cover_page(doc)
    _build_certificate_page(doc)
    _build_acknowledgement_page(doc)
    _render_markdown_chapter(doc, CONTENT_DIR / "01_about_iiita.md", counters, page_break=True)
    _render_markdown_chapter(doc, CONTENT_DIR / "02_abstract.md", counters, page_break=True)

    # Table of Contents
    _add_chapter_title(doc, "TABLE OF CONTENTS", page_break=True)
    toc_rows = []
    for sl_no, title, _ in CHAPTER_FILES:
        pg = (toc_pages or {}).get(title, "...")
        toc_rows.append([sl_no, title, pg])
    _add_styled_table(
        doc,
        headers=["Sl. No.", "Title", "Page No."],
        rows=toc_rows,
        col_widths_cm=[2.0, 11.8, 2.8],
        font_size=11.0,
    )

    # Section 2: Numbered Chapters (page numbers start at 1 on Executive Summary)
    sec2 = doc.add_section()
    _configure_section_a4_and_border(sec2)
    _restart_page_numbering(sec2, start=1)
    _add_page_number_footer(sec2)

    for idx, (sl_no, title, fname) in enumerate(CHAPTER_FILES):
        _render_markdown_chapter(
            doc,
            CONTENT_DIR / fname,
            counters,
            page_break=(idx > 0),  # Section break already moves to a new page for Chapter 1
        )

    doc.save(DOCX_PATH)
    print(f"Saved DOCX: {DOCX_PATH} (Figures={counters['fig']}, Tables={counters['table']})")


def export_pdf_via_word(docx_path: Path, pdf_path: Path) -> None:
    """Use installed Microsoft Word COM automation for exact DOCX->PDF conversion."""
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        wb = word.Documents.Open(str(docx_path.resolve()), ReadOnly=True)
        # Update all fields (PAGE fields in footer)
        wb.Fields.Update()
        # 17 = wdExportFormatPDF
        wb.ExportAsFixedFormat(
            OutputFileName=str(pdf_path.resolve()),
            ExportFormat=17,
            OptimizeFor=0,
            CreateBookmarks=1,
        )
        wb.Close(False)
    finally:
        word.Quit()
    time.sleep(0.5)
    print(f"Exported PDF: {pdf_path}")


def extract_toc_and_audit(pdf_path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Extract logical footer page numbers for each chapter and collect placeholder locations."""
    pdf = fitz.open(str(pdf_path))
    toc_pages: dict[str, str] = {}
    placeholder_hits: list[dict[str, Any]] = []
    blank_pages: list[int] = []

    for page_idx in range(len(pdf)):
        text = pdf[page_idx].get_text("text")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            blank_pages.append(page_idx + 1)

        # Parse "Page | N" footer if present
        m_pg = re.search(r"Page\s*\|\s*(\d+)", text)
        logical_page = m_pg.group(1) if m_pg else f"Front-{page_idx + 1}"

        # Ignore TOC page itself when locating chapter titles
        is_toc_page = "TABLE OF CONTENTS" in text and "Sl. No." in text
        norm_text = re.sub(r"\s+", " ", text).upper()
        if not is_toc_page and m_pg:
            for sl_no, title, _ in CHAPTER_FILES:
                expected_heading = f"CHAPTER {sl_no}: {title}"
                if expected_heading in norm_text and title not in toc_pages:
                    toc_pages[title] = logical_page

        # Collect placeholders & [VERIFY] / [CITE]
        for match in _PLACEHOLDER_PATTERN.finditer(text):
            clean_tok = re.sub(r"\s+", " ", match.group(1)).strip()
            placeholder_hits.append(
                {
                    "token": clean_tok,
                    "pdf_page": page_idx + 1,
                    "report_page": logical_page,
                }
            )

    info = {
        "total_pdf_pages": len(pdf),
        "numbered_pages": sum(1 for i in range(len(pdf)) if re.search(r"Page\s*\|\s*\d+", pdf[i].get_text("text"))),
        "front_matter_pages": sum(1 for i in range(len(pdf)) if not re.search(r"Page\s*\|\s*\d+", pdf[i].get_text("text"))),
        "blank_pages": blank_pages,
        "placeholders": placeholder_hits,
    }
    pdf.close()
    return toc_pages, info


def render_pdf_pages_to_png(pdf_path: Path, out_dir: Path, dpi: int = 120) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    pdf = fitz.open(str(pdf_path))
    paths: list[Path] = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for i, page in enumerate(pdf):
        pix = page.get_pixmap(matrix=mat)
        out_p = out_dir / f"page_{i + 1:02d}.png"
        pix.save(str(out_p))
        paths.append(out_p)
    pdf.close()
    return paths


def write_placeholders_md(audit_info: dict[str, Any]) -> None:
    grouped: dict[str, list[str]] = {}
    for item in audit_info["placeholders"]:
        tok = item["token"]
        loc = f"PDF p.{item['pdf_page']} ({item['report_page']})"
        grouped.setdefault(tok, [])
        if loc not in grouped[tok]:
            grouped[tok].append(loc)

    lines = [
        "# Report Placeholders, `[VERIFY]` and `[CITE]` Items",
        "",
        "Every item below is highlighted in yellow in `AgriMind_Internship_Report.docx`.",
        "",
        "| Placeholder / Tag | Type | Occurrences (PDF Page & Report Page) |",
        "|---|---|---|",
    ]
    for tok, locs in grouped.items():
        if tok.startswith("[VERIFY"):
            kind = "Institutional / Guide Verification"
        elif tok.startswith("[CITE"):
            kind = "Academic Citation Needed"
        elif tok.startswith("[Insert"):
            kind = "Logo / Photo Asset"
        else:
            kind = "Student / Internship Metadata"
        lines.append(f"| `{tok}` | {kind} | {', '.join(locs)} |")

    (REPORT_DIR / "PLACEHOLDERS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    toc_pages: dict[str, str] = {}
    audit_info: dict[str, Any] = {}

    for iteration in range(1, 4):
        build_docx(toc_pages)
        export_pdf_via_word(DOCX_PATH, PDF_PATH)
        new_toc, audit_info = extract_toc_and_audit(PDF_PATH)
        print(f"Pass {iteration} TOC:", new_toc)
        if new_toc == toc_pages and len(new_toc) == len(CHAPTER_FILES):
            break
        toc_pages = new_toc

    write_placeholders_md(audit_info)
    pngs = render_pdf_pages_to_png(PDF_PATH, PAGES_PNG_DIR, dpi=120)
    print(
        f"Build complete: {audit_info['total_pdf_pages']} total pages "
        f"({audit_info['front_matter_pages']} front-matter, {audit_info['numbered_pages']} numbered), "
        f"blank_pages={audit_info['blank_pages']}, rendered {len(pngs)} page previews."
    )
    (REPORT_DIR / "build_summary.json").write_text(
        json.dumps({"toc_pages": toc_pages, **audit_info}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

