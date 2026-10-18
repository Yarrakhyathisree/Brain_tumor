"""Build the MRI-to-Insight Word manuscript from manuscript.md."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports" / "manuscript_q1" / "manuscript.md"
FIG = ROOT / "reports" / "manuscript_q1" / "figures"
OUT = ROOT / "reports" / "manuscript_q1" / "MRI_to_Insight_Q1_manuscript.docx"

NAVY = RGBColor(0x1F, 0x4E, 0x79)


def _set_run_font(run, name="Times New Roman", size=12, bold=False, italic=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _paragraph_format(p, after=8, before=0, align=None, line=1.15):
    pf = p.paragraph_format
    pf.space_after = Pt(after)
    pf.space_before = Pt(before)
    pf.line_spacing = line
    if align is not None:
        p.alignment = align


def _shade_cell(cell, hex_color: str) -> None:
    tc = cell._tePr if hasattr(cell, "_tePr") else cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def _set_cell_border(cell) -> None:
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "BFCBD9")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def add_page_number(paragraph) -> None:
    run1 = paragraph.add_run("MRI-to-Insight  ·  page ")
    _set_run_font(run1, size=9, color=RGBColor(0x55, 0x55, 0x55))
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run2 = paragraph.add_run()
    _set_run_font(run2, size=9, color=RGBColor(0x55, 0x55, 0x55))
    run2._r.append(fld_begin)
    run2._r.append(instr)
    run2._r.append(fld_end)


def add_text_with_citations(paragraph, text, size=12, italic=False, bold=False):
    parts = re.split(r"(\[\d+(?:[,\s–\-]+\d+)*\])", text)
    for part in parts:
        if not part:
            continue
        run = paragraph.add_run(part)
        _set_run_font(run, size=size, italic=italic, bold=bold)


def _take_next(lines, i):
    i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        raise RuntimeError("Marker without following text")
    return lines[i].strip(), i + 1


def parse_blocks(text: str) -> list[tuple]:
    lines = text.splitlines()
    blocks = []
    i = 0
    markers = {
        "# TITLE": "title",
        "# SUBTITLE": "subtitle",
        "# AUTHORS": "authors",
        "# KEYWORDS": "keywords",
    }
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line in markers:
            text_line, i = _take_next(lines, i)
            blocks.append((markers[line], text_line))
            continue
        if line == "# ABSTRACT":
            blocks.append(("h1", "Abstract"))
            i += 1
            continue
        if line == "# H1":
            text_line, i = _take_next(lines, i)
            blocks.append(("h1", text_line))
            continue
        if line == "## H2":
            text_line, i = _take_next(lines, i)
            blocks.append(("h2", text_line))
            continue
        if line.startswith("![") and "](" in line and line.endswith(")"):
            cap, fname = re.match(r"!\[(.*)\]\((.*)\)", line).groups()
            blocks.append(("fig", fname, cap))
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            blocks.append(("table", rows))
            continue
        if line.startswith("EQ. "):
            blocks.append(("eq", line[4:].strip()))
            i += 1
            continue
        # paragraph, possibly with a label prefix like "Background. "
        blocks.append(("p", line.strip()))
        i += 1
    return blocks


def build() -> None:
    raw = SRC.read_text(encoding="utf-8")
    blocks = parse_blocks(raw)
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.8)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = header.add_run("Research manuscript  ·  not for clinical use")
    _set_run_font(hr, size=9, italic=True, color=RGBColor(0x66, 0x66, 0x66))

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    pending_caption = None  # table caption is the paragraph immediately before a table if it starts with "Table"

    def add_body(text: str):
        p = doc.add_paragraph()
        _paragraph_format(p, after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        p.paragraph_format.first_line_indent = Cm(0.75)
        add_text_with_citations(p, text)
        return p

    i = 0
    while i < len(blocks):
        kind = blocks[i][0]
        if kind == "title":
            p = doc.add_paragraph()
            _paragraph_format(p, after=6, before=0, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.1)
            run = p.add_run(blocks[i][1])
            _set_run_font(run, size=18, bold=True, color=NAVY)
        elif kind == "subtitle":
            p = doc.add_paragraph()
            _paragraph_format(p, after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
            run = p.add_run(blocks[i][1])
            _set_run_font(run, size=12, italic=True, color=RGBColor(0x33, 0x33, 0x33))
        elif kind == "authors":
            p = doc.add_paragraph()
            _paragraph_format(p, after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
            run = p.add_run(blocks[i][1])
            _set_run_font(run, size=11, italic=True)
        elif kind == "keywords":
            p = doc.add_paragraph()
            _paragraph_format(p, after=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            lab = p.add_run("Keywords. ")
            _set_run_font(lab, size=12, bold=True)
            run = p.add_run(blocks[i][1])
            _set_run_font(run, size=12, italic=True)
        elif kind == "h1":
            p = doc.add_paragraph()
            _paragraph_format(p, before=16, after=8, align=WD_ALIGN_PARAGRAPH.LEFT)
            run = p.add_run(blocks[i][1])
            _set_run_font(run, size=14, bold=True, color=NAVY)
        elif kind == "h2":
            p = doc.add_paragraph()
            _paragraph_format(p, before=12, after=6, align=WD_ALIGN_PARAGRAPH.LEFT)
            run = p.add_run(blocks[i][1])
            _set_run_font(run, size=12, bold=True, color=NAVY)
        elif kind == "eq":
            p = doc.add_paragraph()
            _paragraph_format(p, before=4, after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
            run = p.add_run(blocks[i][1])
            _set_run_font(run, size=12, italic=False)
        elif kind == "fig":
            fname, cap = blocks[i][1], blocks[i][2]
            path = FIG / fname
            p = doc.add_paragraph()
            _paragraph_format(p, before=8, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.keep_with_next = True
            run = p.add_run()
            run.add_picture(str(path), width=Inches(6.2))
            cap_p = doc.add_paragraph()
            _paragraph_format(cap_p, before=2, after=10, align=WD_ALIGN_PARAGRAPH.LEFT)
            add_text_with_citations(cap_p, cap, size=10, italic=False)
            for r in cap_p.runs:
                r.italic = True
                r.font.size = Pt(10)
        elif kind == "table":
            rows = blocks[i][1]
            # Caption is the previous paragraph if it starts with Table
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.autofit = True
            for r_i, row in enumerate(rows):
                for c_i, val in enumerate(row):
                    cell = table.rows[r_i].cells[c_i]
                    cell.text = ""
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.space_after = Pt(2)
                    cp.paragraph_format.space_before = Pt(2)
                    run = cp.add_run(val)
                    _set_run_font(run, size=9, bold=(r_i == 0))
                    _set_cell_border(cell)
                    if r_i == 0:
                        _shade_cell(cell, "1F4E79")
                        run.font.color.rgb = RGBColor(255, 255, 255)
                    elif r_i % 2 == 0:
                        _shade_cell(cell, "F4F7FB")
            spacer = doc.add_paragraph()
            _paragraph_format(spacer, after=6)
        elif kind == "p":
            text = blocks[i][1]
            if text.startswith("Table "):
                p = doc.add_paragraph()
                _paragraph_format(p, before=10, after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
                p.paragraph_format.keep_with_next = True
                add_text_with_citations(p, text, size=10, bold=True)
                for r in p.runs:
                    r.bold = True
                    r.font.size = Pt(10)
                    r.italic = False
            elif text.startswith("Background.") or text.startswith("Methods.") or text.startswith("Results.") or text.startswith("Conclusions."):
                p = doc.add_paragraph()
                _paragraph_format(p, after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
                label, rest = text.split(" ", 1)
                lab = p.add_run(label + " ")
                _set_run_font(lab, size=12, bold=True)
                add_text_with_citations(p, rest)
            else:
                add_body(text)
        i += 1

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
