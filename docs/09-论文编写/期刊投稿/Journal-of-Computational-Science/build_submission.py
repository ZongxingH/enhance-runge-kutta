"""Build editable, single-column JCS Word submission files from the Markdown sources."""

from __future__ import annotations

import difflib
import html
import re
import sys
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor
from lxml import etree
from PIL import Image


HERE = Path(__file__).resolve().parent
OUT = HERE / "submission"
FIGURES = OUT / "figures"
sys.path.insert(0, str(HERE.parent / "计算力学学报"))
from 公式转换 import MATHML, add_child, element  # noqa: E402


HEADERS = {
    1: ["Equation and setting", "Points per interval", "First interval Adam / L-BFGS maxima", "Later interval Adam / L-BFGS maxima", "Runs"],
    2: ["Comparison group", "Intervention interval", "Change from baseline"],
    3: ["Run ID", "Predicted state + inherited weights", "Predicted state + reinitialized weights", "Reference state + inherited weights", "Reference state + reinitialized weights"],
    4: ["Run ID", "Early", "Key", "Late"],
    5: ["Run ID", "Baseline area", "Key-gradient area", "Extra-optimization area", "Baseline endpoint", "Key-gradient endpoint", "Extra-optimization endpoint"],
    6: ["Viscosity", "Trigger interval in all three runs", "Mean gradient area improvement", "Mean extra-optimization area improvement", "Runs improved by gradient"],
    7: ["Equation", "Intervention", "Area-improvement directions", "Endpoint-improvement directions", "Supported conclusion"],
    8: ["Run ID", "Trigger interval", "Baseline endpoint", "Gradient endpoint", "Extra-training endpoint", "Gradient area improvement/%", "Extra-training area improvement/%"],
    9: ["Constraint", "Mean endpoint error", "Mean window area", "Endpoint improvement/%", "Area improvement/%", "Mean time/h"],
    10: ["Equation", "Run ID", "SR-PINN-RK endpoint", "dtPINN sequential endpoint", "dtPINN full-domain endpoint", "dtPINN sequential area", "dtPINN full-domain area"],
}

SPECIAL_ROWS = {
    2: [
        ["Original baseline", "None", "Keep the baseline training settings"],
        ["Early gradient", "2, 0.3→0.4", "Add the gradient term during Adam in this interval only"],
        ["Key gradient", "3, 0.4→0.5", "Add the gradient term during Adam in this interval only"],
        ["Late gradient", "4, 0.5→0.6", "Add the gradient term during Adam in this interval only"],
        ["Extra ordinary optimization", "3, 0.4→0.5", "No gradient term; increase this interval's Adam maximum to 8000"],
    ],
    7: [
        ["Allen-Cahn", "Gradient / extra optimization", "Both 3/5", "Both 3/5", "No stable winner at the fixed interval"],
        ["Heat", "Forced gradient", "2/3; mean about 0.06%", "2/3; mean about 1.30%", "Near-zero, unstable benefit"],
        ["Heat", "Forced extra optimization", "2/3; mean -5.36%", "1/3; mean -2.74%", "No stable benefit"],
    ],
}


def math_xml(tex: str):
    tex = tex.strip()
    key = tex if tex in MATHML else difflib.get_close_matches(tex, MATHML, n=1, cutoff=0.70)[0]
    if key != tex and difflib.SequenceMatcher(None, tex, key).ratio() < 0.70:
        raise ValueError(f"MathML match too weak: {tex}")
    root = etree.fromstring(MATHML[key].encode())
    for node in root.xpath('//*[local-name()="mtext"]'):
        if node.text and "Burgers 与热方程" in node.text:
            node.text = "Burgers and heat (zero Dirichlet boundary)"
        elif node.text and "Allen-Cahn（周期边界）" in node.text:
            node.text = "Allen-Cahn (periodic boundary)"
    result = element("oMath")
    add_child(result, root)
    return result


SIMPLE_MATH = {
    "(A_{\\mathrm{base}}-A_{\\mathrm{arm}})/A_{\\mathrm{base}}": "(A_base - A_arm)/A_base",
    "1\\!-50\\!-50\\!-50\\!-51": "1-50-50-50-51",
    "5\\times10^{-5}": "5 × 10⁻⁵",
    "L_2": "L₂",
    "b^\\mathsf{T}": "bᵀ",
    "t_k": "tₖ",
    "0.005/\\pi": "0.005/π",
    "0.02/\\pi": "0.02/π",
    "10^{-4}": "10⁻⁴",
    "C_2": "C₂",
    "C_3": "C₃",
    "C_n": "Cₙ",
    "C_n\\ge0.40": "Cₙ ≥ 0.40",
    "M_{\\eta}": "M_η",
    "M_{\\eta}=\\|\\eta_n\\|": "M_η = ||ηₙ||",
    "M_{\\rm state}": "M_state",
    "M_{\\rm state}=M_{\\eta}+\\bar L_{u,n}\\|e_n\\|": "M_state = M_η + L̄ᵤ,ₙ ||eₙ||",
    "M_{\\rm total}": "M_total",
    "M_{\\rm total}=M_{\\rm state}+P_n": "M_total = M_state + Pₙ",
    "P_n": "Pₙ",
    "S_2": "S₂",
    "S_3": "S₃",
    "S_n": "Sₙ",
    "S_n=\\max_x|\\partial_x\\hat u_n|": "Sₙ = maxₓ|∂ₓûₙ|",
    "S_n\\ge50": "Sₙ ≥ 50",
    "\\bar L_{u,n}": "L̄ᵤ,ₙ",
    "t=0.2": "t = 0.2",
    "t=0.5\\to0.6": "t = 0.5 → 0.6",
    "t=0.6": "t = 0.6",
    "t=0.9": "t = 0.9",
}

INLINE = re.compile(r"(\$[^$\n]+\$|\*\*[^*]+\*\*|\*[^*]+\*|\[[^]]+\]\([^)]+\))")
SUBSCRIPT_CHARS = {"₂": "2", "₃": "3", "ₖ": "k", "ₙ": "n", "ₓ": "x", "ᵤ": "u"}
SUPERSCRIPT_CHARS = {"⁻": "−", "⁴": "4", "⁵": "5", "ᵀ": "T"}


def add_simple_math(paragraph, value: str):
    """Use Word character formatting instead of font-dependent Unicode scripts."""
    parts = []
    i = 0
    while i < len(value):
        char = value[i]
        if char == "_" and i + 1 < len(value) and re.match(r"[A-Za-zη]", value[i + 1]):
            match = re.match(r"[A-Za-zη]+", value[i + 1:])
            parts.append((match.group(), "subscript"))
            i += len(match.group()) + 1
        elif char in SUBSCRIPT_CHARS:
            parts.append((SUBSCRIPT_CHARS[char], "subscript"))
            i += 1
        elif char in SUPERSCRIPT_CHARS:
            parts.append((SUPERSCRIPT_CHARS[char], "superscript"))
            i += 1
        else:
            parts.append((char, "normal"))
            i += 1
    for piece, position in parts:
        if paragraph.runs and position == "normal" and not paragraph.runs[-1].font.subscript and not paragraph.runs[-1].font.superscript:
            paragraph.runs[-1].text += piece
        else:
            run = paragraph.add_run(piece)
            if position == "subscript":
                run.font.subscript = True
            elif position == "superscript":
                run.font.superscript = True


def add_hyperlink(paragraph, label: str, url: str):
    relation = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relation)
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    link.append(run)
    paragraph._p.append(link)


def add_inline(paragraph, source: str):
    source = html.unescape(source).replace("\u00a0", " ").strip()
    whole_bold = source.startswith("**") and source.endswith("**")
    if whole_bold:
        source = source[2:-2]
    for part in INLINE.split(source):
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            value = part[1:-1]
            if value in SIMPLE_MATH:
                add_simple_math(paragraph, SIMPLE_MATH[value])
            elif value in MATHML:
                paragraph._p.append(math_xml(value))
            else:
                raise KeyError(f"No inline math rendering for {value!r}")
        elif part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and part.endswith("*"):
            paragraph.add_run(part[1:-1]).italic = True
        elif part.startswith("[") and "](" in part:
            label, url = part[1:-1].split("](", 1)
            if url.startswith(("https://", "http://")):
                add_hyperlink(paragraph, label, url)
            else:
                paragraph.add_run(f"{label} ({url})").bold = whole_bold
        else:
            paragraph.add_run(part).bold = whole_bold


def base_document():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.82)
    section.bottom_margin = Inches(0.82)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)
    styles = doc.styles
    for name, size, bold in [("Normal", 10, False), ("Title", 15, True), ("Heading 1", 12, True), ("Heading 2", 10.5, True), ("Caption", 9, False)]:
        style = styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = bold
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_after = Pt(5 if name == "Normal" else 8)
        style.paragraph_format.line_spacing = 1.15
    title_ppr = styles["Title"].element.get_or_add_pPr()
    border = title_ppr.find(qn("w:pBdr"))
    if border is not None:
        title_ppr.remove(border)
    section.footer.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    return doc


def set_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ["top", "bottom", "insideH"]:
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "5" if edge != "insideH" else "3")
        node.set(qn("w:color"), "777777")
        borders.append(node)
    tbl_pr.append(borders)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = True
    set_borders(table)
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        add_inline(cell.paragraphs[0], header)
        for run in cell.paragraphs[0].runs:
            run.bold = True
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    header_prop = OxmlElement("w:tblHeader")
    header_prop.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(header_prop)
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"Table row has {len(row)} cells, expected {len(headers)}: {row}")
        cells = table.add_row().cells
        for i, value in enumerate(row):
            p = cells[i].paragraphs[0]
            add_inline(p, value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(7.2 if len(headers) >= 7 else 8)
    for row in table.rows[:-1]:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def svg_rows(number: int, path: Path):
    if number in SPECIAL_ROWS:
        return SPECIAL_ROWS[number]
    groups = {}
    for node in etree.parse(str(path)).xpath('//*[local-name()="text"]'):
        y = float(node.get("y"))
        if y >= 75:
            groups.setdefault(y, []).append((float(node.get("x")), "".join(node.itertext())))
    rows = [[value for _, value in sorted(cells)] for _, cells in sorted(groups.items())]
    if any(len(row) != len(HEADERS[number]) for row in rows):
        raise ValueError(f"Table {number} has wrapped or missing cells: {rows}")
    return rows


def figures_from_source(source: str):
    found = {}
    for match in re.finditer(r"!\[Figure (\d+)[^]]*\]\(([^)]+)\)", source):
        number = int(match.group(1))
        target = FIGURES / f"Figure_{number}.png"
        vector = FIGURES / f"Figure_{number}.pdf"
        if not target.is_file() or not vector.is_file():
            raise FileNotFoundError(f"Missing rendered submission figure {number}; run render_submission_figures.py")
        found[number] = target
    if sorted(found) != list(range(1, 9)):
        raise ValueError(f"Expected Figures 1-8, found {sorted(found)}")
    return found


def build_main():
    path = HERE / "Journal-of-Computational-Science-manuscript.md"
    source = path.read_text()
    figures = figures_from_source(source)
    doc = base_document()
    lines = source.splitlines()
    i = 0
    math_count = 0
    table_count = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "$$":
            end = lines.index("$$", i + 1)
            tex = "\n".join(lines[i + 1:end])
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(5)
            p._p.append(math_xml(tex))
            tag = re.search(r"\\tag\{([^}]+)\}", tex)
            if tag:
                p.add_run(f"  ({tag.group(1)})")
            math_count += 1
            i = end + 1
            continue
        if line.startswith("# "):
            doc.add_paragraph(line[2:], "Title")
        elif line.startswith("## "):
            doc.add_paragraph(line[3:], "Heading 1")
        elif line.startswith("### "):
            doc.add_paragraph(line[4:], "Heading 2")
        elif line.startswith("![Table "):
            match = re.match(r"!\[Table (\d+)[^]]*\]\(([^)]+)\)", line)
            number = int(match.group(1))
            add_table(doc, HEADERS[number], svg_rows(number, (HERE / match.group(2)).resolve()))
            table_count += 1
        elif line.startswith("![Figure "):
            match = re.match(r"!\[Figure (\d+)[^]]*\]", line)
            number = int(match.group(1))
            with Image.open(figures[number]) as im:
                width, height = im.size
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(figures[number]), width=Inches(min(6.65, 6.65 * width / max(width, height))))
        elif line.startswith("|"):
            raise ValueError("Unexpected Markdown table in main manuscript")
        else:
            style = "Normal"
            if re.match(r"(?:Figure \d+\.|\*\*Table \d+\.)", line):
                style = "Caption"
            p = doc.add_paragraph(style=style)
            p.paragraph_format.keep_with_next = line.startswith("**Table ")
            if i + 1 < len(lines) and any(x.strip().startswith("![Table ") for x in lines[i + 1:i + 3]):
                p.paragraph_format.keep_with_next = True
            if line.startswith("- "):
                p.style = "List Bullet"
                line = line[2:]
            elif re.match(r"^\d+\. ", line):
                p.style = "List Number"
                line = re.sub(r"^\d+\. ", "", line)
            add_inline(p, line)
        i += 1
    if math_count != 18 or table_count != 10:
        raise ValueError(f"Unexpected formula/table count: {math_count}/{table_count}")
    output = OUT / "Manuscript.docx"
    doc.save(output)
    return output


def build_supplement():
    source = (HERE / "Journal-of-Computational-Science-supplementary.md").read_text()
    doc = base_document()
    lines = source.splitlines()
    i = 0
    tables = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            doc.add_paragraph(line[2:], "Title")
        elif line.startswith("**Table S"):
            p = doc.add_paragraph(style="Caption")
            add_inline(p, line)
            p.paragraph_format.keep_with_next = True
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            values = [[cell.strip() for cell in row.strip("|").split("|")] for row in block]
            if not all(re.fullmatch(r":?-{3,}:?", value) for value in values[1]):
                raise ValueError("Missing Markdown table divider")
            add_table(doc, values[0], values[2:])
            tables += 1
            continue
        else:
            p = doc.add_paragraph()
            add_inline(p, line)
            if i + 1 < len(lines) and any(x.strip().startswith("|") for x in lines[i + 1:i + 3]):
                p.paragraph_format.keep_with_next = True
        i += 1
    if tables != 11:
        raise ValueError(f"Expected 11 supplementary table blocks, found {tables}")
    output = OUT / "Supplementary_material.docx"
    doc.save(output)
    return output


def build_highlights():
    source = (HERE / "Journal-of-Computational-Science-highlights.md").read_text().splitlines()
    bullets = [line[2:] for line in source if line.startswith("- ")]
    if not 3 <= len(bullets) <= 5 or any(len(x) > 85 for x in bullets):
        raise ValueError("Highlights must have 3-5 bullets of at most 85 characters")
    doc = base_document()
    doc.add_paragraph("Highlights", "Title")
    for item in bullets:
        doc.add_paragraph(f"•  {item}")
    output = OUT / "Highlights.docx"
    doc.save(output)
    return output


def build_author_biography():
    source = (HERE / "Author-biography.md").read_text().splitlines()
    biography = " ".join(line.strip() for line in source if line.strip() and not line.startswith("#"))
    if not biography or len(biography.split()) > 100:
        raise ValueError("Author biography must be between 1 and 100 words")
    doc = base_document()
    doc.add_paragraph("Author biography", "Title")
    doc.add_paragraph(biography)
    output = OUT / "Author_biography.docx"
    doc.save(output)
    return output


def check_plain_text_glyphs(path: Path):
    with ZipFile(path) as archive:
        root = etree.fromstring(archive.read("word/document.xml"))
    unsafe = []
    for node in root.xpath('//*[local-name()="t"]'):
        if any(ancestor.tag.endswith("}oMath") for ancestor in node.iterancestors()):
            continue
        unsafe.extend(char for char in node.text or "" if 0x2070 <= ord(char) <= 0x209F or char in "ᵀᵤ")
    if unsafe:
        raise ValueError(f"Unsupported plain-text script glyphs in {path.name}: {sorted(set(unsafe))}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for file in [build_main(), build_supplement(), build_highlights(), build_author_biography()]:
        check_plain_text_glyphs(file)
        print(file)
