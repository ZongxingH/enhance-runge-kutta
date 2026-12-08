"""Build editable, single-column JCS Word submission files from the Markdown sources."""

from __future__ import annotations

import difflib
import html
import re
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree
from PIL import Image, ImageDraw, ImageFont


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
                paragraph.add_run(SIMPLE_MATH[value])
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


def draw_flowchart(path: Path):
    image = Image.new("RGB", (4200, 1900), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 78)
    bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 82)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 66)
    blue, orange, gray = "#184A75", "#B7651A", "#404040"
    boxes = [
        ((130, 270, 920, 690), ["Input state", "v_n"]),
        ((1140, 270, 1930, 690), ["RK residual", "+ boundary loss"]),
        ((2150, 270, 2940, 690), ["Adam training", "gradient if selected"]),
        ((3160, 270, 4040, 690), ["L-BFGS", "base loss"]),
    ]
    for rect, lines in boxes:
        draw.rounded_rectangle(rect, radius=30, fill="#F5F8FB", outline=blue, width=9)
        for j, line in enumerate(lines):
            f = bold if j == 0 else font
            box = draw.textbbox((0, 0), line, font=f)
            draw.text(((rect[0] + rect[2] - (box[2] - box[0])) / 2, rect[1] + 90 + j * 120), line, font=f, fill=gray)
    for x0, x1 in [(920, 1140), (1930, 2150), (2940, 3160)]:
        draw.line((x0 + 16, 480, x1 - 35, 480), fill=blue, width=16)
        draw.polygon([(x1 - 35, 442), (x1 + 5, 480), (x1 - 35, 518)], fill=blue)
    draw.rounded_rectangle((1240, 1050, 3080, 1450), radius=34, fill="#FFF9F2", outline=orange, width=9)
    for j, line in enumerate(["Terminal prediction u_(n+1)", "and inherited network weights"]):
        box = draw.textbbox((0, 0), line, font=bold if j == 0 else font)
        draw.text((2160 - (box[2] - box[0]) / 2, 1145 + j * 115), line, font=bold if j == 0 else font, fill=gray)
    draw.line((3600, 690, 3600, 1240, 3090, 1240), fill=orange, width=15, joint="curve")
    draw.polygon([(3090, 1200), (3045, 1240), (3090, 1280)], fill=orange)
    draw.line((1240, 1240, 520, 1240, 520, 710), fill=orange, width=15, joint="curve")
    draw.polygon([(480, 720), (520, 675), (560, 720)], fill=orange)
    draw.text((190, 1580), "The next interval uses the preceding terminal prediction as its input label.", font=small, fill=gray)
    image.save(path, dpi=(600, 600))


def draw_proxy(path: Path):
    source = (HERE / "Journal-of-Computational-Science-supplementary.md").read_text()
    matches = re.findall(r"^\| (42|3407|2024) \| ([234]) \| ([0-9.]+) \| ([0-9.]+) \|", source, re.M)
    if len(matches) != 9:
        raise ValueError("Expected nine proxy observations in Supplementary Table S8")
    image = Image.new("RGB", (4200, 3450), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 96)
    bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 118)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 80)
    left, top, right, bottom = 650, 420, 3750, 2840
    low, high = 0.0, 0.045
    sx = lambda value: left + (value - low) / (high - low) * (right - left)
    sy = lambda value: bottom - (value - low) / (high - low) * (bottom - top)
    for index in range(0, 10):
        value = index * 0.005
        x, y = sx(value), sy(value)
        draw.line((x, top, x, bottom), fill="#E5E5E5", width=4)
        draw.line((left, y, right, y), fill="#E5E5E5", width=4)
        if index % 2 == 0:
            label = f"{value:.3f}"
            draw.text((x - 90, bottom + 45), label, font=small, fill="#303030")
            draw.text((left - 260, y - 42), label, font=small, fill="#303030")
    draw.rectangle((left, top, right, bottom), outline="#202020", width=8)
    step = 34
    for x in range(left, right - step, step * 2):
        draw.line((x, sy((x - left) / (right - left) * high), x + step, sy((x + step - left) / (right - left) * high)), fill="#777777", width=6)
    colors = {2: "#806D63", 3: "#C2423B", 4: "#2875A4"}
    def marker(x, y, interval, radius=45):
        if interval == 2:
            draw.rectangle((x - radius, y - radius, x + radius, y + radius), fill=colors[interval], outline="white", width=7)
        elif interval == 3:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=colors[interval], outline="white", width=7)
        else:
            draw.polygon([(x, y - radius), (x - radius, y + radius), (x + radius, y + radius)], fill=colors[interval])
    for _, interval, observed, proxy in matches:
        x, y = sx(float(proxy)), sy(float(observed))
        marker(x, y, int(interval))
    title = "Burgers local error proxy (n = 9, Spearman rho = 0.917)"
    bbox = draw.textbbox((0, 0), title, font=bold)
    draw.text(((4200 - bbox[2]) / 2, 110), title, font=bold, fill="#202020")
    x_label = "Exact-input output error"
    bbox = draw.textbbox((0, 0), x_label, font=font)
    draw.text(((4200 - bbox[2]) / 2, 3170), x_label, font=font, fill="#202020")
    y_text = Image.new("RGBA", (2600, 140), (255, 255, 255, 0))
    ImageDraw.Draw(y_text).text((0, 0), "Autoregressive next-step error", font=font, fill="#202020")
    y_text = y_text.rotate(90, expand=True)
    image.paste(y_text.convert("RGB"), (60, 420), y_text.getchannel("A"))
    for index, (label, interval) in enumerate([("early", 2), ("key", 3), ("late", 4)]):
        y = 560 + index * 125
        marker(860, y + 37, interval, 38)
        draw.text((930, y - 12), label, font=font, fill="#202020")
    image.save(path, dpi=(600, 600))


def figures_from_source(source: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_flowchart(FIGURES / "Figure_1.png")
    draw_proxy(FIGURES / "Figure_8.png")
    found = {}
    for match in re.finditer(r"!\[Figure (\d+)[^]]*\]\(([^)]+)\)", source):
        number = int(match.group(1))
        target = FIGURES / f"Figure_{number}.png"
        if number not in {1, 8}:
            shutil.copy2((HERE / match.group(2)).resolve(), target)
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
        doc.add_paragraph(item, "List Bullet")
    output = OUT / "Highlights.docx"
    doc.save(output)
    return output


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for file in [build_main(), build_supplement(), build_highlights()]:
        print(file)
