"""把中文主稿排成参考《计算力学学报》已刊论文的双栏 Word 工作稿。"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt
from 公式转换 import word_math


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "docs/09-论文编写/中文稿/2026-11-17-论文结构重写版.md"
FRONT = ROOT / "docs/09-论文编写/期刊投稿/计算力学学报/计算力学学报-投稿工作稿.md"
OUTPUT = ROOT / "docs/09-论文编写/期刊投稿/计算力学学报/计算力学学报-双栏投稿工作稿.docx"
ASSETS = Path("/private/tmp/jslxxb-word-assets")
ASSETS.mkdir(parents=True, exist_ok=True)

# Long displayed formulas are broken at operator boundaries for the narrow column.
DISPLAY_SPLITS = {
    3: [
        r"\rho_{n,i}(x;\theta,v_n)=U_i(x)+",
        r"\Delta t\sum_{j=1}^{q}\bar a_{ij}\mathcal{N}[U_j](x)-v_n(x),",
        r"i=1,\ldots,q+1.",
    ],
    5: [
        r"L_{b,n}=\sum_{i=1}^{q+1}[U_i(-1)^2+U_i(1)^2]",
        r"L_{b,n}=\sum_{i=1}^{q+1}[(U_i(-1)-U_i(1))^2",
        r"+(\partial_xU_i(-1)-\partial_xU_i(1))^2]",
    ],
    10: [
        r"L_{G,n}=\sum_{m=1}^{N_n}\sum_{i=1}^{q+1}",
        r"|\partial_x\rho_{n,i}(x_m;\theta,v_n)|^2,",
        r"L_n=L_{\mathrm{base},n}+w_G L_{G,n}.",
    ],
    14: [
        r"u_t+u u_x-\nu u_{xx}=0,",
        r"u(0,x)=-\sin(\pi x),",
        r"u(t,\pm1)=0.",
    ],
    15: [
        r"u_t-10^{-4}u_{xx}+5u^3-5u=0,",
        r"u(0,x)=x^2\cos(\pi x).",
    ],
    16: [
        r"u_t=0.01u_{xx},",
        r"u(0,x)=\sin(\pi x),\quad u(t,\pm1)=0.",
    ],
}


def set_font(style, name="Songti SC", size=8.7, bold=False):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = None
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.rFonts
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for key in ("ascii", "hAnsi", "eastAsia"):
        fonts.set(qn(f"w:{key}"), name)


def columns(section, number):
    sect = section._sectPr
    cols = sect.xpath("./w:cols")
    col = cols[0] if cols else OxmlElement("w:cols")
    col.set(qn("w:num"), str(number))
    col.set(qn("w:space"), "290")
    col.set(qn("w:equalWidth"), "1")
    if not cols:
        sect.append(col)


def set_page(section):
    section.page_width = Cm(17.33)
    section.page_height = Cm(26.44)
    section.left_margin = Cm(1.25)
    section.right_margin = Cm(1.25)
    section.top_margin = Cm(1.18)
    section.bottom_margin = Cm(1.25)
    section.header_distance = Cm(0.52)
    section.footer_distance = Cm(0.62)


def new_section(doc, number):
    s = doc.add_section(WD_SECTION_START.CONTINUOUS)
    set_page(s)
    columns(s, number)
    return s


def add_inline(paragraph, raw):
    """Keep prose editable and typeset inline mathematics without missing glyphs."""
    pattern = re.compile(r"(\[[^]]+\]\(https?://[^)]+\)|\$[^$]+\$|\*\*[^*]+\*\*|\[[0-9,\- ]+\])")
    for part in pattern.split(raw):
        if not part:
            continue
        link = re.fullmatch(r"\[([^]]+)\]\((https?://[^)]+)\)", part)
        if link:
            relation = paragraph.part.relate_to(link.group(2), RT.HYPERLINK, is_external=True)
            hyperlink = OxmlElement("w:hyperlink")
            hyperlink.set(qn("r:id"), relation)
            run = OxmlElement("w:r")
            text_node = OxmlElement("w:t")
            text_node.text = link.group(1)
            run.append(text_node)
            hyperlink.append(run)
            paragraph._p.append(hyperlink)
            continue
        if part.startswith("$") and part.endswith("$"):
            paragraph._p.append(word_math(part[1:-1]))
            continue
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
            continue
        run = paragraph.add_run(part)
        if re.fullmatch(r"\[[0-9,\- ]+\]", part):
            run.font.superscript = True


def clean_appendix_refs(text):
    """Remove references to appendix tables omitted from this Word version."""
    changes = {
        "各次结果见表 A2；": "",
        "（表 A3）": "",
        "（图 4、表 A7）": "（图 4）",
        "；绝对误差及面积见表 A7。": "。",
        "图中的 Run 1–3 与表 A7 的三行顺序对应。": "图中的 Run 1–3 对应三次先期运行。",
        "，各次运行的耗时见表 A4": "",
        "逐次面积改善率与耗时见表 A1。": "",
        "（表 A1）": "",
        "；各次运行的完整结果见附录表 A5": "",
        "各次运行结果见附录表 A6。": "",
        "（定义见附录表 A8）": "",
        "列于正文及附录 A": "列于正文，并可由项目仓库的逐次结果复算",
    }
    for before, after in changes.items():
        text = text.replace(before, after)
    return text


def figure_parts(path):
    """Reflow existing wide figure panels into readable single-column pieces."""
    from PIL import Image, ImageDraw, ImageFont

    name = path.name
    if "训练流程图" in name:
        target = ASSETS / "figure-1-single-column.png"
        canvas = Image.new("RGB", (900, 1700), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Songti.ttc", 29)
        labels = [
            "已知起点状态或上一段终点预测",
            "网络输出 RK 阶段值和终点值",
            "计算离散残差与边界损失",
            "Adam 训练；选中区间加入梯度项",
            "L-BFGS 优化基础损失",
            "输出终点状态并继承网络权重",
            "进入下一时间区间",
        ]
        for j, label in enumerate(labels):
            y0 = 60 + 230*j
            fill = (231, 238, 246) if j in (1, 2, 5) else (245, 244, 235)
            draw.rounded_rectangle((75, y0, 825, y0+150), radius=18, outline=(35, 48, 67), width=4, fill=fill)
            box = draw.textbbox((0, 0), label, font=font)
            draw.text(((900-(box[2]-box[0]))/2, y0+56), label, font=font, fill=(20, 28, 42))
            if j < len(labels)-1:
                draw.line((450, y0+155, 450, y0+210), fill=(35, 48, 67), width=5)
                draw.polygon([(436, y0+198), (464, y0+198), (450, y0+216)], fill=(35, 48, 67))
        canvas.save(target)
        return [target]

    boxes = None
    if "正式实验误差曲线" in name:
        boxes = [(0, 0, 720, 680), (710, 0, 1550, 680), (1535, 0, 2340, 680),
                 (320, 690, 1120, 1350), (1120, 690, 1990, 1350)]
    elif "八区间梯度时机扫描" in name:
        boxes = [(0, 0, 1620, 1080), (1680, 0, 3540, 1080)]
    elif "关键区间成本误差配对" in name:
        boxes = [(0, 0, 1560, 1260), (1560, 0, 3120, 1260)]
    elif "无参考解指标跨任务触发" in name:
        boxes = [(0, 0, 1425, 1005), (1425, 0, 2850, 1005),
                 (0, 1005, 1425, 2010), (1425, 1005, 2850, 2010)]
    elif "dtPINN正式对照误差曲线" in name:
        boxes = [(0, 0, 900, 720), (900, 0, 1800, 720)]
    if boxes is None:
        return [path]
    with Image.open(path) as image:
        out = []
        for j, box in enumerate(boxes, 1):
            target = ASSETS / f"{path.stem}-panel-{j}.png"
            image.crop(box).save(target)
            out.append(target)
        return out


def main():
    lines = SOURCE.read_text().splitlines()
    appendix_start = lines.index("## 附录 A 补充实验结果与指标计算")
    references_start = lines.index("## 参考文献")
    lines = lines[:appendix_start] + lines[references_start:]
    front_lines = FRONT.read_text().splitlines()
    doc = Document()
    sec = doc.sections[0]
    set_page(sec)
    columns(sec, 1)
    styles = doc.styles
    set_font(styles["Normal"])
    styles["Normal"].paragraph_format.line_spacing = 1.18
    styles["Normal"].paragraph_format.space_after = Pt(2)
    styles["Normal"].paragraph_format.first_line_indent = Pt(15)
    set_font(styles["Title"], "Songti SC", 15.5, True)
    styles["Title"].paragraph_format.space_after = Pt(8)
    styles["Title"].paragraph_format.keep_with_next = True
    title_ppr = styles["Title"].element.pPr
    if title_ppr is not None:
        for border in title_ppr.xpath("./w:pBdr"):
            title_ppr.remove(border)
    set_font(styles["Heading 1"], "Heiti SC", 11, True)
    styles["Heading 1"].paragraph_format.space_before = Pt(7)
    styles["Heading 1"].paragraph_format.space_after = Pt(3)
    set_font(styles["Heading 2"], "Heiti SC", 9.5, True)
    styles["Heading 2"].paragraph_format.space_before = Pt(5)
    styles["Heading 2"].paragraph_format.space_after = Pt(2)
    if "Caption" not in styles:
        pass
    set_font(styles["Caption"], "Songti SC", 7.7)
    styles["Caption"].paragraph_format.space_before = Pt(3)
    styles["Caption"].paragraph_format.space_after = Pt(1)
    styles["Caption"].paragraph_format.first_line_indent = Pt(0)

    # Full-width title block; English title and abstract follow references, as in the example PDF.
    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run(lines[0].removeprefix("# "))
    for text in ["作者：[待填写]", "单位：[待填写]", "通讯作者及邮箱：[待填写]", "基金项目及编号：[待填写；无则注明‘无’]"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_after = Pt(1)
        add_inline(p, text)
    start = front_lines.index("## 摘要")
    k = front_lines.index(next(x for x in front_lines if x.startswith("**关键词**")))
    cn_abstract = " ".join(x.strip().replace("&emsp;&emsp;", "") for x in front_lines[start+1:k] if x.strip())
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.add_run("摘要：").bold = True
    add_inline(p, cn_abstract)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    add_inline(p, front_lines[k].replace("**", ""))

    english_title = next(x for x in front_lines if x.startswith("**英文题目**"))
    english_abstract_start = front_lines.index("**英文摘要**：")
    english_keywords = next(x for x in front_lines if x.startswith("**英文关键词**"))
    english_abstract = " ".join(x.strip().replace("&nbsp;&nbsp;", "") for x in front_lines[english_abstract_start+1:front_lines.index(english_keywords)] if x.strip())

    new_section(doc, 2)
    i = lines.index("## 1 引言")
    display_index = 0
    pending_table_number = None
    while i < len(lines):
        raw = lines[i].strip()
        if not raw:
            i += 1
            continue
        if raw.startswith("**英文题目**") or raw.startswith("**英文摘要**") or raw.startswith("**英文关键词**"):
            i += 1
            continue
        if raw == "$$":
            display_index += 1
            i += 1
            formula_lines = []
            while i < len(lines) and lines[i].strip() != "$$":
                formula_lines.append(lines[i])
                i += 1
            latex = "\n".join(formula_lines)
            tag_match = re.search(r"\\tag\{(\d+)\}", latex)
            tag = tag_match.group(1) if tag_match else None
            latex = re.sub(r"\\tag\{\d+\}", "", latex).strip()
            pieces = DISPLAY_SPLITS.get(display_index, [latex])
            for part_index, piece in enumerate(pieces):
                if display_index == 5 and part_index in (0, 1):
                    label = "Burgers 与热方程：" if part_index == 0 else "Allen-Cahn："
                    label_paragraph = doc.add_paragraph(label)
                    label_paragraph.paragraph_format.first_line_indent = Pt(0)
                    label_paragraph.paragraph_format.keep_with_next = True
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Pt(0)
                p.paragraph_format.space_after = Pt(1)
                p._p.append(word_math(piece))
                if tag and part_index == len(pieces) - 1:
                    p.paragraph_format.tab_stops.add_tab_stop(Cm(7.0), WD_TAB_ALIGNMENT.RIGHT)
                    p.add_run(f"\t({tag})")
            i += 1
            continue
        if raw.startswith("!["):
            match = re.match(r"!\[[^]]*\]\(([^)]+)\)", raw)
            if not match:
                i += 1
                continue
            image = (SOURCE.parent / match.group(1)).resolve()
            if pending_table_number:
                table_dir = ROOT / "docs/09-论文编写/期刊投稿/计算力学学报/表格图片"
                pieces = sorted(table_dir.glob(f"表{pending_table_number}-单栏-*.png"))
                if not pieces:
                    raise FileNotFoundError(f"缺少表 {pending_table_number} 的单栏图片")
                for table_image in pieces:
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.first_line_indent = Pt(0)
                    p.paragraph_format.space_after = Pt(3)
                    p.add_run().add_picture(str(table_image), width=Cm(7.0))
                pending_table_number = None
            else:
                for part in figure_parts(image):
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.first_line_indent = Pt(0)
                    p.paragraph_format.space_after = Pt(1)
                    from PIL import Image
                    with Image.open(part) as im:
                        max_w = 7.0
                        max_h = 11.0
                        width = min(max_w, max_h * im.width / im.height)
                    p.add_run().add_picture(str(part), width=Cm(width))
            i += 1
            continue
        if raw.startswith("**表 "):
            match = re.match(r"\*\*表\s+(\d+)", raw)
            pending_table_number = int(match.group(1)) if match else None
            p = doc.add_paragraph(style="Caption")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            add_inline(p, raw.removeprefix("**").removesuffix("**"))
            i += 1
            continue
        if raw.startswith("**Table "):
            p = doc.add_paragraph(style="Caption")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            add_inline(p, raw.removeprefix("**").removesuffix("**"))
            i += 1
            continue
        if raw.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            p.add_run(raw[3:])
            i += 1
            continue
        if raw.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            p.add_run(raw[4:])
            i += 1
            continue
        if re.match(r"^(图|Fig\.)\s*\d", raw):
            p = doc.add_paragraph(style="Caption")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, clean_appendix_refs(raw))
            i += 1
            continue
        if re.match(r"^\[\d+\]", raw):
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.left_indent = Cm(0.35)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            add_inline(p, raw)
            i += 1
            continue
        if raw.startswith("- ") or re.match(r"^\d+\. ", raw):
            p = doc.add_paragraph(style="Normal")
            p.paragraph_format.left_indent = Cm(0.3)
            p.paragraph_format.first_line_indent = Pt(0)
            add_inline(p, raw)
            i += 1
            continue
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if "$" in raw else WD_ALIGN_PARAGRAPH.JUSTIFY
        if pending_table_number:
            p.paragraph_format.keep_with_next = True
        add_inline(p, clean_appendix_refs(raw.replace("&emsp;&emsp;", "").replace("&nbsp;&nbsp;", "")))
        i += 1

    s = doc.add_section(WD_SECTION_START.NEW_PAGE)
    set_page(s)
    columns(s, 1)
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(english_title.replace("**英文题目**：", ""))
    for line in ["Authors: [to be supplied]", "Affiliations: [to be supplied]"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.add_run(line)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.add_run("Abstract: ").bold = True
    add_inline(p, english_abstract)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    add_inline(p, english_keywords.replace("**英文关键词**：", "Key words: "))

    # Published-paper style: minimal running page number without a fictitious journal issue/DOI.
    footer = doc.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = "Runge-Kutta 自回归物理信息神经网络的误差传播与关键区间干预"
    doc.core_properties.subject = "计算力学学报双栏投稿工作稿"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
