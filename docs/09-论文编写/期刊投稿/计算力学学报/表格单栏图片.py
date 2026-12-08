"""从正文三线表 SVG 生成适合双栏论文单栏宽度的表格图片。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from lxml import etree
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[4]
SOURCE_DIR = ROOT / "docs/09-论文编写/图表"
OUTPUT_DIR = ROOT / "docs/09-论文编写/期刊投稿/计算力学学报/表格图片"
FONT_PATH = "/System/Library/Fonts/Supplemental/Songti.ttc"
WIDTH = 1000
LEFT = 56
RIGHT = 56


def read_svg_table(number: int):
    source = SOURCE_DIR / f"表{number}-正文三线表.svg"
    groups = defaultdict(list)
    for element in etree.parse(str(source)).xpath('//*[local-name()="text"]'):
        groups[float(element.get("y"))].append(
            (float(element.get("x")), "".join(element.itertext()), element.get("font-weight") == "600")
        )
    rows = [[(value, bold) for _, value, bold in sorted(cells)]
            for y, cells in sorted(groups.items()) if y >= 60]
    headers = [[value for _, value, _ in sorted(cells)]
               for y, cells in sorted(groups.items()) if y < 60]
    if number == 8:
        header = ["编号", "触发区间", "基线终点误差", "梯度终点误差", "增加训练量终点误差", "梯度面积改善/%", "增加训练量面积改善/%"]
    elif number == 9:
        header = ["梯度约束", "平均终点误差", "平均共同窗口面积", "终点改善/%", "面积改善/%", "平均耗时/h"]
    else:
        header = headers[0]
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"表 {number} 的列数与表头不一致")
    return header, rows


def wrap(text: str, font: ImageFont.FreeTypeFont, draw: ImageDraw.ImageDraw, width: int):
    lines = []
    current = ""
    for char in text:
        candidate = current + char
        if current and draw.textlength(candidate, font=font) > width - 24:
            lines.append(current)
            current = char
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def render(number: int):
    header, rows = read_svg_table(number)
    anchor = 2 if number in (8, 10) else 1
    metric_columns = list(range(anchor, len(header)))
    group_size = 3 if anchor == 1 else 2
    groups = [metric_columns[i:i + group_size] for i in range(0, len(metric_columns), group_size)]
    font = ImageFont.truetype(FONT_PATH, 31, index=6)
    header_font = ImageFont.truetype(FONT_PATH, 30, index=1)
    bold_font = ImageFont.truetype(FONT_PATH, 31, index=1)
    probe = ImageDraw.Draw(Image.new("RGB", (WIDTH, 10), "white"))
    outputs = []

    for part, metrics in enumerate(groups, 1):
        selected = list(range(anchor)) + metrics
        usable = WIDTH - LEFT - RIGHT
        if anchor == 2:
            anchor_widths = [int(usable * 0.22), int(usable * 0.16)]
        else:
            anchor_widths = [int(usable * (0.28 if len(selected) >= 4 else 0.35))]
        widths = anchor_widths + [(usable - sum(anchor_widths)) // len(metrics)] * len(metrics)
        widths[-1] += usable - sum(widths)
        head_lines = [wrap(header[i], header_font, probe, width) for i, width in zip(selected, widths)]
        row_lines = [
            [wrap(row[i][0], font, probe, width) for i, width in zip(selected, widths)]
            for row in rows
        ]
        line_height = 41
        head_height = max(len(lines) for lines in head_lines) * line_height + 25
        row_heights = [max(len(lines) for lines in cells) * line_height + 20 for cells in row_lines]
        height = 70 + head_height + sum(row_heights) + 23
        image = Image.new("RGB", (WIDTH, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text((LEFT, 10), f"表 {number}（{part}/{len(groups)}）", font=header_font, fill="#333333")
        draw.line((LEFT, 55, WIDTH - RIGHT, 55), fill="#222222", width=4)

        y = 70
        x = LEFT
        for lines, width in zip(head_lines, widths):
            for j, line in enumerate(lines):
                draw.text((x + 9, y + j * line_height), line, font=header_font, fill="#202020")
            x += width
        y += head_height
        draw.line((LEFT, y - 8, WIDTH - RIGHT, y - 8), fill="#444444", width=2)
        for row, cells, row_height in zip(rows, row_lines, row_heights):
            x = LEFT
            for i, (lines, width) in enumerate(zip(cells, widths)):
                current_font = bold_font if row[selected[i]][1] else font
                for j, line in enumerate(lines):
                    draw.text((x + 9, y + j * line_height), line, font=current_font, fill="#202020")
                x += width
            y += row_height
        draw.line((LEFT, y, WIDTH - RIGHT, y), fill="#222222", width=4)
        output = OUTPUT_DIR / f"表{number}-单栏-{part}.png"
        image.save(output, optimize=True)
        outputs.append((output, image.size))
    return outputs


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT_DIR.glob("表*-三线表.png"):
        old.unlink()
    for old in OUTPUT_DIR.glob("表*-单栏-*.png"):
        old.unlink()
    for index in range(1, 11):
        for output, size in render(index):
            print(output.name, size)
