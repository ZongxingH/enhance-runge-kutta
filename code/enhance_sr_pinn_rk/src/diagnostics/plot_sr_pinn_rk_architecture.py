"""Draw a restrained, paper-ready SR-PINN-RK structure diagram."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


REPO = Path(__file__).resolve().parents[4]
OUTPUT = REPO / "docs/09-论文编写/图表/图0-SR-PINN-RK网络结构与自回归流程.png"
INK = "#222222"
FILL = "#f2f2f2"


def box(ax, x, y, width, height, title, detail="", fill="white"):
    ax.add_patch(Rectangle((x, y), width, height, linewidth=1.2,
                           edgecolor=INK, facecolor=fill))
    center = x + width / 2
    if detail:
        multiline = "\n" in detail
        ax.text(center, y + height * (0.76 if multiline else 0.66), title,
                ha="center", va="center",
                fontsize=10.5, color=INK)
        ax.text(center, y + height * 0.34, detail, ha="center", va="center",
                fontsize=9 if multiline else 9.5, color=INK, linespacing=1.2)
    else:
        ax.text(center, y + height / 2, title, ha="center", va="center",
                fontsize=10.5, color=INK)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=12,
                                 linewidth=1.15, color=INK))


def main() -> None:
    font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font_path.exists():
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(12.6, 5.3), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set(xlim=(0, 12.6), ylim=(0, 5.3))
    ax.axis("off")

    ax.text(0.35, 4.85, "(a) 单个时间区间的网络结构", fontsize=11, color=INK)
    top_y, top_h = 3.45, 1.05
    box(ax, 0.35, top_y, 1.14, top_h, "输入", "空间坐标 x")
    for x, label in [(2.08, "隐藏层 1"), (3.74, "隐藏层 2"), (5.40, "隐藏层 3")]:
        box(ax, x, top_y, 1.24, top_h, label, "50 个神经元\nTanh 激活", FILL)
    box(ax, 7.28, top_y, 2.72, top_h, "输出层：51 个状态",
        "$U_1,\\ldots,U_{50}$：RK 阶段\n$U_{51}$：区间终点")
    for x1, x2 in [(1.49, 2.08), (3.32, 3.74), (4.98, 5.40), (6.64, 7.28)]:
        arrow(ax, (x1 + 0.06, top_y + top_h / 2),
              (x2 - 0.06, top_y + top_h / 2))

    ax.text(0.35, 2.98, "(b) 区间训练与自回归推进", fontsize=11, color=INK)
    flow_y, flow_h = 1.48, 0.90
    positions = [
        (0.35, 1.75, "区间起点状态", r"上一段预测 $u_n$"),
        (2.55, 2.06, "RK 残差与损失", "关键区间加入梯度项"),
        (5.07, 1.70, "参数优化", "Adam → L-BFGS"),
        (7.22, 1.70, "终点预测", r"$u_{n+1}=U_{51}$"),
        (9.38, 2.72, "下一时间区间", r"传递 $u_{n+1}$ 和网络参数 $\theta_n$"),
    ]
    for x, width, title, detail in positions:
        box(ax, x, flow_y, width, flow_h, title, detail,
            FILL if title == "RK 残差与损失" else "white")
    for (x, width, _, _), (next_x, _, _, _) in zip(positions, positions[1:]):
        arrow(ax, (x + width + 0.06, flow_y + flow_h / 2),
              (next_x - 0.06, flow_y + flow_h / 2))

    ax.text(0.35, 0.75, "网络仅接收空间坐标 x；上一段预测状态用于构造离散 RK 残差。",
            fontsize=9.5, color=INK)
    ax.text(0.35, 0.40, "每个区间沿用相同网络结构，网络参数由上一训练区间初始化。",
            fontsize=9.5, color=INK)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
