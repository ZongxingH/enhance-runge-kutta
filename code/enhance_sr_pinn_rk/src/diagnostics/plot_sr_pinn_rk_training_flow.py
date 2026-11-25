"""Draw the SR-PINN-RK training flow for the paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath


REPO = Path(__file__).resolve().parents[4]
OUTPUT = REPO / "docs/09-论文编写/图表/图0-SR-PINN-RK训练流程图-英文标注版.png"
INK = "#283044"
LEFT = "#f0f0f0"
ADAM = "#f7e8de"
LBFGS = "#e6edf7"
DECISION = "#eaf2e7"
TRANSFER = "#fff2d5"


def process(ax, x, y, w, h, label, fill="white", rounded=False, size=10):
    if rounded:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14",
                               linewidth=1.1, edgecolor=INK, facecolor=fill)
    else:
        patch = Rectangle((x, y), w, h, linewidth=1.1, edgecolor=INK, facecolor=fill)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=size, color=INK, linespacing=1.2)


def decision(ax, x, y, hw, hh, label):
    ax.add_patch(Polygon([(x, y + hh), (x + hw, y), (x, y - hh), (x - hw, y)],
                         closed=True, linewidth=1.1, edgecolor=INK, facecolor=DECISION))
    ax.text(x, y, label, ha="center", va="center", fontsize=9.5,
            color=INK, linespacing=1.2)


def route(ax, *points, color=INK, width=1.15):
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=10,
                                 linewidth=width, color=color, joinstyle="miter"))


def label(ax, x, y, text, size=9):
    ax.text(x, y, text, fontsize=size, color=INK, ha="center", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})


def main() -> None:
    font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font_path.exists():
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(16, 9.2), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set(xlim=(0, 16), ylim=(0, 9.2))
    ax.axis("off")

    # The four blocks follow the layout of the source paper's training flow.
    ax.add_patch(Rectangle((0.37, 3.04), 2.58, 3.82, facecolor=LEFT,
                           edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((4.12, 2.30), 2.67, 4.50, facecolor=ADAM,
                           edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((8.02, 2.80), 3.25, 4.14, facecolor=LBFGS,
                           edgecolor="none", zorder=0))

    process(ax, 0.54, 7.48, 2.24, 0.78, "Initialize network", TRANSFER, rounded=True, size=10)
    left_x, left_w, left_h = 0.56, 2.20, 0.63
    left_nodes = [(6.04, "Load training data"), (5.07, "Forward pass"),
                  (4.10, "Network outputs"), (3.13, "Compute loss\nGradient term in selected\ninterval during Adam")]
    for y, text in left_nodes:
        process(ax, left_x, y, left_w, left_h, text, LEFT,
                size=7.3 if "\n" in text else 10)
    route(ax, (1.66, 7.48), (1.66, 6.67))
    for (upper, _), (lower, _) in zip(left_nodes, left_nodes[1:]):
        route(ax, (1.66, upper), (1.66, lower + left_h))

    adam_x, adam_w, adam_h = 4.35, 2.20, 0.56
    adam_nodes = [
        (2.49, "Initialize parameters"),
        (3.22, "Compute gradients"),
        (3.95, "Update first moment"),
        (4.68, "Update second moment"),
        (5.41, "Bias correction"),
        (6.14, "Update weights"),
    ]
    for y, text in adam_nodes:
        process(ax, adam_x, y, adam_w, adam_h, text, ADAM,
                size=8.5 if "second moment" in text else 10)
    for (lower, _), (upper, _) in zip(adam_nodes, adam_nodes[1:]):
        route(ax, (5.45, lower + adam_h), (5.45, upper))
    route(ax, (1.66, 3.13), (1.66, 1.84), (5.45, 1.84), (5.45, 2.49))
    label(ax, 3.72, 1.84, "Adam")

    decision(ax, 5.45, 7.49, 1.11, 0.58, "Adam iteration\nlimit reached?")
    route(ax, (5.45, 6.70), (5.45, 6.91))
    route(ax, (6.56, 7.49), (7.25, 7.49), (7.25, 2.77), (6.55, 2.77))
    label(ax, 6.79, 7.67, "No")

    lbfgs_x, lbfgs_w, lbfgs_h = 8.35, 2.58, 0.57
    lbfgs_nodes = [
        (6.16, "Initialize parameters"),
        (5.42, "Compute step size"),
        (4.68, "Update parameters"),
        (3.94, "Compute gradients"),
        (3.20, "Update search direction"),
    ]
    for y, text in lbfgs_nodes:
        process(ax, lbfgs_x, y, lbfgs_w, lbfgs_h, text, LBFGS)
    route(ax, (5.45, 8.07), (5.45, 8.65), (9.64, 8.65), (9.64, 6.73))
    label(ax, 5.83, 8.36, "Yes")
    label(ax, 8.35, 8.65, "L-BFGS stage")
    for (upper, _), (lower, _) in zip(lbfgs_nodes, lbfgs_nodes[1:]):
        route(ax, (9.64, upper), (9.64, lower + lbfgs_h))

    decision(ax, 9.64, 2.05, 1.13, 0.58, "Converged?")
    route(ax, (9.64, 3.20), (9.64, 2.63))
    route(ax, (10.77, 2.05), (11.51, 2.05), (11.51, 6.45), (10.93, 6.45))
    label(ax, 11.15, 2.22, "No")

    process(ax, 13.06, 4.24, 1.70, 0.75, "End", TRANSFER, rounded=True, size=11)
    decision(ax, 13.91, 2.05, 1.11, 0.61, "Continue\nautoregression?")
    route(ax, (9.64, 1.47), (9.64, 1.20), (13.91, 1.20), (13.91, 1.44))
    label(ax, 10.05, 1.25, "Yes")
    route(ax, (13.91, 2.66), (13.91, 4.24))
    label(ax, 14.18, 3.50, "No")

    process(ax, 8.12, 0.30, 2.58, 0.62, "Save network outputs", TRANSFER)
    process(ax, 5.55, 0.30, 2.15, 0.62, "Prepare next-interval data", TRANSFER, size=8)
    route(ax, (15.02, 2.05), (15.55, 2.05), (15.55, 0.61), (10.70, 0.61))
    label(ax, 15.22, 2.29, "Yes")
    route(ax, (8.12, 0.61), (7.70, 0.61))
    route(ax, (5.55, 0.61), (0.19, 0.61), (0.19, 6.36), (0.56, 6.36))
    label(ax, 12.62, 0.79, "Transfer state and weights")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
