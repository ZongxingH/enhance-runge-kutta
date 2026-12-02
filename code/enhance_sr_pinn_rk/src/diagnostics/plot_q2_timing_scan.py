"""Plot completed P1-4 timing-scan results for the paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
SUMMARY = ROOT / "code/enhance_sr_pinn_rk/outputs/validation/q2_timing_scan/summary.json"
FIGURES = ROOT / "docs/09-论文编写/图表"


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if [row["seed"] for row in rows] != [42, 3407, 2024]:
        raise ValueError("Unexpected timing-scan seed panel")
    fields = (("endpoint_relative_l2", "Endpoint error / selected"),
              ("window_auc", "Error area / selected"))
    panels = []
    for field, _ in fields:
        values = np.asarray([[row["candidates"][str(i)][field] for i in range(8)] for row in rows])
        selected = np.asarray([row["rule_selected_interval"] for row in rows])
        if not np.array_equal(selected, [3, 3, 3]) or not np.array_equal(np.argmin(values, axis=1), selected):
            raise ValueError(f"Frozen rule is not the minimum for {field}")
        panels.append(values / values[:, 3:4])

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.6), constrained_layout=True)
    color = Normalize(vmin=1.0, vmax=max(float(panel.max()) for panel in panels))
    for ax, panel, (_, title) in zip(axes, panels, fields):
        image = ax.imshow(panel, cmap="YlOrRd", norm=color, aspect="auto")
        ax.set(title=title, xlabel="Intervention interval", xticks=range(8),
               yticks=range(3), yticklabels=[f"Run {i + 1}" for i in range(len(rows))])
        for y in range(3):
            for x in range(8):
                ax.text(x, y, f"{panel[y, x]:.2f}", ha="center", va="center",
                        color="white" if panel[y, x] > 3.2 else "#202124", fontsize=9)
        ax.add_patch(Rectangle((2.5, -0.5), 1, 3, fill=False, edgecolor="#286a9b", linewidth=2.2))
        ax.tick_params(length=0)
    fig.colorbar(image, ax=axes, shrink=0.86, label="Ratio to selected interval (1.00 = best)")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        path = FIGURES / f"图4-八区间梯度时机扫描.{extension}"
        fig.savefig(path, dpi=300)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
