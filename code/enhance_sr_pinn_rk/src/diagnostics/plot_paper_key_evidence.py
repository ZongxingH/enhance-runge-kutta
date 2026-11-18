"""Draw paper figures from completed experiments without retraining."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[4]
OUTPUTS = REPO / "code/enhance_sr_pinn_rk/outputs"
PAPER = REPO / "docs/09-论文编写"
FIGURES = PAPER / "图表"
TABLES = PAPER / "数据表"
FORMAL = OUTPUTS / "validation/reproducibility/formal_summary/paired_results.csv"
DEV_SEEDS = (42, 3407, 10086, 7, 2024)
FORMAL_SEEDS = (101, 1009, 5003, 12007, 65537)
VISCOSITY_SEEDS = (101, 1009, 5003)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mechanism_table() -> None:
    rows = []
    for seed in DEV_SEEDS:
        stem = f"burgers_q50_seed{seed}_n250_unified_baseline"
        root = OUTPUTS / "validation/initial_condition" / stem / "interval_04"
        predicted = read_json(root / "exact/result.json")["original_metrics"]["all"]
        predicted_reset = read_json(root / "teacher_reinitialized/result.json")["metrics"]["all"]
        exact = read_json(root / "exact/result.json")["metrics"]["all"]
        exact_reset = read_json(root / "exact_reinitialized/result.json")["metrics"]["all"]
        rows.append({
            "seed": seed,
            "predicted_inherited": predicted,
            "predicted_reinitialized": predicted_reset,
            "exact_inherited": exact,
            "exact_reinitialized": exact_reset,
        })
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / "表4-状态参数二因素逐种子.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("2x2 mechanism rows:", len(rows))


def phase_table() -> None:
    rows = []
    for seed in DEV_SEEDS:
        stem = f"burgers_q50_seed{seed}_n250_unified_baseline"
        result = read_json(
            OUTPUTS / "validation/initial_condition" / stem
            / "interval_04/phase_corrected/result.json"
        )
        original = result["original_metrics"]
        corrected = result["metrics"]
        rows.append({
            "seed": seed,
            "original_relative_l2": original["all"],
            "phase_corrected_relative_l2": corrected["all"],
            "relative_l2_improvement_pct": 100 * (1 - corrected["all"] / original["all"]),
            "original_abs_shock_shift": abs(original["shock_shift"]),
            "phase_corrected_abs_shock_shift": abs(corrected["shock_shift"]),
        })
    with (TABLES / "表5-相位校正逐种子.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("phase-correction rows:", len(rows))


def cost_effect_figure() -> None:
    with FORMAL.open(newline="", encoding="utf-8") as handle:
        data = list(csv.DictReader(handle))
    pairs = []
    for seed in FORMAL_SEEDS:
        key = next(row for row in data if row["equation"] == "Burgers 0.01/pi" and int(row["seed"]) == seed and row["arm"] == "key")
        extra = next(row for row in data if row["equation"] == "Burgers 0.01/pi" and int(row["seed"]) == seed and row["arm"] == "extra_adam")
        if float(key["checkpoint_match_max_abs"]) > 1e-6 or float(extra["checkpoint_match_max_abs"]) > 1e-6:
            raise ValueError(f"Checkpoint mismatch for seed {seed}")
        pairs.append((seed, key, extra))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), constrained_layout=True, sharex=True)
    for axis, field, title in (
        (axes[0], "auc_improvement_pct", "Post-intervention error area"),
        (axes[1], "endpoint_improvement_pct", "Endpoint error at t = 0.9"),
    ):
        for seed, key, extra in pairs:
            x_key, x_extra = float(key["branch_hours"]), float(extra["branch_hours"])
            y_key, y_extra = float(key[field]), float(extra[field])
            axis.plot((x_key, x_extra), (y_key, y_extra), color="#aeb4ba", linewidth=1.2, zorder=1)
            axis.annotate(str(seed), ((x_key + x_extra) / 2, (y_key + y_extra) / 2),
                          xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5, color="#41464b")
            axis.scatter(x_key, y_key, marker="s", s=50, color="#bd423c", zorder=3)
            axis.scatter(x_extra, y_extra, marker="o", s=48, color="#286a9b", zorder=3)
        axis.set(title=title, xlabel="Branch runtime (h)", ylabel="Improvement over baseline (%)")
        axis.grid(alpha=0.18)
    axes[0].scatter([], [], marker="s", s=50, color="#bd423c", label="Key gradient")
    axes[0].scatter([], [], marker="o", s=48, color="#286a9b", label="Extra ordinary Adam")
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    fig.savefig(FIGURES / "图5-关键区间成本误差配对.png", dpi=300)
    plt.close(fig)


def indicator_figure() -> None:
    groups = (
        ("Nominal Burgers (0.01/pi)", [OUTPUTS / "formal_gradient" / f"burgers_q50_seed{s}_n250_formal_baseline/critical_interval_indicator.json" for s in FORMAL_SEEDS], "#bd423c"),
        ("Lower viscosity (0.005/pi)", [OUTPUTS / "formal_viscosity" / f"burgers_nu_0p005_seed{s}/critical_interval_indicator.json" for s in VISCOSITY_SEEDS], "#7a5caa"),
        ("Higher viscosity (0.02/pi)", [OUTPUTS / "formal_viscosity" / f"burgers_nu_0p020_seed{s}/critical_interval_indicator.json" for s in VISCOSITY_SEEDS], "#286a9b"),
        ("Smooth heat equation", [OUTPUTS / "formal_heat" / f"heat_q50_seed{s}/heat_trigger_check.json" for s in VISCOSITY_SEEDS], "#42836e"),
    )
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.7), sharex=True, sharey=True, constrained_layout=True)
    for axis, (title, paths, color) in zip(axes.flat, groups):
        decisions = [read_json(path) for path in paths]
        values = np.asarray([item["indicators"] for item in decisions], dtype=float)
        if values.shape != (len(paths), 8) or not np.isfinite(values).all():
            raise ValueError(f"Invalid indicator matrix for {title}")
        for row in values:
            axis.plot(range(8), row, color=color, alpha=0.27, linewidth=1)
        axis.plot(range(8), values.mean(axis=0), color=color, marker="o", markersize=4, linewidth=2.1,
                  label="Seed mean")
        triggers = [item["selected_interval"] for item in decisions]
        if all(value is not None for value in triggers) and len(set(triggers)) == 1:
            axis.axvline(triggers[0], color=color, linestyle=":", linewidth=1.4, label=f"First trigger: {triggers[0]}")
        axis.axhline(0.40, color="#333333", linestyle="--", linewidth=1.1, label="Frozen threshold")
        axis.set(title=title, xlabel="Input interval (0-based)", ylabel="Predicted-state indicator C_n",
                 xticks=range(8), ylim=(0.0, 1.12))
        axis.grid(alpha=0.15)
        axis.legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(FIGURES / "图6-无参考解指标跨任务触发.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    mechanism_table()
    phase_table()
    cost_effect_figure()
    indicator_figure()
    print("Figures written to", FIGURES)


if __name__ == "__main__":
    main()
