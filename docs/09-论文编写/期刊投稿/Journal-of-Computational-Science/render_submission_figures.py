"""Rebuild JCS figures from the recorded experiment outputs as vector PDFs and review PNGs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from scipy.stats import spearmanr


REPO = Path(__file__).resolve().parents[4]
OUTPUTS = REPO / "code/enhance_sr_pinn_rk/outputs"
FIGURES = Path(__file__).resolve().parent / "submission/figures"
SUPPLEMENTARY_DATA = FIGURES.parent / "Supplementary_data_S1.csv"
FORMAL = OUTPUTS / "validation/reproducibility/formal_summary/paired_results.csv"
TIMING_SCAN = OUTPUTS / "validation/q2_timing_scan/summary.json"
DEV_SEEDS = (42, 3407, 10086, 7, 2024)
FORMAL_SEEDS = (101, 1009, 5003, 12007, 65537)
VISCOSITY_SEEDS = (101, 1009, 5003)
PALETTE = {
    "original": "#292d32", "early": "#8f7a70", "key": "#bd423c",
    "late": "#69918b", "gradient": "#bd423c", "extra_adam": "#286a9b",
    "decomposed": "#bd423c", "standard": "#286a9b", "SR-PINN-RK": "#292d32",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, number: int):
    FIGURES.mkdir(parents=True, exist_ok=True)
    stem = FIGURES / f"Figure_{number}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Figure {number}: PDF and PNG")


def errors(prediction: np.ndarray, reference: np.ndarray):
    if prediction.shape != reference.shape or not np.isfinite(prediction).all():
        raise ValueError("Prediction and reference arrays do not match")
    return np.linalg.norm(prediction - reference, axis=1) / np.linalg.norm(reference, axis=1)


def figure_1():
    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    ax.set(xlim=(0, 10.5), ylim=(0, 4.8))
    ax.axis("off")
    positions = [(0.25, 2.55), (2.9, 2.55), (5.55, 2.55), (8.2, 2.55)]
    labels = [("Input state", "$v_n$"), ("RK residual", "+ boundary loss"),
              ("Adam training", "gradient if selected"), ("L-BFGS", "base loss")]
    for (x, y), (title, detail) in zip(positions, labels):
        ax.add_patch(FancyBboxPatch((x, y), 2.0, 0.95, boxstyle="round,pad=0.06",
                                    facecolor="#f4f8fb", edgecolor="#184a75", linewidth=1.7))
        ax.text(x + 1.0, y + 0.63, title, ha="center", va="center", fontsize=12, weight="bold")
        ax.text(x + 1.0, y + 0.28, detail, ha="center", va="center", fontsize=10)
    for left, right in zip(positions, positions[1:]):
        ax.add_patch(FancyArrowPatch((left[0] + 2.08, 3.02), (right[0] - 0.1, 3.02),
                                     arrowstyle="-|>", mutation_scale=20, linewidth=1.8, color="#184a75"))
    ax.add_patch(FancyBboxPatch((3.1, 0.75), 4.3, 0.95, boxstyle="round,pad=0.07",
                                facecolor="#fff9f2", edgecolor="#b7651a", linewidth=1.7))
    ax.text(5.25, 1.35, r"Terminal prediction $\hat u_{n+1}$", ha="center", fontsize=12, weight="bold")
    ax.text(5.25, 1.0, "and inherited network weights", ha="center", fontsize=10)
    for first, second in [((9.2, 2.48), (9.2, 1.22)), ((9.1, 1.22), (7.48, 1.22)),
                          ((3.0, 1.22), (1.25, 1.22)), ((1.25, 1.3), (1.25, 2.48))]:
        ax.add_patch(FancyArrowPatch(first, second, arrowstyle="-|>", mutation_scale=17,
                                     linewidth=1.6, color="#b7651a"))
    ax.text(5.25, 0.25, "Each interval uses the preceding terminal prediction as its input label.",
            ha="center", va="center", fontsize=10)
    save(fig, 1)


def figure_2():
    panels = {}
    if SUPPLEMENTARY_DATA.is_file():
        with SUPPLEMENTARY_DATA.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                panels.setdefault(int(row["interval"]), []).append((
                    int(row["seed"]), float(row["final_training_residual"]),
                    float(row["error_one_interval_later"])))
    else:
        for seeds, template in (
            (DEV_SEEDS, "burgers_q50_seed{seed}_n250_unified_baseline"),
            (FORMAL_SEEDS, "formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline"),
        ):
            for seed in seeds:
                source = OUTPUTS / template.format(seed=seed)
                residuals = {}
                for line in (source / "train_history.jsonl").read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    if record.get("phase") == "lbfgsb" and record.get("record_type") == "trace":
                        residuals[int(record["interval"])] = float(record["sse_n"])
                next_errors = read_json(source / "eval_metrics.json")["step_relative_errors"]
                for interval in (3, 4, 5, 6):
                    panels.setdefault(interval, []).append((seed, residuals[interval], next_errors[interval + 2]))
        with SUPPLEMENTARY_DATA.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("interval", "seed", "final_training_residual", "error_one_interval_later"))
            for interval, values in panels.items():
                writer.writerows((interval, seed, residual, error) for seed, residual, error in values)
    if set(panels) != {3, 4, 5, 6} or any(len(values) != 10 for values in panels.values()):
        raise ValueError("Figure 2 must contain ten runs per interval")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (interval, values) in zip(axes.flat, panels.items()):
        matrix = np.asarray([(residual, error) for _, residual, error in values])
        ax.scatter(matrix[:, 0], matrix[:, 1], s=42, color="#286a9b")
        ax.set(title=f"Interval {interval}: residual vs next-step error",
               xlabel="Final training residual", ylabel="Error one interval later")
        ax.grid(alpha=0.2)
    save(fig, 2)


def formal_cases():
    for seed in FORMAL_SEEDS:
        source = OUTPUTS / f"formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline"
        arms = {arm: OUTPUTS / f"validation/timing/seed{seed}/{arm}/gradient_prevent"
                for arm in ("early", "key", "late")}
        arms["extra_adam"] = OUTPUTS / f"validation/time_matched/seed{seed}/adam8000/baseline"
        yield "Burgers (0.01/π)", source, arms
    for viscosity in ("0p005", "0p020"):
        for seed in VISCOSITY_SEEDS:
            stem = f"burgers_nu_{viscosity}_seed{seed}"
            source = OUTPUTS / "formal_viscosity" / stem
            arms = {
                "gradient": OUTPUTS / "formal_viscosity" / f"{stem}_branches/gradient_prevent",
                "extra_adam": OUTPUTS / "formal_viscosity" / f"{stem}_branches/baseline",
            }
            yield f"Burgers ({viscosity.replace('p', '.')}/π)", source, arms
    for seed in FORMAL_SEEDS:
        source = OUTPUTS / f"allen_cahn_q50_seed{seed}_n200_formal_baseline"
        arms = {arm: OUTPUTS / f"formal_allen_cahn/seed{seed}/{branch}"
                for arm, branch in (("gradient", "gradient_prevent"), ("extra_adam", "baseline"))}
        yield "Allen-Cahn", source, arms
    for seed in VISCOSITY_SEEDS:
        source = OUTPUTS / f"formal_heat/heat_q50_seed{seed}"
        arms = {arm: OUTPUTS / f"formal_heat/seed{seed}/{branch}"
                for arm, branch in (("gradient", "gradient_prevent"), ("extra_adam", "baseline"))}
        yield "Heat", source, arms


def figure_3():
    curves = {}
    for equation, source, arms in formal_cases():
        original = np.load(source / "prediction.npy")
        reference = np.load(source / "reference.npy")
        times = np.asarray(read_json(source / "eval_metrics.json")["time_grid"])
        curves.setdefault(equation, {}).setdefault("original", []).append(errors(original, reference))
        for arm, branch in arms.items():
            result = read_json(branch / "result.json")
            start, count = int(result["start_interval"]), int(result["interval_count"])
            if start + count != len(times) - 1 or result["checkpoint_match_max_abs"] > 1e-6:
                raise ValueError(f"Incomplete branch: {branch}")
            prediction = original.copy()
            for interval in range(start, start + count):
                prediction[interval + 1] = np.load(branch / f"interval_{interval:02d}_prediction.npy")
            curves[equation].setdefault(arm, []).append(errors(prediction, reference))
    fig = plt.figure(figsize=(13, 7.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 6)
    axes = [fig.add_subplot(grid[0, start:start+2]) for start in (0, 2, 4)]
    axes += [fig.add_subplot(grid[1, 1:3]), fig.add_subplot(grid[1, 3:5])]
    for ax, (equation, arms) in zip(axes, curves.items()):
        for arm, values in arms.items():
            matrix = np.stack(values)
            ax.plot(times[1:], matrix[:, 1:].mean(axis=0), label=arm.replace("_", " "),
                    color=PALETTE[arm], linewidth=2)
        ax.set(title=equation, xlabel="Time", ylabel="Relative L2 error", yscale="log")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    save(fig, 3)


def figure_4():
    rows = read_json(TIMING_SCAN)
    if [row["seed"] for row in rows] != [42, 3407, 2024]:
        raise ValueError("Unexpected timing scan seeds")
    fields = (("endpoint_relative_l2", "Endpoint error / selected"),
              ("window_auc", "Error area / selected"))
    panels = []
    for field, _ in fields:
        values = np.asarray([[row["candidates"][str(i)][field] for i in range(8)] for row in rows])
        if any(row["rule_selected_interval"] != 3 for row in rows) or not np.all(np.argmin(values, axis=1) == 3):
            raise ValueError("The selected interval differs from the recorded minimum")
        panels.append(values / values[:, 3:4])
    norm = Normalize(vmin=1.0, vmax=max(float(panel.max()) for panel in panels))
    cmap = plt.get_cmap("YlOrRd")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.6), constrained_layout=True)
    for ax, panel, (_, title) in zip(axes, panels, fields):
        for y in range(3):
            for x in range(8):
                color = cmap(norm(panel[y, x]))
                ax.add_patch(Rectangle((x-0.5, y-0.5), 1, 1, facecolor=color, edgecolor="white"))
                ax.text(x, y, f"{panel[y, x]:.2f}", ha="center", va="center",
                        color="white" if panel[y, x] > 3.2 else "#202124", fontsize=9)
        ax.add_patch(Rectangle((2.5, -0.5), 1, 3, fill=False, edgecolor="#286a9b", linewidth=2.2))
        ax.set(xlim=(-0.5, 7.5), ylim=(2.5, -0.5), title=title, xlabel="Intervention interval",
               xticks=range(8), yticks=range(3), yticklabels=["Run 1", "Run 2", "Run 3"])
        ax.tick_params(length=0)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.86,
                 label="Ratio to selected interval (1.00 = best)")
    save(fig, 4)


def figure_5():
    with FORMAL.open(newline="", encoding="utf-8") as handle:
        data = list(csv.DictReader(handle))
    pairs = []
    for seed in FORMAL_SEEDS:
        matches = {arm: next(row for row in data if row["equation"] == "Burgers 0.01/pi"
                         and int(row["seed"]) == seed and row["arm"] == arm)
                   for arm in ("key", "extra_adam")}
        if any(float(row["checkpoint_match_max_abs"]) > 1e-6 for row in matches.values()):
            raise ValueError(f"Checkpoint mismatch for seed {seed}")
        pairs.append(matches)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), constrained_layout=True, sharex=True)
    for ax, field, title in ((axes[0], "auc_improvement_pct", "Post-intervention error area"),
                             (axes[1], "endpoint_improvement_pct", "Endpoint error at t = 0.9")):
        for pair in pairs:
            key, extra = pair["key"], pair["extra_adam"]
            x = [float(row["branch_hours"]) for row in (key, extra)]
            y = [float(row[field]) for row in (key, extra)]
            ax.plot(x, y, color="#aeb4ba", linewidth=1.2, zorder=1)
            ax.scatter(x[0], y[0], marker="s", s=50, color="#bd423c", zorder=3)
            ax.scatter(x[1], y[1], marker="o", s=48, color="#286a9b", zorder=3)
        ax.set(title=title, xlabel="Post-intervention training time (h)",
               ylabel="Improvement over baseline (%)")
        ax.grid(alpha=0.18)
    axes[0].scatter([], [], marker="s", s=50, color="#bd423c", label="Key gradient")
    axes[0].scatter([], [], marker="o", s=48, color="#286a9b", label="Extra ordinary Adam")
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    save(fig, 5)


def figure_6():
    groups = (
        ("Burgers (0.01/π)", [OUTPUTS / "formal_gradient" / f"burgers_q50_seed{s}_n250_formal_baseline/critical_interval_indicator.json" for s in FORMAL_SEEDS], "#bd423c"),
        ("Lower viscosity (0.005/π)", [OUTPUTS / "formal_viscosity" / f"burgers_nu_0p005_seed{s}/critical_interval_indicator.json" for s in VISCOSITY_SEEDS], "#7a5caa"),
        ("Higher viscosity (0.02/π)", [OUTPUTS / "formal_viscosity" / f"burgers_nu_0p020_seed{s}/critical_interval_indicator.json" for s in VISCOSITY_SEEDS], "#286a9b"),
        ("Smooth heat equation", [OUTPUTS / "formal_heat" / f"heat_q50_seed{s}/heat_trigger_check.json" for s in VISCOSITY_SEEDS], "#42836e"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.7), sharex=True, sharey=True, constrained_layout=True)
    for ax, (title, paths, color) in zip(axes.flat, groups):
        decisions = [read_json(path) for path in paths]
        values = np.asarray([item["indicators"] for item in decisions], dtype=float)
        if values.shape != (len(paths), 8) or not np.isfinite(values).all():
            raise ValueError(f"Invalid indicator matrix for {title}")
        for row in values:
            ax.plot(range(8), row, color=color, alpha=0.27, linewidth=1)
        ax.plot(range(8), values.mean(axis=0), color=color, marker="o", markersize=4,
                linewidth=2.1, label="Mean")
        triggers = [item["selected_interval"] for item in decisions]
        if all(item is not None for item in triggers) and len(set(triggers)) == 1:
            ax.axvline(triggers[0], color=color, linestyle=":", linewidth=1.4,
                       label=f"First trigger: {triggers[0]}")
        ax.axhline(0.40, color="#333333", linestyle="--", linewidth=1.1, label="Fixed threshold")
        ax.set(title=title, xlabel="Interval index", ylabel="Predicted-state indicator C_n",
               xticks=range(8), ylim=(0.0, 1.12))
        ax.grid(alpha=0.15)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, 6)


def figure_7():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    root = OUTPUTS / "modern_baseline/formal/dtpinn"
    for ax, equation in zip(axes, ("burgers", "allen_cahn")):
        curves = {arm: [] for arm in ("SR-PINN-RK", "decomposed", "standard")}
        for seed in VISCOSITY_SEEDS:
            source = (OUTPUTS / f"formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline"
                      if equation == "burgers" else OUTPUTS / f"allen_cahn_q50_seed{seed}_n200_formal_baseline")
            reference = np.load(source / "reference.npy")
            times = np.asarray(read_json(source / "eval_metrics.json")["time_grid"])
            curves["SR-PINN-RK"].append(errors(np.load(source / "prediction.npy"), reference))
            for arm in ("decomposed", "standard"):
                directory = root / equation / f"seed{seed}" / arm
                result = read_json(directory / "result.json")
                prediction = np.load(directory / "prediction.npy")
                current = errors(prediction, reference)
                if not np.allclose(current, result["step_relative_errors"], rtol=0, atol=1e-12):
                    raise ValueError(f"Saved dtPINN metrics disagree: {directory}")
                curves[arm].append(current)
        for arm, values in curves.items():
            ax.plot(times[1:], np.stack(values)[:, 1:].mean(axis=0), label=arm,
                    color=PALETTE[arm], linewidth=2)
        ax.set(title=equation, xlabel="Time", ylabel="Mean relative L2 error", yscale="log")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    save(fig, 7)


def figure_8():
    source = (Path(__file__).resolve().parent / "Journal-of-Computational-Science-supplementary.md").read_text()
    import re
    matches = re.findall(r"^\| (42|3407|2024) \| ([234]) \| ([0-9.]+) \| ([0-9.]+) \|", source, re.M)
    if len(matches) != 9:
        raise ValueError("Expected nine proxy observations in Supplementary Table S8")
    x = np.asarray([float(row[3]) for row in matches])
    y = np.asarray([float(row[2]) for row in matches])
    rho = spearmanr(x, y).statistic
    if abs(rho - 0.917) > 0.001:
        raise ValueError(f"Unexpected proxy correlation: {rho}")
    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    for interval, label, color, marker in ((2, "early", "#8f7a70", "s"),
                                            (3, "key", "#bd423c", "o"),
                                            (4, "late", "#286a9b", "^")):
        subset = np.asarray([int(item[1]) == interval for item in matches])
        ax.scatter(x[subset], y[subset], color=color, marker=marker, s=55, label=label)
    upper = max(x.max(), y.max()) * 1.15
    ax.plot([0, upper], [0, upper], color="#666666", linestyle="--", linewidth=1)
    ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="Exact-input output error",
           ylabel="Autoregressive next-step error", title=f"Burgers local proxy (n=9, rho={rho:.3f})")
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, 8)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    for render in (figure_1, figure_2, figure_3, figure_4,
                   figure_5, figure_6, figure_7, figure_8):
        render()


if __name__ == "__main__":
    main()
