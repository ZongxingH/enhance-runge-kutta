"""Recompute paired formal metrics and figures from saved predictions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "code/enhance_sr_pinn_rk/outputs"
DEST = ROOT / "validation/reproducibility/formal_summary"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cases():
    for seed in (101, 1009, 5003, 12007, 65537):
        source = ROOT / f"formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline"
        arms = {
            arm: ROOT / f"validation/timing/seed{seed}/{arm}/gradient_prevent"
            for arm in ("early", "key", "late")
        }
        arms["extra_adam"] = ROOT / f"validation/time_matched/seed{seed}/adam8000/baseline"
        yield "Burgers 0.01/pi", seed, source, arms, 5
    for viscosity in ("0p005", "0p020"):
        for seed in (101, 1009, 5003):
            stem = f"burgers_nu_{viscosity}_seed{seed}"
            source = ROOT / "formal_viscosity" / stem
            arms = {
                "gradient": ROOT / "formal_viscosity" / f"{stem}_branches/gradient_prevent",
                "extra_adam": ROOT / "formal_viscosity" / f"{stem}_branches/baseline",
            }
            yield f"Burgers {viscosity.replace('p', '.')}/pi", seed, source, arms, None
    for seed in (101, 1009, 5003, 12007, 65537):
        source = ROOT / f"allen_cahn_q50_seed{seed}_n200_formal_baseline"
        arms = {
            "gradient": ROOT / f"formal_allen_cahn/seed{seed}/gradient_prevent",
            "extra_adam": ROOT / f"formal_allen_cahn/seed{seed}/baseline",
        }
        yield "Allen-Cahn", seed, source, arms, 5
    for seed in (101, 1009, 5003):
        source = ROOT / f"formal_heat/heat_q50_seed{seed}"
        arms = {
            "gradient": ROOT / f"formal_heat/seed{seed}/gradient_prevent",
            "extra_adam": ROOT / f"formal_heat/seed{seed}/baseline",
        }
        yield "Heat", seed, source, arms, 4


def errors(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if prediction.shape != reference.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction array")
    return np.linalg.norm(prediction - reference, axis=1) / np.linalg.norm(reference, axis=1)


def main() -> None:
    rows = []
    curves = {}
    for equation, seed, source, arms, common_start in cases():
        if not (source / "checkpoints/completed.json").exists():
            raise FileNotFoundError(f"Incomplete baseline: {source}")
        original = np.load(source / "prediction.npy")
        reference = np.load(source / "reference.npy")
        source_metrics = read_json(source / "eval_metrics.json")
        times = np.asarray(source_metrics["time_grid"])
        base_errors = errors(original, reference)
        trigger_file = source / (
            "heat_trigger_check.json" if equation == "Heat" else "critical_interval_indicator.json"
        )
        trigger = read_json(trigger_file).get("selected_interval") if trigger_file.exists() else None
        for arm, branch in arms.items():
            result = read_json(branch / "result.json")
            start = int(result["start_interval"])
            count = int(result["interval_count"])
            if start + count != len(times) - 1 or result["checkpoint_match_max_abs"] > 1e-6:
                raise ValueError(f"Incomplete or mismatched branch: {branch}")
            prediction = original.copy()
            for interval in range(start, start + count):
                prediction[interval + 1] = np.load(branch / f"interval_{interval:02d}_prediction.npy")
            branch_errors = errors(prediction, reference)
            first = common_start if common_start is not None else start + 1
            base_auc = float(np.trapz(base_errors[first:], times[first:]))
            arm_auc = float(np.trapz(branch_errors[first:], times[first:]))
            rows.append({
                "equation": equation,
                "seed": seed,
                "arm": arm,
                "trigger_interval": trigger,
                "intervention_interval": start,
                "auc_start_time": float(times[first]),
                "baseline_auc": base_auc,
                "arm_auc": arm_auc,
                "auc_improvement_pct": 100 * (1 - arm_auc / base_auc),
                "baseline_endpoint": float(base_errors[-1]),
                "arm_endpoint": float(branch_errors[-1]),
                "endpoint_improvement_pct": 100 * (1 - branch_errors[-1] / base_errors[-1]),
                "baseline_full_hours": source_metrics["wall_clock_seconds"] / 3600,
                "branch_hours": result["elapsed_seconds"] / 3600,
                "branch_peak_memory_mb": result["peak_memory_mb"],
                "checkpoint_match_max_abs": result["checkpoint_match_max_abs"],
                "source_result": str((branch / "result.json").relative_to(REPO)),
            })
            curves.setdefault(equation, {}).setdefault(arm, []).append(branch_errors)
        curves[equation].setdefault("original", []).append(base_errors)

    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "paired_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(3, 2, figsize=(10, 10), constrained_layout=True)
    palette = {"original": "#292d32", "early": "#8f7a70", "key": "#bd423c", "late": "#69918b", "gradient": "#bd423c", "extra_adam": "#286a9b"}
    for ax, (equation, arms) in zip(axes.flat, curves.items()):
        for arm, values in arms.items():
            matrix = np.stack(values)
            ax.plot(times, matrix.mean(axis=0), label=arm.replace("_", " "), color=palette[arm], linewidth=2)
        ax.set_title(equation)
        ax.set_xlabel("Time")
        ax.set_ylabel("Relative L2 error")
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes.flat[-1].set_visible(False)
    fig.savefig(DEST / "error_curves.png", dpi=180)
    plt.close(fig)

    points = []
    for seed in (42, 2024, 3407):
        source = ROOT / f"burgers_q50_seed{seed}_n250_unified_baseline"
        for interval in (2, 3, 4):
            result = read_json(
                ROOT / "validation/initial_condition" / source.name
                / f"interval_{interval:02d}/exact/result.json"
            )
            points.append((seed, interval, result["metrics"]["all"], result["original_metrics"]["all"]))
    x = np.array([point[2] for point in points])
    y = np.array([point[3] for point in points])
    rho = spearmanr(x, y).statistic
    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    colors = {2: "#8f7a70", 3: "#bd423c", 4: "#286a9b"}
    for interval, label in ((2, "early"), (3, "key"), (4, "late")):
        subset = [point for point in points if point[1] == interval]
        ax.scatter([point[2] for point in subset], [point[3] for point in subset],
                   color=colors[interval], s=55, label=label)
    lower = min(x.min(), y.min()) * 0.85
    upper = max(x.max(), y.max()) * 1.15
    ax.plot([lower, upper], [lower, upper], color="#666666", linestyle="--", linewidth=1)
    ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel="Exact-input output error",
           ylabel="Autoregressive next-step error", title=f"Burgers local proxy (n=9, rho={rho:.3f})")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(DEST / "local_proxy_scatter.png", dpi=180)
    plt.close(fig)

    panels = {}
    for name, seeds, template in (
        ("Development", (42, 3407, 10086, 7, 2024), "burgers_q50_seed{seed}_n250_unified_baseline"),
        ("Confirmation", (101, 1009, 5003, 12007, 65537),
         "formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline"),
    ):
        for seed in seeds:
            source = ROOT / template.format(seed=seed)
            final_residual = {}
            for line in (source / "train_history.jsonl").read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("phase") == "lbfgsb" and record.get("record_type") == "trace":
                    final_residual[int(record["interval"])] = float(record["sse_n"])
            next_errors = read_json(source / "eval_metrics.json")["step_relative_errors"]
            for interval in (3, 4, 5, 6):
                panels.setdefault(interval, {}).setdefault(name, []).append(
                    (final_residual[interval], next_errors[interval + 2])
                )
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (interval, groups) in zip(axes.flat, panels.items()):
        for name, values in groups.items():
            values = np.asarray(values)
            rho = spearmanr(values[:, 0], values[:, 1]).statistic
            ax.scatter(values[:, 0], values[:, 1], s=45,
                       color="#bd423c" if name == "Development" else "#286a9b",
                       label=f"{name} (rho={rho:.1f})")
        ax.set(title=f"Interval {interval}: residual vs next-step error",
               xlabel="Final training residual", ylabel="Error one interval later")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(DEST / "residual_next_error_scatter.png", dpi=180)
    plt.close(fig)
    print(f"{len(rows)} paired rows -> {DEST}")


if __name__ == "__main__":
    main()
