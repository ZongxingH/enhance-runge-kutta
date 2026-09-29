"""Compare propagation-aware experiments against matching A250 prefixes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


OUTPUT_ROOT = Path("code/enhance_sr_pinn_rk/outputs")
RUNS = {
    "C-final-R20": OUTPUT_ROOT / "burgers_q50_seed42_n250_rar_final_replace",
    "P2-screen": OUTPUT_ROOT / "validation" / "screen_runs" / "burgers_q50_seed42_n250_p2_screen_t06",
    "P5-screen": OUTPUT_ROOT / "validation" / "screen_runs" / "burgers_q50_seed42_n250_p5_screen_t06",
    "P2": OUTPUT_ROOT / "burgers_q50_seed42_n250_p2",
    "P5": OUTPUT_ROOT / "burgers_q50_seed42_n250_p5",
    "P2-PR": OUTPUT_ROOT / "burgers_q50_seed42_n250_p2_rar_final",
    "P5-PR": OUTPUT_ROOT / "burgers_q50_seed42_n250_p5_rar_final",
    "P2-PG": OUTPUT_ROOT / "burgers_q50_seed42_n250_p2_gradient_early",
    "P5-PG": OUTPUT_ROOT / "burgers_q50_seed42_n250_p5_gradient_early",
    "P2-PGR": OUTPUT_ROOT / "burgers_q50_seed42_n250_p2_gradient_early_rar_final",
    "P5-PGR": OUTPUT_ROOT / "burgers_q50_seed42_n250_p5_gradient_early_rar_final",
}
BASELINE = Path("code/sr_pinn_rk/outputs/burgers_q50_seed42_n250")


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def metrics(prediction: np.ndarray, reference: np.ndarray, time_grid: np.ndarray) -> dict[str, float]:
    errors = np.asarray([relative_l2(prediction[index], reference[index]) for index in range(prediction.shape[0])])
    return {
        "propagated_relative_l2_error": relative_l2(prediction[1:], reference[1:]),
        "max_step_relative_l2_error": float(np.max(errors[1:])),
        "endpoint_relative_l2_error": float(errors[-1]),
        "step_error_auc": float(np.trapz(errors[1:], time_grid[1:])),
        "max_absolute_error": float(np.max(np.abs(prediction - reference))),
    }


def main() -> None:
    baseline_prediction = np.load(BASELINE / "prediction.npy")
    baseline_reference = np.load(BASELINE / "reference.npy")
    baseline_time = np.asarray(json.loads((BASELINE / "eval_metrics.json").read_text())["time_grid"])
    rows = []
    for name, directory in RUNS.items():
        prediction_path = directory / "prediction.npy"
        if not prediction_path.exists():
            continue
        prediction = np.load(prediction_path)
        reference = np.load(directory / "reference.npy")
        count = prediction.shape[0]
        if reference.shape != prediction.shape or count > baseline_prediction.shape[0]:
            raise ValueError(f"Incompatible output under {directory}")
        run_metrics = metrics(prediction, reference, baseline_time[:count])
        baseline_metrics = metrics(baseline_prediction[:count], baseline_reference[:count], baseline_time[:count])
        row = {"run": name, "through_time": float(baseline_time[count - 1]), **run_metrics}
        for key, value in run_metrics.items():
            row[f"vs_a250_{key}_pct"] = (value / baseline_metrics[key] - 1.0) * 100.0
        rows.append(row)
        print(
            f"{name}: through_t={row['through_time']:.1f}, "
            f"propagated={run_metrics['propagated_relative_l2_error']:.6e} "
            f"({row['vs_a250_propagated_relative_l2_error_pct']:+.2f}% vs A), "
            f"endpoint={run_metrics['endpoint_relative_l2_error']:.6e} "
            f"({row['vs_a250_endpoint_relative_l2_error_pct']:+.2f}% vs A)"
        )
    output_dir = OUTPUT_ROOT / "validation" / "propagation_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
