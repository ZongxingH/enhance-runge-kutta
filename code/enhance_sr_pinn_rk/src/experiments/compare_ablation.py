"""Summarize the fixed-250 Burgers ablation matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_RUNS = {
    "A250": Path("code/sr_pinn_rk/outputs/burgers_q50_seed42_n250"),
    "B250": Path("code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_gradient_final"),
    "R250": Path("code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_random_replace"),
    "C250": Path("code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_replace"),
    "C250-R50": Path("code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_replace50"),
    "C250-500-800": Path("code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_replace_500_800"),
    "D250": Path("code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_gfinal_rar_replace"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code/enhance_sr_pinn_rk/outputs/ablation_comparison"),
    )
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def run_metrics(directory: Path) -> dict:
    prediction = np.load(directory / "prediction.npy")
    reference = np.load(directory / "reference.npy")
    if prediction.shape != reference.shape:
        raise ValueError(f"Shape mismatch under {directory}: {prediction.shape} != {reference.shape}")
    step_errors = [relative_l2(prediction[index], reference[index]) for index in range(prediction.shape[0])]
    saved_path = directory / "eval_metrics.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8")) if saved_path.exists() else {}
    time_grid = saved.get("time_grid", list(range(prediction.shape[0])))
    return {
        "relative_l2_error": relative_l2(prediction, reference),
        "propagated_relative_l2_error": relative_l2(prediction[1:], reference[1:]),
        "max_step_relative_l2_error": float(max(step_errors)),
        "endpoint_relative_l2_error": float(step_errors[-1]),
        "step_error_auc": float(np.trapz(step_errors[1:], time_grid[1:])),
        "max_absolute_error": float(np.max(np.abs(prediction - reference))),
        "wall_clock_seconds": saved.get("wall_clock_seconds"),
        "rar_elapsed_seconds": saved.get("rar_elapsed_seconds"),
        "peak_memory_mb": saved.get("peak_memory_mb"),
    }


def main() -> None:
    args = parse_args()
    missing = [name for name, directory in DEFAULT_RUNS.items() if not (directory / "prediction.npy").exists()]
    if missing and not args.allow_missing:
        raise FileNotFoundError(f"Missing completed runs: {', '.join(missing)}")

    rows = {name: run_metrics(directory) for name, directory in DEFAULT_RUNS.items() if name not in missing}
    error_metrics = [
        "relative_l2_error",
        "propagated_relative_l2_error",
        "max_step_relative_l2_error",
        "endpoint_relative_l2_error",
        "step_error_auc",
        "max_absolute_error",
    ]
    interaction = {}
    if all(name in rows for name in ("A250", "B250", "C250", "D250")):
        for metric in error_metrics:
            values = {name: max(float(rows[name][metric]), np.finfo(float).tiny) for name in ("A250", "B250", "C250", "D250")}
            interaction[metric] = {
                "log_interaction": math.log(values["D250"]) - math.log(values["B250"]) - math.log(values["C250"]) + math.log(values["A250"]),
                "d_better_than_b": values["D250"] < values["B250"],
                "d_better_than_c": values["D250"] < values["C250"],
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"runs": rows, "missing_runs": missing, "interaction": interaction}
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    fieldnames = ["run", *next(iter(rows.values())).keys()] if rows else ["run"]
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, metrics in rows.items():
            writer.writerow({"run": name, **metrics})

    for name, metrics in rows.items():
        print(
            f"{name}: propagated_L2={metrics['propagated_relative_l2_error']:.6e}, "
            f"max_step={metrics['max_step_relative_l2_error']:.6e}, "
            f"endpoint={metrics['endpoint_relative_l2_error']:.6e}"
        )
    if interaction:
        print("interaction: negative log_interaction plus D<B and D<C indicates synergy")
        for metric, values in interaction.items():
            print(f"  {metric}: {values}")


if __name__ == "__main__":
    main()
