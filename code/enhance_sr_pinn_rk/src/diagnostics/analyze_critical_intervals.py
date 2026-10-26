"""Compute reference-free interval indicators from saved baseline predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
DEV_SEEDS = (42, 3407, 10086, 7, 2024)
CONFIRM_SEEDS = (101, 1009, 5003, 12007, 65537)


def run_dir_for(seed: int, panel: str) -> Path:
    if panel == "dev":
        name = f"burgers_q50_seed{seed}_n250_unified_baseline"
        return REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "outputs" / name
    name = f"burgers_q50_seed{seed}_n250_formal_baseline"
    return REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "outputs" / "formal_gradient" / name


def indicators(x: np.ndarray, values: np.ndarray) -> dict[str, float]:
    ux = np.gradient(values, x, edge_order=2)
    uxx = np.gradient(ux, x, edge_order=2)
    abs_ux = np.abs(ux)
    threshold = 0.5 * float(abs_ux.max())
    mask = abs_ux >= threshold
    width = float(x[mask].max() - x[mask].min()) if np.any(mask) else 0.0
    return {
        "max_abs_ux": float(abs_ux.max()),
        "max_abs_uxx": float(np.abs(uxx).max()),
        "high_gradient_width_half_max": width,
    }


def analyze_run(seed: int, panel: str) -> dict:
    run_dir = run_dir_for(seed, panel)
    prediction = np.load(run_dir / "prediction.npy")
    x = np.load(run_dir / "x_grid.npy").reshape(-1)
    metrics = json.loads((run_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    time_grid = np.asarray(metrics["time_grid"], dtype=np.float64)
    rows = []
    previous_gradient = None
    for index, time_value in enumerate(time_grid):
        current = indicators(x, prediction[index])
        current["time"] = float(time_value)
        current["state_index"] = index
        current["gradient_growth_ratio"] = (
            None if previous_gradient is None else current["max_abs_ux"] / previous_gradient
        )
        rows.append(current)
        previous_gradient = current["max_abs_ux"]
    intervals = []
    for interval in range(len(rows) - 1):
        start = rows[interval]
        end = rows[interval + 1]
        intervals.append(
            {
                "interval": interval,
                "input_time": start["time"],
                "output_time": end["time"],
                "input_max_abs_ux": start["max_abs_ux"],
                "input_max_abs_uxx": start["max_abs_uxx"],
                "input_high_gradient_width_half_max": start[
                    "high_gradient_width_half_max"
                ],
                "output_max_abs_ux": end["max_abs_ux"],
                "output_max_abs_uxx": end["max_abs_uxx"],
                "output_high_gradient_width_half_max": end["high_gradient_width_half_max"],
                "gradient_growth_ratio": end["gradient_growth_ratio"],
            }
        )
    return {
        "seed": seed,
        "panel": panel,
        "run_dir": str(run_dir.relative_to(REPO_ROOT)),
        "states": rows,
        "intervals": intervals,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "code"
        / "enhance_sr_pinn_rk"
        / "outputs"
        / "validation"
        / "critical_intervals"
        / "burgers_baseline_indicators.json",
    )
    args = parser.parse_args()

    runs = [analyze_run(seed, "dev") for seed in DEV_SEEDS]
    runs.extend(analyze_run(seed, "confirm") for seed in CONFIRM_SEEDS)
    result = {
        "definition": {
            "max_abs_ux": "max_x |du_teacher/dx| from the saved prediction grid",
            "gradient_growth_ratio": "S_n / S_(n-1)",
            "high_gradient_width_half_max": "span where |du/dx| >= 0.5 max|du/dx|",
            "uses_reference_solution": False,
        },
        "runs": runs,
        "frozen_rule": {
            "selected_on_panel": "dev",
            "trigger": "first interval whose input_max_abs_ux >= 50.0",
            "threshold": 50.0,
            "expected_interval": 3,
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("panel seed interval input->output input|max ux| output|max ux| growth input_width")
    for run in runs:
        for row in run["intervals"]:
            print(
                f"{run['panel']:7s} {run['seed']:5d} {row['interval']:2d} "
                f"{row['input_time']:.1f}->{row['output_time']:.1f} "
                f"{row['input_max_abs_ux']:.6f} "
                f"{row['output_max_abs_ux']:.6f} "
                f"{row['gradient_growth_ratio']:.6f} "
                f"{row['input_high_gradient_width_half_max']:.6f}"
            )
    print(f"result={output}")


if __name__ == "__main__":
    main()
