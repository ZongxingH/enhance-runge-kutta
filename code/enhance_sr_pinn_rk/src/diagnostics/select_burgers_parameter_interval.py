"""Select a Burgers intervention interval using only saved baseline predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


THRESHOLD = 0.40


def dimensionless_indicators(x: np.ndarray, prediction: np.ndarray) -> list[float]:
    spacing = float(np.median(np.diff(x)))
    return [
        spacing * float(np.max(np.abs(np.gradient(row, x, edge_order=2))))
        / float(np.max(np.abs(row)))
        for row in prediction[:-1]
    ]


def select_interval(run_dir: Path) -> dict:
    if not (run_dir / "checkpoints" / "completed.json").exists():
        raise ValueError(f"Baseline is not complete: {run_dir}")
    config = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    if config["equation"]["name"] != "viscous_burgers_1d":
        raise ValueError("This rule is defined only for viscous Burgers")
    x = np.load(run_dir / "x_grid.npy").reshape(-1)
    prediction = np.load(run_dir / "prediction.npy")
    count = int(config["train"]["interval_count"])
    if prediction.shape != (count + 1, x.size) or not np.isfinite(prediction).all():
        raise ValueError("Baseline prediction has the wrong shape or non-finite values")
    indicators = dimensionless_indicators(x, prediction)
    selected = next((index for index, value in enumerate(indicators) if value >= THRESHOLD), None)
    return {
        "rule": "first input interval with dx * max|u_x| / max|u| >= 0.40",
        "threshold": THRESHOLD,
        "uses_reference_solution": False,
        "indicators": indicators,
        "selected_interval": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    result = select_interval(run_dir)
    path = run_dir / "critical_interval_indicator.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != result:
            raise ValueError(f"Existing interval decision differs from the frozen rule: {path}")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["selected_interval"] if result["selected_interval"] is not None else "none")


if __name__ == "__main__":
    main()
