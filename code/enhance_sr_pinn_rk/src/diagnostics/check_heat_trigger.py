"""Apply the frozen Burgers dimensionless trigger to a Heat baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from select_burgers_parameter_interval import THRESHOLD, dimensionless_indicators


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not (run_dir / "checkpoints/completed.json").exists():
        raise ValueError(f"Baseline is not complete: {run_dir}")
    config = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    if config["equation"]["name"] != "heat_1d":
        raise ValueError("Expected a Heat baseline")
    x = np.load(run_dir / "x_grid.npy")
    prediction = np.load(run_dir / "prediction.npy")
    values = dimensionless_indicators(x, prediction)
    selected = next((i for i, value in enumerate(values) if value >= THRESHOLD), None)
    result = {
        "source_rule": "frozen Burgers threshold",
        "threshold": THRESHOLD,
        "uses_reference_solution": False,
        "indicators": values,
        "selected_interval": selected,
    }
    path = run_dir / "heat_trigger_check.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise ValueError(f"Existing Heat trigger differs: {path}")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("none" if selected is None else selected)


if __name__ == "__main__":
    main()
