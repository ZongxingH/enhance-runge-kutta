"""Audit the frozen Burgers trigger on resampled saved predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "code/enhance_sr_pinn_rk/outputs/formal_gradient"
OUTPUT = ROOT / "code/enhance_sr_pinn_rk/outputs/validation/q2_discretization/grid_indicator_audit.json"
SEEDS = (101, 1009, 5003, 12007, 65537)
GRIDS = (128, 256, 512)
THRESHOLD = 0.40


def main() -> None:
    rows = []
    for seed in SEEDS:
        run = BASE / f"burgers_q50_seed{seed}_n250_formal_baseline"
        x = np.load(run / "x_grid.npy").reshape(-1)
        prediction = np.load(run / "prediction.npy")
        if prediction.shape != (9, 256) or x.size != 256:
            raise ValueError(f"Unexpected source grid for seed {seed}")
        grids = {}
        for count in GRIDS:
            target_x = np.linspace(x[0], x[-1], count)
            values = PchipInterpolator(x, prediction, axis=1)(target_x)
            spacing = float(np.median(np.diff(target_x)))
            indicators = [
                spacing * float(np.max(np.abs(np.gradient(row, target_x, edge_order=2))))
                / float(np.max(np.abs(row)))
                for row in values[:-1]
            ]
            grids[str(count)] = {
                "first_trigger": next((i for i, value in enumerate(indicators) if value >= THRESHOLD), None),
                "indicators": indicators,
            }
        rows.append({"seed": seed, "grids": grids})
    report = {
        "method": "PCHIP resampling of existing 256-point baseline predictions; no retraining",
        "threshold": THRESHOLD,
        "grids": list(GRIDS),
        "rows": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists() and json.loads(OUTPUT.read_text(encoding="utf-8")) != report:
        raise ValueError(f"Existing audit differs: {OUTPUT}")
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["seed"], {grid: row["grids"][str(grid)]["first_trigger"] for grid in GRIDS})
    print(OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
