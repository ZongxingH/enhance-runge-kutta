"""Build the predeclared unseen Burgers initial-condition reference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from build_burgers_parameter_references import relative_difference, solve


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "burgers_shock.mat"
OUTPUT = HERE / "burgers_initial_amplitude_0p8.mat"
AMPLITUDE = 0.8
VISCOSITY = 0.01 / np.pi
TOLERANCE = 1.0e-5


def main() -> None:
    grid = loadmat(BENCHMARK)
    x = np.asarray(grid["x"], dtype=np.float64).reshape(-1)
    t = np.asarray(grid["t"], dtype=np.float64).reshape(-1)
    coarse = solve(VISCOSITY, 2048, 1.0e-4, x, t, AMPLITUDE)
    spatial = solve(VISCOSITY, 4096, 1.0e-4, x, t, AMPLITUDE)
    fine = solve(VISCOSITY, 4096, 5.0e-5, x, t, AMPLITUDE)
    spatial_error = max(relative_difference(coarse[:, i], spatial[:, i]) for i in range(t.size))
    temporal_error = max(relative_difference(spatial[:, i], fine[:, i]) for i in range(t.size))
    if spatial_error >= TOLERANCE or temporal_error >= TOLERANCE:
        raise ValueError(f"Reference refinement failed: space={spatial_error:.3e}, time={temporal_error:.3e}")
    if OUTPUT.exists() or OUTPUT.with_suffix(".json").exists():
        raise FileExistsError(f"Reference already exists: {OUTPUT}")
    savemat(OUTPUT, {"x": x.reshape(-1, 1), "t": t.reshape(-1, 1), "usol": fine})
    metadata = {
        "equation": "u_t + u*u_x = nu*u_xx",
        "viscosity": VISCOSITY,
        "initial_condition": "-0.8*sin(pi*x)",
        "solver": "Strang Fourier diffusion + dealiased spectral RK4 advection",
        "fine_nx": 4096,
        "fine_dt": 5.0e-5,
        "max_spatial_check_relative_l2": spatial_error,
        "max_temporal_check_relative_l2": temporal_error,
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{OUTPUT.name}: space={spatial_error:.3e}, time={temporal_error:.3e}")


if __name__ == "__main__":
    main()
