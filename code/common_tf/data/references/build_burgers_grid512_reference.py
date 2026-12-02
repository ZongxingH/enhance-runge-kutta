"""Build and verify a 512-point Burgers reference for P2-1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from build_burgers_parameter_references import relative_difference, solve


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "burgers_shock_grid512.mat"


def main() -> None:
    benchmark = loadmat(HERE / "burgers_shock.mat")
    x = np.linspace(-1.0, 1.0, 512)
    t = np.asarray(benchmark["t"], dtype=float).reshape(-1)
    viscosity = 0.01 / np.pi
    coarse = solve(viscosity, 2048, 1.0e-4, x, t)
    spatial = solve(viscosity, 4096, 1.0e-4, x, t)
    fine = solve(viscosity, 4096, 5.0e-5, x, t)
    space_error = max(relative_difference(coarse[:, i], spatial[:, i]) for i in range(t.size))
    time_error = max(relative_difference(spatial[:, i], fine[:, i]) for i in range(t.size))
    if max(space_error, time_error) >= 1.0e-5:
        raise ValueError(f"Reference refinement failed: space={space_error:.3e}, time={time_error:.3e}")
    if OUTPUT.exists() or OUTPUT.with_suffix(".json").exists():
        raise FileExistsError(f"Reference already exists: {OUTPUT}")
    savemat(OUTPUT, {"x": x.reshape(-1, 1), "t": t.reshape(-1, 1), "usol": fine})
    metadata = {
        "equation": "u_t + u*u_x = nu*u_xx",
        "viscosity": viscosity,
        "initial_condition": "-sin(pi*x)",
        "solver": "Strang Fourier diffusion + dealiased spectral RK4 advection",
        "evaluation_points": 512,
        "fine_nx": 4096,
        "fine_dt": 5.0e-5,
        "max_spatial_check_relative_l2": space_error,
        "max_temporal_check_relative_l2": time_error,
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{OUTPUT.name}: space={space_error:.3e}, time={time_error:.3e}")


if __name__ == "__main__":
    main()
