"""Time the frozen high-accuracy Burgers reference solve without overwriting it."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from build_burgers_reference import DT, NX, OUTPUT_NPZ, REFERENCE_MAT, solve


def main() -> None:
    started = time.monotonic()
    x, t, solution = solve()
    elapsed = time.monotonic() - started

    existing = np.load(OUTPUT_NPZ)
    reference = loadmat(REFERENCE_MAT)
    benchmark = np.asarray(reference["usol"], dtype=np.float64)
    saved = np.asarray(existing["usol"], dtype=np.float64)
    if solution.shape != saved.shape or not np.allclose(solution, saved, rtol=0.0, atol=1.0e-12):
        raise ValueError("Timed solve does not reproduce the saved high-accuracy reference")

    output = Path("code/enhance_sr_pinn_rk/outputs/validation/numerical_timing")
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "reference_file": str(OUTPUT_NPZ),
        "benchmark_file": str(REFERENCE_MAT),
        "method": "Strang splitting: Fourier diffusion + RK4 spectral advection",
        "nx": NX,
        "dt": DT,
        "grid_shape": list(solution.shape),
        "reproduces_saved_reference": True,
        "benchmark_t09_relative_l2": float(
            np.linalg.norm(benchmark[:, -1] - solution[:, -1]) / np.linalg.norm(solution[:, -1])
        ),
        "elapsed_seconds": elapsed,
    }
    (output / "burgers_reference_timing.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
