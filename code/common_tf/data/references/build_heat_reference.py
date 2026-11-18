"""Generate an analytic heat-equation reference on the Burgers evaluation grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "heat_sine.mat"
DIFFUSION = 0.01


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    benchmark = loadmat(HERE / "burgers_shock.mat")
    x = np.asarray(benchmark["x"], dtype=np.float64).reshape(-1)
    t = np.asarray(benchmark["t"], dtype=np.float64).reshape(-1)
    solution = np.sin(np.pi * x[:, None]) * np.exp(-DIFFUSION * np.pi**2 * t[None, :])
    savemat(OUTPUT, {"x": x[:, None], "t": t[:, None], "usol": solution})
    print(f"{OUTPUT.name}: shape={solution.shape}, diffusion={DIFFUSION}")


if __name__ == "__main__":
    main()
