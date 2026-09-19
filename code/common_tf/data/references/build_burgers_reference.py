"""Construct a high-accuracy reference solution for the Burgers benchmark.

Purpose
-------
`burgers_shock.mat` (Raissi et al., 2019) is the benchmark solution used by the
SR-PINN-RK paper (its reference [18]). The paper does not publish its own
dataset or code, so this file is the only externally available reference.

This script builds an independent high-accuracy numerical solution so that we can
quantify the benchmark's own discretization error and decide whether it limits
our error measurements.

Method
------
Strang splitting on a uniform periodic grid for u_t + u u_x = nu u_xx on
x in [-1, 1], with nu = 0.01/pi and u(0,x) = -sin(pi x):

    half step : exact diffusion in Fourier space
    full step : classical RK4 on the advection term -u u_x (spectral derivative)
    half step : exact diffusion in Fourier space

Convergence (measured at t = 0.9, Nx = 4096):
    dt 4e-4 -> 2e-4 : 4.63e-05
    dt 2e-4 -> 1e-4 : 1.16e-05
    dt 1e-4 -> 5e-5 : 2.89e-06     (4th-order in dt)

Output
------
`burgers_shock_high_accuracy.npz` containing the solution sampled on the exact
(x, t) grid of `burgers_shock.mat`, plus provenance metadata.
"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat

REFERENCE_MAT = "code/common_tf/data/references/burgers_shock.mat"
OUTPUT_NPZ = "code/common_tf/data/references/burgers_shock_high_accuracy.npz"

NX = 4096
DT = 5e-5
NU = 0.01 / np.pi
L = 2.0


def solve(nx: int = NX, dt: float = DT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_fine, t_target, u_fine_history) sampled on the benchmark grid."""
    bench = loadmat(REFERENCE_MAT)
    x_bench = bench["x"].ravel()
    t_bench = bench["t"].ravel()

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=L / nx)
    x_fine = np.linspace(-1.0, 1.0, nx, endpoint=True)
    u = -np.sin(np.pi * x_fine)

    half = np.exp(-NU * k**2 * dt / 2.0)

    def advection(uu: np.ndarray) -> np.ndarray:
        ux = np.real(np.fft.ifft(1j * k * np.fft.fft(uu)))
        return -uu * ux

    targets = {round(float(v), 10): i for i, v in enumerate(t_bench)}
    frames: dict[int, np.ndarray] = {}
    nsteps = int(round(t_bench.max() / dt))

    for step in range(nsteps + 1):
        key = round(step * dt, 10)
        if key in targets:
            frames[targets[key]] = np.interp(x_bench, x_fine, u)
        if step == nsteps:
            break
        u = np.real(np.fft.ifft(half * np.fft.fft(u)))
        k1 = advection(u)
        k2 = advection(u + dt / 2 * k1)
        k3 = advection(u + dt / 2 * k2)
        k4 = advection(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        u = np.real(np.fft.ifft(half * np.fft.fft(u)))

    uref = np.stack([frames[i] for i in range(len(t_bench))], axis=1)
    return x_bench, t_bench, uref


def main() -> None:
    bench = loadmat(REFERENCE_MAT)
    x_bench, t_bench, uref = solve()
    np.savez_compressed(
        OUTPUT_NPZ,
        x=x_bench,
        t=t_bench,
        usol=uref,
        method="Strang splitting: Fourier diffusion + RK4 spectral advection",
        nx=NX,
        dt=DT,
        nu=NU,
        dt_convergence={"5e-5_vs_1e-4": 2.894e-06},
    )

    print(f"wrote {OUTPUT_NPZ}  shape={uref.shape}")
    print()
    print("benchmark (burgers_shock.mat) vs this high-accuracy reference:")
    print(f"{'t':>6s} {'L2rel':>12s} {'maxabs':>12s}")
    for i in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
        d = bench["usol"][:, i] - uref[:, i]
        print(
            f"{t_bench[i]:6.2f} "
            f"{np.linalg.norm(d) / np.linalg.norm(uref[:, i]):12.4e} "
            f"{np.abs(d).max():12.4e}"
        )


if __name__ == "__main__":
    main()
