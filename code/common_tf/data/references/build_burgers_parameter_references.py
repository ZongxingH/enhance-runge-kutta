"""Generate converged Burgers references for the two new viscosity settings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat, savemat


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "burgers_shock.mat"
VISCOSITY_FACTORS = (0.005, 0.02)
FINE_NX = 4096
FINE_DT = 5.0e-5


def solve(
    viscosity: float,
    nx: int,
    dt: float,
    x_target: np.ndarray,
    t_target: np.ndarray,
    amplitude: float = 1.0,
) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, nx, endpoint=False)
    modes = np.fft.fftfreq(nx) * nx
    wave_numbers = np.pi * modes
    keep = np.abs(modes) <= nx // 3
    diffusion_half_step = np.exp(-viscosity * wave_numbers**2 * dt / 2.0)
    u = -amplitude * np.sin(np.pi * x)

    def advection(values: np.ndarray) -> np.ndarray:
        spectrum = np.fft.fft(values)
        spectrum[~keep] = 0
        smooth = np.fft.ifft(spectrum).real
        derivative = np.fft.ifft(1j * wave_numbers * spectrum).real
        product = np.fft.fft(-smooth * derivative)
        product[~keep] = 0
        return np.fft.ifft(product).real

    targets = {int(round(float(time) / dt)): index for index, time in enumerate(t_target)}
    if any(abs(step * dt - t_target[index]) > 1.0e-10 for step, index in targets.items()):
        raise ValueError("Reference times must be multiples of dt")
    snapshots = np.empty((x_target.size, t_target.size), dtype=np.float64)
    for step in range(max(targets) + 1):
        if step in targets:
            periodic_x = np.append(x, 1.0)
            periodic_u = np.append(u, u[0])
            snapshots[:, targets[step]] = CubicSpline(periodic_x, periodic_u, bc_type="periodic")(x_target)
        if step == max(targets):
            break
        u = np.fft.ifft(diffusion_half_step * np.fft.fft(u)).real
        k1 = advection(u)
        k2 = advection(u + dt * k1 / 2.0)
        k3 = advection(u + dt * k2 / 2.0)
        k4 = advection(u + dt * k3)
        u += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        u = np.fft.ifft(diffusion_half_step * np.fft.fft(u)).real
    if not np.isfinite(snapshots).all():
        raise ValueError("Non-finite reference solution")
    return snapshots


def relative_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / np.linalg.norm(right))


def main() -> None:
    benchmark = loadmat(BENCHMARK)
    x = np.asarray(benchmark["x"], dtype=np.float64).reshape(-1)
    t = np.asarray(benchmark["t"], dtype=np.float64).reshape(-1)
    for factor in VISCOSITY_FACTORS:
        viscosity = factor / np.pi
        coarse = solve(viscosity, 2048, 1.0e-4, x, t)
        spatial = solve(viscosity, FINE_NX, 1.0e-4, x, t)
        fine = solve(viscosity, FINE_NX, FINE_DT, x, t)
        spatial_error = max(relative_difference(coarse[:, i], spatial[:, i]) for i in range(t.size))
        temporal_error = max(relative_difference(spatial[:, i], fine[:, i]) for i in range(t.size))
        if spatial_error > 5.0e-4 or temporal_error > 5.0e-4:
            raise ValueError(
                f"nu={factor}/pi reference did not converge: "
                f"space={spatial_error:.3e}, time={temporal_error:.3e}"
            )
        path = HERE / f"burgers_nu_{factor:.3f}_over_pi.mat"
        if path.exists():
            raise FileExistsError(f"Reference already exists: {path}")
        savemat(path, {"x": x.reshape(-1, 1), "t": t.reshape(-1, 1), "usol": fine})
        metadata = {
            "equation": "u_t + u*u_x = nu*u_xx",
            "viscosity": viscosity,
            "initial_condition": "-sin(pi*x)",
            "solver": "Strang Fourier diffusion + dealiased spectral RK4 advection",
            "fine_nx": FINE_NX,
            "fine_dt": FINE_DT,
            "max_spatial_check_relative_l2": spatial_error,
            "max_temporal_check_relative_l2": temporal_error,
            "reference_grid": str(BENCHMARK.relative_to(HERE)),
        }
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"{path.name}: space={spatial_error:.3e}, time={temporal_error:.3e}")


if __name__ == "__main__":
    main()
