"""PDE definitions and reference data loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class Domain:
    x_min: float
    x_max: float
    t_min: float
    t_max: float


@dataclass(frozen=True)
class Problem:
    name: str
    domain: Domain
    initial_condition: Callable[[np.ndarray], np.ndarray]
    boundary_type: str
    viscosity: float | None = None
    diffusion: float | None = None
    reaction_coefficient: float | None = None


def burgers_initial_condition(x: np.ndarray) -> np.ndarray:
    return -np.sin(np.pi * x)


def allen_cahn_initial_condition(x: np.ndarray) -> np.ndarray:
    return (x**2) * np.cos(np.pi * x)


def heat_initial_condition(x: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * x)


def get_problem(name: str) -> Problem:
    if name == "viscous_burgers_1d":
        return Problem(
            name=name,
            domain=Domain(-1.0, 1.0, 0.0, 1.0),
            initial_condition=burgers_initial_condition,
            boundary_type="dirichlet",
            viscosity=0.01 / np.pi,
        )
    if name == "allen_cahn_1d":
        return Problem(
            name=name,
            domain=Domain(-1.0, 1.0, 0.0, 1.0),
            initial_condition=allen_cahn_initial_condition,
            boundary_type="periodic",
            diffusion=1.0e-4,
            reaction_coefficient=5.0,
        )
    if name == "heat_1d":
        return Problem(
            name=name,
            domain=Domain(-1.0, 1.0, 0.0, 1.0),
            initial_condition=heat_initial_condition,
            boundary_type="dirichlet",
            diffusion=0.01,
        )
    raise ValueError(f"Unsupported problem: {name}")


def problem_from_config(config: dict) -> Problem:
    equation = config["equation"]
    problem = get_problem(str(equation["name"]))
    if "viscosity" not in equation and "initial_amplitude" not in equation:
        return problem
    if problem.name != "viscous_burgers_1d":
        raise ValueError("Burgers equation overrides require viscous_burgers_1d")
    viscosity = float(equation.get("viscosity", problem.viscosity))
    if not np.isfinite(viscosity) or viscosity <= 0:
        raise ValueError("equation.viscosity must be finite and positive")
    amplitude = float(equation.get("initial_amplitude", 1.0))
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("equation.initial_amplitude must be finite and positive")
    return Problem(
        name=problem.name,
        domain=problem.domain,
        initial_condition=lambda x: -amplitude * np.sin(np.pi * x),
        boundary_type=problem.boundary_type,
        viscosity=viscosity,
    )


def load_reference(path: str | Path, x_key: str, t_key: str, u_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = loadmat(path)
    x = np.asarray(data[x_key], dtype=np.float64).reshape(-1)
    t = np.asarray(data[t_key], dtype=np.float64).reshape(-1)
    u = np.asarray(data[u_key], dtype=np.float64)
    if u.shape == (x.shape[0], t.shape[0]):
        u = u.T
    if u.shape != (t.shape[0], x.shape[0]):
        raise ValueError("Reference solution shape must match (nt, nx) or (nx, nt).")
    return x, t, u


def interpolate_time(reference: np.ndarray, source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    if reference.shape[0] != source_t.shape[0]:
        raise ValueError("Reference time dimension mismatch.")
    return np.stack([np.interp(target_t, source_t, trace) for trace in reference.T], axis=1)

