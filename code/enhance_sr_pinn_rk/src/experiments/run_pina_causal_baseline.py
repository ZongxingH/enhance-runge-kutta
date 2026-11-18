"""Run a time-causal PINN comparison on the same PDE instances and time grid."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from pina import Condition, LabelTensor, Trainer
from pina.domain import CartesianDomain
from pina.equation import Equation
from pina.equation.zoo import FixedValue
from pina.model import FeedForward
from pina.problem.zoo import AllenCahnProblem, BurgersProblem
from pina.solver import CausalPhysicsInformedSingleModelSolver, PhysicsInformedSingleModelSolver


REPO_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_ROOT = REPO_ROOT / "code/enhance_sr_pinn_rk/outputs/modern_baseline/development"
START_TIME = 0.1
END_TIME = 0.9


class FixedInitialModel(torch.nn.Module):
    def __init__(self, equation: str, x_grid: np.ndarray, initial: np.ndarray, hidden_dim: int, hidden_layers: int):
        super().__init__()
        self.equation = equation
        if equation == "allen_cahn":
            knots = np.append(x_grid, 1.0)
            values = np.append(initial, initial[0])
            spline = CubicSpline(knots, values, bc_type="periodic")
        else:
            knots = x_grid
            spline = CubicSpline(knots, initial, bc_type="natural")
        self.register_buffer("knots", torch.as_tensor(knots, dtype=torch.float32))
        self.register_buffer("coefficients", torch.as_tensor(spline.c, dtype=torch.float32))
        self.network = FeedForward(3 if equation == "allen_cahn" else 2, 1, inner_size=hidden_dim, n_layers=hidden_layers)

    def initial_state(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.as_subclass(torch.Tensor).reshape(-1).contiguous()
        indices = torch.searchsorted(self.knots, flat).clamp(1, self.knots.numel() - 1) - 1
        offset = flat - self.knots[indices]
        c = self.coefficients[:, indices]
        return (((c[0] * offset + c[1]) * offset + c[2]) * offset + c[3]).reshape(-1, 1)

    def forward(self, points: LabelTensor) -> LabelTensor:
        x = points.extract("x")
        t = points.extract("t")
        if self.equation == "allen_cahn":
            features = torch.cat((torch.cos(torch.pi * x), torch.sin(torch.pi * x), t), dim=1)
            boundary_factor = 1.0
        else:
            features = torch.cat((x, t), dim=1)
            boundary_factor = 1.0 - x.square()
        prediction = self.initial_state(x) + (t - START_TIME) * boundary_factor * self.network(features)
        return LabelTensor(prediction, labels=["u"])


def previous_time_weights(loss: torch.Tensor, epsilon: float) -> torch.Tensor:
    previous_loss = torch.cat((torch.zeros_like(loss[:1]), torch.cumsum(loss[:-1], dim=0)), dim=0)
    return torch.exp(-epsilon * previous_loss)


class PaperCausalSolver(CausalPhysicsInformedSingleModelSolver):
    def _compute_weights(self, loss):
        return previous_time_weights(loss, self.eps)


def make_problem(equation: str, x_grid: np.ndarray, initial: np.ndarray):
    x_values = torch.as_tensor(x_grid, dtype=torch.float32)
    initial_values = torch.as_tensor(initial, dtype=torch.float32)

    def initial_residual(points: LabelTensor, prediction: LabelTensor):
        x = points.extract("x")
        query = x.as_subclass(torch.Tensor).reshape(-1).clamp(float(x_values[0]), float(x_values[-1]))
        right = torch.searchsorted(x_values.to(x.device), query).clamp(1, x_values.numel() - 1)
        left = right - 1
        xv = x_values.to(x.device)
        uv = initial_values.to(x.device)
        weight = (query - xv[left]) / (xv[right] - xv[left])
        target = uv[left] + weight * (uv[right] - uv[left])
        return prediction - target.reshape(-1, 1)

    spatial = CartesianDomain({"x": [-1.0, 1.0]})
    temporal = CartesianDomain({"t": [START_TIME, END_TIME]})
    initial_domain = spatial.update(CartesianDomain({"t": START_TIME}))
    domain = spatial.update(temporal)

    if equation == "burgers":
        class ComparisonProblem(BurgersProblem):
            def __init__(self):
                self.temporal_domain = temporal
                self.domains = {
                    "D": domain,
                    "t0": initial_domain,
                    "boundary": domain.partial(),
                }
                self.conditions = {
                    "t0": Condition(domain="t0", equation=Equation(initial_residual)),
                    "boundary": Condition(domain="boundary", equation=FixedValue(0.0)),
                }
                super().__init__(nu=0.01 / np.pi)

        return ComparisonProblem()

    class ComparisonProblem(AllenCahnProblem):
        def __init__(self):
            self.temporal_domain = temporal
            self.domains = {"D": domain, "t0": initial_domain}
            self.conditions = {"t0": Condition(domain="t0", equation=Equation(initial_residual))}
            super().__init__(alpha=1.0e-4, beta=5.0)

    return ComparisonProblem()


def peak_memory_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def run(args: argparse.Namespace) -> Path:
    if args.accelerator == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable in this Python environment")
    if args.equation == "burgers":
        source = REPO_ROOT / f"code/enhance_sr_pinn_rk/outputs/formal_gradient/burgers_q50_seed{args.seed}_n250_formal_baseline"
        if not source.exists():
            source = REPO_ROOT / f"code/enhance_sr_pinn_rk/outputs/burgers_q50_seed{args.seed}_n250_unified_baseline"
    else:
        source = REPO_ROOT / f"code/enhance_sr_pinn_rk/outputs/allen_cahn_q50_seed{args.seed}_n200_formal_baseline"
        if not source.exists():
            source = REPO_ROOT / f"code/enhance_sr_pinn_rk/outputs/allen_cahn_q50_seed{args.seed}_n200_unified_baseline"
    output = (args.output_dir or OUTPUT_ROOT / args.equation / f"seed{args.seed}" / args.arm).resolve()
    result_path = output / "result.json"
    if result_path.exists():
        if args.reuse_existing:
            return result_path
        raise FileExistsError(result_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    x_grid = np.load(source / "x_grid.npy")
    reference = np.load(source / "reference.npy")
    time_grid = np.array([START_TIME + 0.1 * i for i in range(9)])
    if reference.shape != (9, x_grid.size):
        raise ValueError("Source reference is incompatible with the comparison grid")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    problem = make_problem(args.equation, x_grid, reference[0])
    problem.discretise_domain(n=args.spatial_points, mode="random", domains=["D", "t0"])
    if args.equation == "burgers":
        problem.discretise_domain(n=args.spatial_points, mode="random", domains=["boundary"])
    model = FixedInitialModel(args.equation, x_grid, reference[0], args.hidden_dim, args.hidden_layers)

    if args.arm == "causal":
        solver = PaperCausalSolver(
            problem, model, eps=args.causal_epsilon, n_steps=args.time_steps, regularized_conditions="D"
        )
    else:
        solver = PhysicsInformedSingleModelSolver(problem, model)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    trainer = Trainer(
        solver,
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=args.progress_bar,
        enable_model_summary=False,
        default_root_dir=str(output),
    )
    training_device = str(trainer.strategy.root_device)
    trainer.train()
    if args.accelerator == "mps":
        torch.mps.synchronize()
    elapsed = time.monotonic() - started

    predictions = []
    device = next(solver.model.parameters()).device
    with torch.no_grad():
        for time_value in time_grid:
            points = LabelTensor(
                torch.as_tensor(np.column_stack((x_grid, np.full_like(x_grid, time_value))), dtype=torch.float32),
                labels=["x", "t"],
            )
            predictions.append(solver.model(points.to(device)).detach().cpu().numpy().reshape(-1))
    prediction = np.stack(predictions)
    errors = [float(np.linalg.norm(p - r) / np.linalg.norm(r)) for p, r in zip(prediction, reference)]
    result = {
        "equation": args.equation,
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "spatial_points_per_condition": args.spatial_points,
        "time_steps": args.time_steps if args.arm == "causal" else None,
        "causal_epsilon": args.causal_epsilon if args.arm == "causal" else None,
        "hidden_dim": args.hidden_dim,
        "hidden_layers": args.hidden_layers,
        "accelerator": args.accelerator,
        "training_device": training_device,
        "reference_initial_time": START_TIME,
        "uses_future_reference_for_training": False,
        "initial_condition": "exact known t=0.1 snapshot via fixed cubic spline",
        "allen_cahn_periodic_condition": "exact periodic feature map" if args.equation == "allen_cahn" else None,
        "relative_l2_by_time": errors,
        "time_grid": time_grid.tolist(),
        "endpoint_relative_l2": errors[-1],
        "error_auc": float(np.trapz(errors[1:], time_grid[1:])),
        "wall_clock_seconds": elapsed,
        "peak_memory_mb": peak_memory_mb(),
        "torch_version": torch.__version__,
        "pina_version": "0.3.1",
        "causal_weight_definition": "exp(-epsilon * sum of strictly earlier time-slice losses)"
        if args.arm == "causal"
        else None,
    }
    np.save(output / "prediction.npy", prediction)
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--equation", choices=("burgers", "allen_cahn"), required=True)
    parser.add_argument("--arm", choices=("causal", "standard"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--spatial-points", type=int, default=16)
    parser.add_argument("--time-steps", type=int, default=9)
    parser.add_argument("--causal-epsilon", type=float, default=100.0)
    parser.add_argument("--hidden-dim", type=int, default=50)
    parser.add_argument("--hidden-layers", type=int, default=3)
    parser.add_argument("--accelerator", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.spatial_points <= 0 or args.time_steps <= 0:
        raise ValueError("Training counts must be positive")
    print(run(args))


if __name__ == "__main__":
    main()
