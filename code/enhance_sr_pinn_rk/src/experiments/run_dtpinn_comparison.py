"""Adapt the authors' dtPINN training class to the frozen thesis PDE tasks."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.stats import qmc


REPO = Path(__file__).resolve().parents[4]
AUTHORS = Path("/tmp/r4-dtpinn-audit")
EXPECTED_COMMIT = "8fb93d0"


def author_classes():
    commit = subprocess.check_output(
        ["git", "-C", str(AUTHORS), "rev-parse", "HEAD"], text=True
    ).strip()
    if not commit.startswith(EXPECTED_COMMIT):
        raise ValueError(f"Unexpected dtPINN source revision: {commit}")
    # scipy's Latin hypercube replaces the unavailable pyDOE sampling dependency.
    def lhs(dim, samples):
        return qmc.LatinHypercube(d=dim, seed=int(np.random.randint(2**31))).random(samples)

    if "pyDOE" not in sys.modules:
        sys.modules["pyDOE"] = types.SimpleNamespace(lhs=lhs)
    sys.path.insert(0, str(AUTHORS / "source"))
    from misc_helper import combine_layers, get_userPar
    from neuralNetwork_helper import dtPINN, tensor
    from trainingData_helper import generate_trainData

    return commit, combine_layers, get_userPar, dtPINN, tensor, generate_trainData


def source_dir(equation: str, seed: int) -> Path:
    output = REPO / "code/enhance_sr_pinn_rk/outputs"
    if equation == "burgers":
        formal = output / f"formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline"
        development = output / f"burgers_q50_seed{seed}_n250_unified_baseline"
    else:
        formal = output / f"allen_cahn_q50_seed{seed}_n200_formal_baseline"
        development = output / f"allen_cahn_q50_seed{seed}_n200_unified_baseline"
    path = formal if seed in (101, 1009, 5003, 12007, 65537) else development
    if not (path / "checkpoints/completed.json").exists():
        raise FileNotFoundError(f"Completed source baseline not found: {path}")
    return path


class Problem:
    def __init__(self, equation: str, x: np.ndarray, initial: np.ndarray):
        self.equation = equation
        self.initial = CubicSpline(
            x, initial, bc_type="periodic" if equation == "allen_cahn" else "natural"
        )

    def IC(self, x):
        return self.initial(x)

    def partials(self):
        return ["u_t", "u_x", "u_xx"]

    def bound_partials(self):
        return ["u_x"] if self.equation == "allen_cahn" else []

    def PDE(self, values):
        u, u_t, u_x, u_xx = values
        if self.equation == "burgers":
            return u_t + u * u_x - (0.01 / np.pi) * u_xx
        return u_t - 1.0e-4 * u_xx + 5.0 * u * (u.square() - 1.0)


def run(args: argparse.Namespace) -> Path:
    if args.arm == "standard" and not args.paper_schedule:
        raise ValueError("The standard arm uses the same paper-style optimizer schedule")
    commit, combine_layers, get_userPar, dtPINN, tensor, generate_trainData = author_classes()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    source = source_dir(args.equation, args.seed)
    source_config = json.loads((source / "config.resolved.json").read_text(encoding="utf-8"))
    interval_count = 2 if args.smoke or args.benchmark else 8
    partitions = 1 if args.arm == "standard" else interval_count
    time_grid = float(source_config["train"]["start_time"]) + float(
        source_config["train"]["delta_t"]
    ) * np.arange(interval_count + 1, dtype=np.float64)
    x_eval = np.load(source / "x_grid.npy").reshape(-1)
    initial = np.load(source / "reference.npy", mmap_mode="r")[0].copy()
    if args.equation == "allen_cahn":
        x_train = np.append(x_eval, 1.0)
        initial_train = np.append(initial, initial[0])
    else:
        x_train = x_eval
        initial_train = initial
    problem = Problem(args.equation, x_train, initial_train)

    # The author's data generator uses u_exact only to form optional boundary labels.
    # Pass zeros for every future state; the initial state comes from Problem.IC.
    time_mesh, space_mesh = np.meshgrid(time_grid, x_train)
    data = {
        "tmin": float(time_grid[0]), "tmax": float(time_grid[-1]),
        "xmin": float(x_train[0]), "xmax": float(x_train[-1]),
        "t_num": len(time_grid), "x_num": len(x_train),
        "t_exact": time_mesh.ravel(), "x_exact": space_mesh.ravel(),
        "u_exact": np.zeros(time_mesh.size, dtype=np.float64),
    }
    encoding = int(args.equation == "allen_cahn")
    modes = (10 if args.paper_schedule else 3) if encoding else 0
    hidden = [8, 8] if args.smoke else [50, 50, 50, 50]
    layers = combine_layers(encoding, modes, hidden)
    adam_steps = 1 if args.smoke else 500 if args.paper_schedule else 10 if args.benchmark else 1000
    lbfgs_steps = 1 if args.smoke else 500 if args.paper_schedule else 5 if args.benchmark else 500
    spatial_points = 8 if args.smoke else 100 if args.paper_schedule else 32
    temporal_points = 8 if args.smoke else 10 if args.paper_schedule else 16
    boundary_points = 8 if args.smoke else 20 if args.paper_schedule else 8
    layer_mask = [1] * (len(layers) - 1)
    user = get_userPar(
        str(output), "new", encoding, modes, 2.0, layers,
        [adam_steps, 0.001], [0.1, lbfgs_steps, None, -1, -1, 50],
        0, 0, spatial_points, interval_count * temporal_points,
        interval_count * spatial_points * temporal_points,
        16 if args.smoke else 200, interval_count * boundary_points,
        16 if args.smoke else 200, "lhs" if args.paper_schedule else "grid",
        partitions, float(time_grid[-1] - time_grid[0]) / partitions,
        1, 1, ["u"], layer_mask, layer_mask,
        "none", [], problem,
        (1.0e-2 if args.smoke else 1.0e-7) if args.paper_schedule else -1.0,
        100.0, int(args.equation == "burgers"),
    )
    user.update(verbose=0, animation=0, save_fig=0, show_fig=0, log=0)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = generate_trainData(data, user)
    if np.any(data["u_exact"]) or np.any(data["ub_dirichlet_max_decomp"]) or np.any(data["ub_dirichlet_min_decomp"]):
        raise ValueError("Future reference values entered the training data")

    model = dtPINN(data, user)
    parameter_count = sum(parameter.numel() for parameter in model.net_params)
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir()
    started = time.monotonic()
    interval_costs = []
    optimizer_calls = []
    def save_interval(interval):
        torch.save(
            {"network": model.u_dnet[interval].state_dict(),
             "activation": model.a_list[interval].state_dict()},
            output / f"checkpoints/interval_{interval:02d}.pt",
        )

    if args.paper_schedule:
        segment_started = time.monotonic()
        adam_result = model.train_adam(0, [], 0)
        optimizer_state, optimizer, previous_state = [], 0, 0
        calls = [0] * partitions
        loops = [0] * partitions
        end_condition_triggered = False
        if int(adam_result[3]) == 1:
            save_interval(0)
            interval_costs.append(time.monotonic() - segment_started)
            segment_started = time.monotonic()
        max_loops = 10 if args.smoke else 5 if args.benchmark else 100
        for loop in range(max_loops):
            active = model.num_partitions - 1
            result = model.train_lbfgs(previous_state, optimizer_state, optimizer)
            optimizer_state, optimizer = result[0], result[1]
            calls[active] += int(result[2])
            loops[active] += 1
            print(f"loop={loop + 1} interval={active} closures={result[2]} "
                  f"active_intervals={model.num_partitions}", flush=True)
            if int(result[3]) == 1:
                save_interval(active)
                interval_costs.append(time.monotonic() - segment_started)
                segment_started = time.monotonic()
                previous_state = 0
            else:
                previous_state = 1
            if int(result[4]) == 1:
                end_condition_triggered = True
                break
        complete = model.num_partitions == partitions and loops[-1] > 0 and end_condition_triggered
        if complete:
            save_interval(partitions - 1)
            interval_costs.append(time.monotonic() - segment_started)
        optimizer_calls = [
            {"interval": i, "adam_iterations": int(adam_result[2]) if i == 0 else 0,
             "lbfgs_closure_calls": calls[i], "lbfgs_loops": loops[i]}
            for i in range(partitions)
        ]
    else:
        for interval in range(interval_count):
            interval_started = time.monotonic()
            adam_result = model.train_adam(0, [], 0)
            lbfgs_result = model.train_lbfgs(0, [], 0)
            interval_costs.append(time.monotonic() - interval_started)
            optimizer_calls.append({
                "interval": interval,
                "adam_iterations": int(adam_result[2]),
                "lbfgs_closure_calls": int(lbfgs_result[2]),
            })
            save_interval(interval)
            if interval + 1 < interval_count:
                model.stacked_decomp()
            print(f"interval={interval} elapsed_seconds={interval_costs[-1]:.2f}", flush=True)
        complete = True
        end_condition_triggered = False
    elapsed = time.monotonic() - started

    if not complete:
        result = {
            "candidate": "dtPINN paper-style schedule" if args.arm == "decomposed" else "author-framework standard PINN",
            "author_commit": commit, "equation": args.equation, "seed": args.seed,
            "arm": args.arm,
            "completed": False, "trained_partitions": model.num_partitions - 1,
            "max_lbfgs_loops": max_loops, "optimizer_calls": optimizer_calls,
            "end_condition_triggered": end_condition_triggered,
            "elapsed_seconds": elapsed,
            "parameter_count": parameter_count,
            "uses_future_reference_for_training": False,
        }
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"incomplete result={output / 'result.json'}", flush=True)
        return output / "result.json"

    predictions = []
    with torch.no_grad():
        for index, value in enumerate(time_grid):
            network_index = min(max(0, index - 1), partitions - 1)
            t = tensor(np.full(x_eval.size, value))
            x = tensor(x_eval)
            output_state = model.forward(
                model.u_dnet[network_index], t, x, model.a_list[network_index]()
            )
            predictions.append(output_state.detach().numpy().reshape(-1))
    prediction = np.stack(predictions)
    reference = np.load(source / "reference.npy")[: interval_count + 1]
    errors = np.linalg.norm(prediction - reference, axis=1) / np.linalg.norm(reference, axis=1)
    result = {
        "candidate": "dtPINN stacked decomposition with transfer learning"
        if args.arm == "decomposed" else "author-framework standard PINN",
        "author_commit": commit,
        "equation": args.equation,
        "arm": args.arm,
        "seed": args.seed,
        "smoke": args.smoke,
        "benchmark": args.benchmark,
        "paper_schedule": args.paper_schedule,
        "completed": True,
        "end_condition_triggered": end_condition_triggered,
        "device": "cpu",
        "parameter_count": parameter_count,
        "interval_count": interval_count,
        "training_partitions": partitions,
        "adam_steps_per_interval": adam_steps,
        "lbfgs_max_iter_per_interval": lbfgs_steps,
        "hidden_layers": hidden,
        "spatial_points_per_interval": spatial_points,
        "temporal_points_per_interval": temporal_points,
        "uses_future_reference_for_training": False,
        "initial_time": float(time_grid[0]),
        "time_grid": time_grid.tolist(),
        "step_relative_errors": errors.tolist(),
        "endpoint_relative_l2": float(errors[-1]),
        "error_auc": float(np.trapz(errors[1:], time_grid[1:])),
        "interval_elapsed_seconds": interval_costs,
        "optimizer_calls": optimizer_calls,
        "elapsed_seconds": elapsed,
        "peak_process_memory_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024 * 1024),
    }
    np.save(output / "prediction.npy", prediction)
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"result={output / 'result.json'}", flush=True)
    return output / "result.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--equation", choices=("burgers", "allen_cahn"), required=True)
    parser.add_argument("--arm", choices=("decomposed", "standard"), default="decomposed")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--paper-schedule", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
