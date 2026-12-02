"""Validate residual-gradient enhancement over the t=0.4 -> 0.6 chain."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
COMMON_SRC = REPO_ROOT / "code" / "common_tf"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

from src.data.problems import problem_from_config  # noqa: E402
from src.experiments.run_enhanced_sr_train import (  # noqa: E402
    adam_gradients_with_microbatch,
    compute_loss,
    compute_loss_terms,
    enhancement_for_lbfgs,
    make_batch,
    problem_boundary_values,
    process_peak_memory_mb,
)
from src.models.mlp import build_mlp_from_config  # noqa: E402
from src.models.rk import RKNetwork  # noqa: E402
from src.optim.lbfgsb import minimize_lbfgsb  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402


ARMS = ("baseline", "gradient_prevent", "gradient_continuous")


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def zero_crossing(x: np.ndarray, values: np.ndarray) -> float:
    changes = np.flatnonzero(np.signbit(values[:-1]) != np.signbit(values[1:]))
    if changes.size == 0:
        return float("nan")
    index = int(changes[np.argmin(np.abs(x[changes]))])
    x0, x1 = float(x[index]), float(x[index + 1])
    y0, y1 = float(values[index]), float(values[index + 1])
    return x0 - y0 * (x1 - x0) / (y1 - y0)


def evaluate(prediction: np.ndarray, reference: np.ndarray, x_grid: np.ndarray) -> dict[str, float]:
    error = prediction - reference
    ax = np.abs(x_grid)
    masks = {
        "all": np.ones_like(ax, dtype=bool),
        "shock": ax <= 0.06,
        "mid": (ax > 0.06) & (ax <= 0.3),
        "far": ax > 0.3,
    }
    metrics = {
        name: float(np.linalg.norm(error[mask]) / np.linalg.norm(reference[mask]))
        for name, mask in masks.items()
    }
    metrics["max_absolute_error"] = float(np.max(np.abs(error)))
    metrics["zero_crossing"] = zero_crossing(x_grid, prediction)
    metrics["reference_zero_crossing"] = zero_crossing(x_grid, reference)
    metrics["shock_shift"] = metrics["zero_crossing"] - metrics["reference_zero_crossing"]
    return metrics


def evaluate_interval(
    prediction: np.ndarray,
    reference: np.ndarray,
    x_grid: np.ndarray,
    problem_name: str,
) -> dict[str, float]:
    if problem_name == "viscous_burgers_1d":
        return evaluate(prediction, reference, x_grid)

    error = prediction - reference
    prediction_gradient = np.gradient(prediction, x_grid)
    reference_gradient = np.gradient(reference, x_grid)
    metrics = {
        "all": relative_l2(prediction, reference),
        "max_absolute_error": float(np.max(np.abs(error))),
        "max_spatial_gradient": float(np.max(np.abs(prediction_gradient))),
        "reference_max_spatial_gradient": float(np.max(np.abs(reference_gradient))),
    }
    return metrics


def build_model(config: dict, problem, checkpoint: Path):
    import tensorflow as tf

    network = build_mlp_from_config(config)
    model = RKNetwork(
        network,
        problem,
        stages=int(config["model"]["rk_stages"]),
        dtype=str(config["model"]["dtype"]),
    )
    _ = model(tf.constant(np.zeros((1, 1), dtype=np.float32)))
    model.load_weights(str(checkpoint))
    return model


def teacher_values(teacher, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import tensorflow as tf

    tensor = tf.constant(points.reshape(-1, 1), dtype=teacher.dtype)
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        values = teacher.next_solution(tensor)
    derivatives = tape.batch_jacobian(values, tensor)
    return values.numpy().reshape(-1), derivatives.numpy().reshape(-1)


def gradient_enabled_for_arm(arm: str, interval: int, start_interval: int) -> bool:
    if arm == "baseline":
        return False
    if arm == "gradient_prevent":
        return interval == start_interval
    if arm == "gradient_continuous":
        return True
    raise ValueError(f"Unsupported arm: {arm}")


def gradient_enhancement(
    *,
    enabled: bool,
    weight: float,
    epsilon: float,
    microbatch_size: int,
    apply_to_lbfgs: bool,
    target: str = "all_residuals",
    component_scale: float = 1.0,
) -> dict:
    return {
        "gradient": {
            "enabled": enabled,
            "method": "finite_difference",
            "epsilon": epsilon,
            "target": target,
            "component_scale": component_scale,
            "weighting": "none",
            "normalize": "none",
            "weight": weight,
            "microbatch_size": microbatch_size,
            "apply_to_lbfgs": apply_to_lbfgs,
        },
        "rar": {"enabled": False},
    }


def output_path_for(
    source_dir: Path,
    start_interval: int,
    arm: str,
    weight: float,
    apply_to_lbfgs: bool,
) -> Path:
    weight_tag = format(weight, ".0e").replace("+", "")
    optimizer_tag = "adam_lbfgs" if apply_to_lbfgs else "adam_only"
    return (
        REPO_ROOT
        / "code"
        / "enhance_sr_pinn_rk"
        / "outputs"
        / "validation"
        / "gradient_chain"
        / source_dir.name
        / f"interval_{start_interval:02d}_{start_interval + 1:02d}"
        / f"w_{weight_tag}"
        / optimizer_tag
        / arm
    )


def run_arm(
    *,
    source_dir: Path,
    config: dict,
    arm: str,
    start_interval: int,
    interval_count: int,
    gradient_weight: float,
    gradient_epsilon: float,
    microbatch_size: int,
    apply_to_lbfgs: bool,
    adam_epochs_override: int | None,
    start_interval_adam_epochs_override: int | None,
    lbfgs_max_iter_override: int | None,
    memory_soft_limit_mb: float | None,
    output_dir: Path,
    dry_run: bool,
    overwrite: bool,
    reuse_existing: bool,
    gradient_target: str = "all_residuals",
    component_scale: float = 1.0,
) -> dict:
    import tensorflow as tf

    result_path = output_dir / "result.json"
    if result_path.exists() and reuse_existing and not overwrite:
        print(f"reuse existing result = {result_path}")
        return json.loads(result_path.read_text(encoding="utf-8"))
    if result_path.exists() and not overwrite:
        raise FileExistsError(f"Result exists: {result_path}; pass --overwrite or --reuse-existing")

    seed = int(config["experiment"]["seed"])
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)

    problem = problem_from_config(config)
    boundary_left, boundary_right = problem_boundary_values(problem)
    dtype = str(config["model"]["dtype"])
    checkpoint = source_dir / "checkpoints" / f"interval_{start_interval - 1:02d}_end.weights.h5"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing start checkpoint: {checkpoint}")

    model = build_model(config, problem, checkpoint)
    teacher = build_model(config, problem, checkpoint)
    teacher.trainable = False
    x_grid = np.load(source_dir / "x_grid.npy").reshape(-1)
    reference = np.load(source_dir / "reference.npy")
    source_prediction = np.load(source_dir / "prediction.npy")
    metadata = json.loads((source_dir / "train_metadata.json").read_text(encoding="utf-8"))
    initial_indices = np.asarray(metadata["initial_training_indices"], dtype=np.int64)
    x_train_base = x_grid[initial_indices].reshape(-1, 1)

    start_prediction = model.next_solution(
        tf.constant(x_grid.reshape(-1, 1), dtype=dtype)
    ).numpy().reshape(-1)
    checkpoint_match = float(np.max(np.abs(start_prediction - source_prediction[start_interval])))
    if checkpoint_match > 1.0e-6:
        raise ValueError("Start checkpoint does not reproduce the source prediction")

    later_cfg = config["optimizer"]["later_intervals"]
    configured_adam = int(later_cfg.get("adam_epochs", 0))
    configured_lbfgs = int((later_cfg.get("lbfgs") or {}).get("max_iter", 0))
    adam_epochs = configured_adam if adam_epochs_override is None else int(adam_epochs_override)
    lbfgs_max_iter = configured_lbfgs if lbfgs_max_iter_override is None else int(lbfgs_max_iter_override)
    first_interval_adam_epochs = (
        adam_epochs
        if start_interval_adam_epochs_override is None
        else int(start_interval_adam_epochs_override)
    )
    full_schedule = (
        adam_epochs == configured_adam
        and first_interval_adam_epochs == configured_adam
        and lbfgs_max_iter == configured_lbfgs
    )

    print("=" * 96)
    print(
        f"source={source_dir.name}, arm={arm}, intervals={start_interval}.."
        f"{start_interval + interval_count - 1}, weight={gradient_weight:g}, "
        f"apply_to_lbfgs={apply_to_lbfgs}"
    )
    print(
        f"checkpoint_match={checkpoint_match:.3e}, "
        f"schedule=start Adam {first_interval_adam_epochs}, later Adam {adam_epochs} "
        f"+ L-BFGS {lbfgs_max_iter}"
    )
    print("=" * 96)

    if dry_run:
        return {
            "dry_run": True,
            "source_dir": str(source_dir),
            "arm": arm,
            "start_interval": start_interval,
            "interval_count": interval_count,
            "checkpoint_match_max_abs": checkpoint_match,
            "adam_epochs": adam_epochs,
            "start_interval_adam_epochs": first_interval_adam_epochs,
            "lbfgs_max_iter": lbfgs_max_iter,
        }

    started = time.monotonic()
    interval_results = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for offset, interval in enumerate(range(start_interval, start_interval + interval_count)):
        if offset > 0:
            teacher.set_weights(model.get_weights())

        x_train = x_train_base.copy()
        current_labels_full, _ = teacher_values(teacher, x_grid)
        current_train, current_train_x = teacher_values(teacher, x_train)
        batch = make_batch(
            x_train,
            current_train,
            float(config["train"]["delta_t"]),
            dtype,
            x_left_value=boundary_left,
            x_right_value=boundary_right,
            x_label=x_grid,
            current_label=current_labels_full,
            current_x_derivative=current_train_x,
        )

        gradient_enabled = gradient_enabled_for_arm(arm, interval, start_interval)
        enhancement = gradient_enhancement(
            enabled=gradient_enabled,
            weight=gradient_weight,
            epsilon=gradient_epsilon,
            microbatch_size=microbatch_size,
            apply_to_lbfgs=apply_to_lbfgs,
            target=gradient_target,
            component_scale=component_scale,
        )
        adam = tf.keras.optimizers.Adam(learning_rate=float(config["optimizer"].get("lr", 1.0e-3)))
        if hasattr(adam, "build"):
            adam.build(model.trainable_variables)

        interval_adam_epochs = first_interval_adam_epochs if offset == 0 else adam_epochs
        last_terms = None
        for step in range(interval_adam_epochs):
            if gradient_enabled and microbatch_size > 0:
                terms, gradients = adam_gradients_with_microbatch(
                    model, problem.name, batch, enhancement, microbatch_size
                )
            else:
                with tf.GradientTape() as tape:
                    terms = compute_loss_terms(model, problem.name, batch, enhancement)
                gradients = tape.gradient(terms["loss"], model.trainable_variables)
            adam.apply_gradients(zip(gradients, model.trainable_variables))
            last_terms = terms
            completed = step + 1
            if completed == 1 or completed % 100 == 0 or completed == interval_adam_epochs:
                print(
                    f"interval={interval} Adam {completed}/{interval_adam_epochs} "
                    f"loss={float(terms['loss'].numpy()):.6e} "
                    f"sse_g_loss={float(terms['sse_g_loss'].numpy()):.6e}"
                )
            if memory_soft_limit_mb is not None and process_peak_memory_mb() >= memory_soft_limit_mb:
                raise MemoryError(
                    f"memory soft limit reached: {process_peak_memory_mb():.1f} MB "
                    f">= {memory_soft_limit_mb:.1f} MB"
                )

        lbfgs_result = None
        if lbfgs_max_iter > 0:
            lbfgs_cfg = later_cfg.get("lbfgs") or {}
            lbfgs_enhancement = enhancement_for_lbfgs(enhancement, interval)

            def check_lbfgs_memory(_record: dict) -> None:
                if memory_soft_limit_mb is not None and process_peak_memory_mb() >= memory_soft_limit_mb:
                    raise MemoryError(
                        f"memory soft limit reached during L-BFGS: "
                        f"{process_peak_memory_mb():.1f} MB >= {memory_soft_limit_mb:.1f} MB"
                    )

            lbfgs_result = minimize_lbfgsb(
                model.trainable_variables,
                lambda: compute_loss(model, problem.name, batch, lbfgs_enhancement),
                maxiter=lbfgs_max_iter,
                maxfun=int(lbfgs_cfg.get("max_eval", lbfgs_max_iter)),
                ftol=float(lbfgs_cfg.get("ftol", np.finfo(float).eps)),
                gtol=float(lbfgs_cfg.get("gtol", 1.0e-5)),
                log_every=100,
                iteration_callback=check_lbfgs_memory,
                maxcor=int(lbfgs_cfg.get("maxcor", 50)),
            )

        prediction = model.next_solution(
            tf.constant(x_grid.reshape(-1, 1), dtype=dtype)
        ).numpy().reshape(-1)
        metrics = evaluate_interval(prediction, reference[interval + 1], x_grid, problem.name)
        original_metrics = evaluate_interval(
            source_prediction[interval + 1], reference[interval + 1], x_grid, problem.name
        )
        reproduction_max_abs = float(np.max(np.abs(prediction - source_prediction[interval + 1])))
        interval_result = {
            "interval": interval,
            "input_time": float(config["train"]["start_time"]) + interval * float(config["train"]["delta_t"]),
            "output_time": float(config["train"]["start_time"]) + (interval + 1) * float(config["train"]["delta_t"]),
            "gradient_enabled": gradient_enabled,
            "adam_epochs": interval_adam_epochs,
            "metrics": metrics,
            "original_metrics": original_metrics,
            "baseline_reproduction_max_abs": reproduction_max_abs if arm == "baseline" else None,
            "adam_final": None
            if last_terms is None
            else {
                key: float(last_terms[key].numpy())
                for key in ("loss", "sse_n", "sse_b", "sse_g", "sse_g_loss")
            },
            "lbfgs": lbfgs_result,
        }
        interval_results.append(interval_result)
        np.save(output_dir / f"interval_{interval:02d}_prediction.npy", prediction)
        model.save_weights(str(output_dir / f"interval_{interval:02d}_end.weights.h5"))
        print(f"interval={interval} relL2={metrics['all']:.6e}")
        if arm == "baseline" and full_schedule and reproduction_max_abs > 1.0e-6:
            raise RuntimeError(
                f"Baseline replay failed at interval {interval}: max_abs={reproduction_max_abs:.3e}"
            )
        gc.collect()

    result = {
        "source_dir": str(source_dir),
        "arm": arm,
        "start_interval": start_interval,
        "interval_count": interval_count,
        "gradient_weight": gradient_weight,
        "gradient_epsilon": gradient_epsilon,
        "gradient_target": gradient_target,
        "component_scale": component_scale,
        "microbatch_size": microbatch_size,
        "memory_soft_limit_mb": memory_soft_limit_mb,
        "apply_to_lbfgs": apply_to_lbfgs,
        "checkpoint_match_max_abs": checkpoint_match,
        "adam_epochs": adam_epochs,
        "start_interval_adam_epochs": first_interval_adam_epochs,
        "lbfgs_max_iter": lbfgs_max_iter,
        "full_original_schedule": full_schedule,
        "intervals": interval_results,
        "peak_memory_mb": process_peak_memory_mb(),
        "elapsed_seconds": time.monotonic() - started,
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"result={result_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--arm", choices=(*ARMS, "all"), default="all")
    parser.add_argument("--start-interval", type=int, default=3, help="3 means t=0.4 -> 0.5")
    parser.add_argument("--interval-count", type=int, default=2)
    parser.add_argument("--gradient-weight", type=float, default=1.0e-3)
    parser.add_argument("--gradient-target", choices=("all_residuals", "stage_residuals", "final_residual"), default="all_residuals")
    parser.add_argument("--component-scale", type=float, default=1.0)
    parser.add_argument("--gradient-epsilon", type=float, default=1.0e-3)
    parser.add_argument("--microbatch-size", type=int, default=25)
    parser.add_argument("--apply-to-lbfgs", action="store_true")
    parser.add_argument("--adam-epochs", type=int)
    parser.add_argument(
        "--start-interval-adam-epochs",
        type=int,
        help="Override Adam epochs only for the first interval in the chain",
    )
    parser.add_argument("--lbfgs-max-iter", type=int)
    parser.add_argument("--memory-soft-limit-mb", type=float, default=12000.0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    if args.start_interval <= 0:
        raise ValueError("start-interval must be positive because validation loads the preceding checkpoint")
    if args.interval_count <= 0:
        raise ValueError("interval-count must be positive")
    if args.start_interval_adam_epochs is not None and args.start_interval_adam_epochs <= 0:
        raise ValueError("start-interval-adam-epochs must be positive")
    if args.gradient_weight <= 0.0 or args.gradient_epsilon <= 0.0 or args.microbatch_size <= 0:
        raise ValueError("gradient weight, epsilon, and microbatch size must be positive")
    if not np.isfinite(args.component_scale) or args.component_scale <= 0:
        raise ValueError("component-scale must be finite and positive")
    if args.memory_soft_limit_mb is not None and args.memory_soft_limit_mb <= 0.0:
        raise ValueError("memory-soft-limit-mb must be positive")

    source_dir = args.run_dir.resolve()
    config = load_yaml(source_dir / "config.resolved.json")
    max_interval = args.start_interval + args.interval_count - 1
    if max_interval + 1 >= np.load(source_dir / "reference.npy").shape[0]:
        raise ValueError("Requested interval chain exceeds the saved reference time grid")

    arms = ARMS if args.arm == "all" else (args.arm,)
    for arm in arms:
        output_dir = (
            args.output_dir.resolve() / arm
            if args.output_dir is not None
            else output_path_for(
                source_dir,
                args.start_interval,
                arm,
                args.gradient_weight,
                args.apply_to_lbfgs,
            )
        )
        run_arm(
            source_dir=source_dir,
            config=config,
            arm=arm,
            start_interval=args.start_interval,
            interval_count=args.interval_count,
            gradient_weight=args.gradient_weight,
            gradient_epsilon=args.gradient_epsilon,
            microbatch_size=args.microbatch_size,
            apply_to_lbfgs=args.apply_to_lbfgs,
            adam_epochs_override=args.adam_epochs,
            start_interval_adam_epochs_override=args.start_interval_adam_epochs,
            lbfgs_max_iter_override=args.lbfgs_max_iter,
            memory_soft_limit_mb=args.memory_soft_limit_mb,
            output_dir=output_dir,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            reuse_existing=args.reuse_existing,
            gradient_target=args.gradient_target,
            component_scale=args.component_scale,
        )
        gc.collect()


if __name__ == "__main__":
    main()
