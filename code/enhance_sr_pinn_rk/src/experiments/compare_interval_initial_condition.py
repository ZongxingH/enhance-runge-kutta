"""Compare propagated-teacher and exact-reference initial states for one interval.

The experiment restarts interval ``n`` from ``interval_{n-1}_end.weights.h5``.
The initial-state comparison uses the same starting weights, optimizer schedule,
and recorded RAR replacement trajectory. It changes only the interval state:

* ``teacher``: the saved interval ``n-1`` model output (normal autoregression)
* ``phase_corrected``: the teacher state translated to match the reference zero crossing
* ``exact``: the reference solution at the same input time

With an exact state fixed, ``--model-init both`` separately compares inherited
interval weights against a deterministic fresh initialization.

For the t=0.5 -> 0.6 transition, use ``--interval 4``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

REPO_ROOT = Path(__file__).resolve().parents[4]
COMMON_SRC = REPO_ROOT / "code" / "common_tf"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

from src.data.problems import get_problem  # noqa: E402
from src.experiments.run_enhanced_sr_train import (  # noqa: E402
    compute_loss,
    compute_loss_terms,
    enhancement_for_interval,
    enhancement_for_lbfgs,
    make_batch,
)
from src.models.mlp import build_mlp_from_config  # noqa: E402
from src.models.rk import RKNetwork  # noqa: E402
from src.optim.lbfgsb import minimize_lbfgsb  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def perturb_model_parameters(model, relative_scale: float, direction_seed: int) -> float:
    if relative_scale <= 0.0:
        raise ValueError("parameter relative scale must be positive")
    rng = np.random.RandomState(direction_seed)
    weights = model.get_weights()
    parameter_norm = float(np.sqrt(sum(np.sum(np.square(value)) for value in weights)))
    directions = [rng.normal(size=value.shape).astype(value.dtype) for value in weights]
    direction_norm = float(np.sqrt(sum(np.sum(np.square(value)) for value in directions)))
    step = relative_scale * parameter_norm / direction_norm
    model.set_weights([value + step * direction for value, direction in zip(weights, directions)])
    return relative_scale * parameter_norm


def resolve_output_dir(output_root: Path | None, run_dir: Path, interval: int) -> Path:
    root = (
        output_root.resolve()
        if output_root is not None
        else REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "outputs" / "validation" / "initial_condition"
    )
    return root / run_dir.name / f"interval_{interval:02d}"


def zero_crossing(x: np.ndarray, values: np.ndarray) -> float:
    changes = np.flatnonzero(np.signbit(values[:-1]) != np.signbit(values[1:]))
    if changes.size == 0:
        return float("nan")
    index = int(changes[np.argmin(np.abs(x[changes]))])
    x0, x1 = float(x[index]), float(x[index + 1])
    y0, y1 = float(values[index]), float(values[index + 1])
    return x0 - y0 * (x1 - x0) / (y1 - y0)


def phase_correction_shift(
    x_grid: np.ndarray,
    teacher_values: np.ndarray,
    reference_values: np.ndarray,
) -> float:
    """Return the input translation that aligns the teacher zero crossing."""
    teacher_crossing = zero_crossing(x_grid, teacher_values)
    reference_crossing = zero_crossing(x_grid, reference_values)
    if not np.isfinite(teacher_crossing) or not np.isfinite(reference_crossing):
        raise ValueError("Cannot phase-correct a state without finite zero crossings")
    return float(teacher_crossing - reference_crossing)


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


def build_model(config: dict, problem, checkpoint: Path | None = None):
    import tensorflow as tf

    network = build_mlp_from_config(config)
    model = RKNetwork(
        network,
        problem,
        stages=int(config["model"]["rk_stages"]),
        dtype=str(config["model"]["dtype"]),
    )
    _ = model(tf.constant(np.zeros((1, 1), dtype=np.float32)))
    if checkpoint is not None:
        model.load_weights(str(checkpoint))
    return model


def source_values(
    source: str,
    points: np.ndarray,
    teacher,
    exact_spline,
    phase_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    if source == "exact":
        flat = points.reshape(-1)
        return exact_spline(flat).reshape(-1), exact_spline(flat, 1).reshape(-1)

    if source not in {"teacher", "phase_corrected", "phase_perturbed"}:
        raise ValueError(f"Unsupported initial-state source: {source}")

    import tensorflow as tf

    tensor = tf.constant(points.reshape(-1, 1), dtype=teacher.dtype)
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        if source == "phase_corrected":
            model_points = tensor + phase_shift
        elif source == "phase_perturbed":
            model_points = tensor + phase_shift * (1.0 - tf.square(tensor))
        else:
            model_points = tensor
        values = teacher.next_solution(model_points)
    derivatives = tape.batch_jacobian(values, tensor)
    return values.numpy().reshape(-1), derivatives.numpy().reshape(-1)


def replay_rar_event(
    event: dict,
    x_train: np.ndarray,
    source: str,
    teacher,
    exact_spline,
    phase_shift: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = list(map(float, x_train.reshape(-1)))
    for removed in event.get("removed_x", []):
        distances = np.abs(np.asarray(values) - float(removed))
        index = int(np.argmin(distances))
        if float(distances[index]) > 1.0e-9:
            raise ValueError(f"Cannot replay removal x={removed}; closest distance={distances[index]:.3e}")
        values.pop(index)
    values.extend(map(float, event.get("selected_x", [])))
    updated_x = np.asarray(sorted(values), dtype=np.float64).reshape(-1, 1)
    labels, derivatives = source_values(source, updated_x, teacher, exact_spline, phase_shift)
    return updated_x, labels, derivatives


def run_arm(
    *,
    source: str,
    model_init: str,
    run_dir: Path,
    output_dir: Path,
    config: dict,
    interval: int,
    adam_epochs_override: int | None,
    lbfgs_max_iter_override: int | None,
    dry_run: bool,
    overwrite: bool,
    reuse_existing: bool,
    phase_perturbation: float,
    parameter_relative_scale: float,
    parameter_direction_seed: int,
) -> dict:
    import tensorflow as tf

    seed = int(config.get("experiment", {}).get("seed", 1234))
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)

    problem = get_problem(str(config["equation"]["name"]))
    dtype = str(config["model"]["dtype"])
    checkpoint = run_dir / "checkpoints" / f"interval_{interval - 1:02d}_end.weights.h5"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing interval-start checkpoint: {checkpoint}")
    model = build_model(
        config,
        problem,
        checkpoint if model_init in {"inherited", "perturbed"} else None,
    )
    teacher = build_model(config, problem, checkpoint)
    teacher.trainable = False
    parameter_perturbation_norm = None
    if model_init == "perturbed":
        parameter_perturbation_norm = perturb_model_parameters(
            model, parameter_relative_scale, parameter_direction_seed
        )

    x_grid = np.load(run_dir / "x_grid.npy").reshape(-1)
    reference = np.load(run_dir / "reference.npy")
    prediction = np.load(run_dir / "prediction.npy")
    if interval <= 0 or interval + 1 >= reference.shape[0]:
        raise ValueError(f"interval must be in [1, {reference.shape[0] - 2}], got {interval}")

    metadata = json.loads((run_dir / "train_metadata.json").read_text(encoding="utf-8"))
    initial_indices = np.asarray(metadata["initial_training_indices"], dtype=np.int64)
    x_train = x_grid[initial_indices].reshape(-1, 1)
    exact_spline = CubicSpline(x_grid, reference[interval], bc_type="natural")
    phase_shift = 0.0
    if source == "phase_corrected":
        teacher_values, _ = source_values("teacher", x_grid.reshape(-1, 1), teacher, exact_spline)
        phase_shift = phase_correction_shift(x_grid, teacher_values, reference[interval])
    elif source == "phase_perturbed":
        phase_shift = float(phase_perturbation)
    current_labels_full, _ = source_values(
        source, x_grid.reshape(-1, 1), teacher, exact_spline, phase_shift
    )
    current_train, current_train_x = source_values(
        source, x_train, teacher, exact_spline, phase_shift
    )

    start_prediction = model.next_solution(tf.constant(x_grid.reshape(-1, 1), dtype=dtype)).numpy().reshape(-1)
    checkpoint_match = (
        float(np.max(np.abs(start_prediction - prediction[interval])))
        if model_init == "inherited"
        else None
    )
    start_prediction_error = relative_l2(start_prediction, reference[interval])
    input_error = relative_l2(current_labels_full, reference[interval])

    enhancement_cfg = config.get("enhancement", {}) or {}
    interval_enhancement = enhancement_for_interval(enhancement_cfg, interval)
    if bool((interval_enhancement.get("gradient") or {}).get("enabled", False)):
        raise ValueError("Gradient-enhanced runs are intentionally unsupported by this validation experiment")

    recorded_events = [
        event for event in metadata.get("rar_events", []) if int(event.get("interval", -1)) == interval
    ]
    events_by_trigger = {str(event["trigger"]): event for event in recorded_events}
    phase_cfg = config["optimizer"]["initial_interval" if interval == 0 else "later_intervals"]
    configured_adam_epochs = int(phase_cfg.get("adam_epochs", 0))
    configured_lbfgs_iter = int((phase_cfg.get("lbfgs") or {}).get("max_iter", 0))
    adam_epochs = configured_adam_epochs if adam_epochs_override is None else int(adam_epochs_override)
    lbfgs_max_iter = configured_lbfgs_iter if lbfgs_max_iter_override is None else int(lbfgs_max_iter_override)

    print("=" * 92)
    print(
        f"{run_dir.name}: interval {interval} "
        f"(t={0.1 + 0.1 * interval:.1f}->{0.2 + 0.1 * interval:.1f}), "
        f"source={source}, model_init={model_init}"
    )
    print("=" * 92)
    if checkpoint_match is not None:
        print(f"start checkpoint match max_abs = {checkpoint_match:.3e}")
    else:
        print(f"start model relative L2         = {start_prediction_error:.6e} (fresh initialization)")
    print(f"input relative L2 vs exact     = {input_error:.6e}")
    if source in {"phase_corrected", "phase_perturbed"}:
        print(f"teacher input translation      = {phase_shift:+.6e}")
    print(f"training points                = {x_train.shape[0]}")
    print(f"recorded RAR events            = {[event['trigger'] for event in recorded_events]}")
    print(f"schedule                       = Adam {adam_epochs} + L-BFGS {lbfgs_max_iter}")

    if checkpoint_match is not None and checkpoint_match > 1.0e-6:
        raise ValueError("Loaded interval-start checkpoint does not reproduce the saved prediction row")
    if dry_run:
        replay_x = x_train.copy()
        replay_counts = []
        for event in recorded_events:
            replay_x, _, _ = replay_rar_event(
                event, replay_x, source, teacher, exact_spline, phase_shift
            )
            replay_counts.append(int(replay_x.shape[0]))
        print(f"dry-run replay point counts     = {replay_counts}")
        return {
            "source": source,
            "model_initialization": model_init,
            "dry_run": True,
            "interval": interval,
            "checkpoint_match_max_abs": checkpoint_match,
            "start_prediction_relative_l2": start_prediction_error,
            "input_relative_l2": input_error,
            "phase_correction_shift": phase_shift if source == "phase_corrected" else None,
            "phase_perturbation": phase_shift if source == "phase_perturbed" else None,
            "recorded_rar_triggers": [event["trigger"] for event in recorded_events],
            "replay_point_counts": replay_counts,
        }

    if source == "phase_perturbed":
        shift_tag = f"{phase_shift:+.0e}".replace("+", "p").replace("-", "m")
        arm_name = f"phase_perturbed_{shift_tag}"
    else:
        if model_init == "inherited":
            arm_name = source
        elif model_init == "perturbed":
            scale_tag = f"{parameter_relative_scale:.0e}".replace("+", "")
            arm_name = f"{source}_parameter_{scale_tag}_dir{parameter_direction_seed}"
        else:
            arm_name = f"{source}_reinitialized"
    result_path = output_dir / arm_name / "result.json"
    if result_path.exists() and reuse_existing and not overwrite:
        print(f"reuse existing result           = {result_path}")
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if int(existing.get("adam_epochs", -1)) != adam_epochs or int(
            existing.get("lbfgs_max_iter", -1)
        ) != lbfgs_max_iter:
            raise ValueError("Existing result uses a different optimizer schedule; cannot reuse it")
        if existing.get("source") != source or existing.get("model_initialization", "inherited") != model_init:
            raise ValueError("Existing result does not match the requested experiment arm")
        return existing
    if result_path.exists() and not overwrite:
        raise FileExistsError(f"Result exists: {result_path}; pass --overwrite to replace it")
    result_path.parent.mkdir(parents=True, exist_ok=True)

    def rebuild_batch():
        return make_batch(
            x_train,
            current_train,
            float(config["train"]["delta_t"]),
            dtype,
            x_left_value=float(x_grid.min()),
            x_right_value=float(x_grid.max()),
            x_label=x_grid,
            current_label=current_labels_full,
            current_x_derivative=current_train_x,
        )

    batch = rebuild_batch()
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(config["optimizer"].get("lr", 1.0e-3)))
    if hasattr(optimizer, "build"):
        optimizer.build(model.trainable_variables)
    started = time.monotonic()

    for step in range(adam_epochs):
        with tf.GradientTape() as tape:
            terms = compute_loss_terms(model, problem.name, batch, interval_enhancement)
            loss = terms["loss"]
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        completed_step = step + 1
        if completed_step == 1 or completed_step % 100 == 0 or completed_step == adam_epochs:
            print(f"  Adam {completed_step:4d}/{adam_epochs}: loss={float(loss.numpy()):.6e}")
        trigger = f"adam_step_{completed_step}"
        if trigger in events_by_trigger:
            x_train, current_train, current_train_x = replay_rar_event(
                events_by_trigger[trigger], x_train, source, teacher, exact_spline, phase_shift
            )
            batch = rebuild_batch()
            print(f"  replay {trigger}: points={x_train.shape[0]}")

    lbfgs_result = None
    if lbfgs_max_iter > 0:
        lbfgs_cfg = phase_cfg.get("lbfgs") or {}
        lbfgs_enhancement = enhancement_for_lbfgs(interval_enhancement, interval)
        lbfgs_result = minimize_lbfgsb(
            model.trainable_variables,
            lambda: compute_loss(model, problem.name, batch, lbfgs_enhancement),
            maxiter=lbfgs_max_iter,
            maxfun=int(lbfgs_cfg.get("max_eval", lbfgs_max_iter)),
            ftol=float(lbfgs_cfg.get("ftol", np.finfo(float).eps)),
            gtol=float(lbfgs_cfg.get("gtol", 1.0e-5)),
            log_every=100,
            maxcor=int(lbfgs_cfg.get("maxcor", 50)),
        )

    output_prediction = model.next_solution(
        tf.constant(x_grid.reshape(-1, 1), dtype=dtype)
    ).numpy().reshape(-1)
    metrics = evaluate(output_prediction, reference[interval + 1], x_grid)
    original_metrics = evaluate(prediction[interval + 1], reference[interval + 1], x_grid)
    full_schedule = adam_epochs == configured_adam_epochs and lbfgs_max_iter == configured_lbfgs_iter
    reproduction_max_abs = float(np.max(np.abs(output_prediction - prediction[interval + 1])))
    elapsed = time.monotonic() - started

    result = {
        "run_dir": str(run_dir),
        "source": source,
        "model_initialization": model_init,
        "interval": interval,
        "input_time": 0.1 + 0.1 * interval,
        "output_time": 0.2 + 0.1 * interval,
        "checkpoint_match_max_abs": checkpoint_match,
        "start_prediction_relative_l2": start_prediction_error,
        "input_relative_l2": input_error,
        "phase_correction_shift": phase_shift if source == "phase_corrected" else None,
        "phase_perturbation": phase_shift if source == "phase_perturbed" else None,
        "parameter_relative_scale": parameter_relative_scale if model_init == "perturbed" else None,
        "parameter_direction_seed": parameter_direction_seed if model_init == "perturbed" else None,
        "parameter_perturbation_norm": parameter_perturbation_norm,
        "adam_epochs": adam_epochs,
        "lbfgs_max_iter": lbfgs_max_iter,
        "full_original_schedule": full_schedule,
        "recorded_rar_triggers": [event["trigger"] for event in recorded_events],
        "metrics": metrics,
        "original_metrics": original_metrics,
        "teacher_reproduction_max_abs": (
            reproduction_max_abs
            if source == "teacher" and model_init == "inherited" and full_schedule
            else None
        ),
        "teacher_reproduction_passed": (
            reproduction_max_abs <= 1.0e-6
            if source == "teacher" and model_init == "inherited" and full_schedule
            else None
        ),
        "lbfgs": None
        if lbfgs_result is None
        else {
            "nit": int(lbfgs_result["nit"]),
            "nfev": int(lbfgs_result.get("nfev", -1)),
            "success": bool(lbfgs_result.get("success")),
            "message": str(lbfgs_result.get("message")),
            "loss": float(lbfgs_result["loss"]),
            "grad_inf_norm": float(lbfgs_result.get("grad_inf_norm", float("nan"))),
        },
        "elapsed_seconds": elapsed,
    }
    np.save(result_path.parent / "prediction.npy", output_prediction)
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"output relative L2             = {metrics['all']:.6e}")
    print(f"shock/mid/far                  = {metrics['shock']:.6e} / {metrics['mid']:.6e} / {metrics['far']:.6e}")
    print(f"shock shift                    = {metrics['shock_shift']:+.6e}")
    if source == "teacher" and model_init == "inherited" and full_schedule:
        print(f"teacher reproduction max_abs   = {reproduction_max_abs:.3e}")
    print(f"result                          = {result_path}")
    if (
        source == "teacher"
        and model_init == "inherited"
        and full_schedule
        and reproduction_max_abs > 1.0e-6
    ):
        raise RuntimeError(
            "Teacher arm did not reproduce the original interval output; "
            "stop before interpreting the exact-reference arm"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--interval", type=int, default=4, help="4 means t=0.5 -> 0.6")
    parser.add_argument(
        "--initial-source",
        choices=("teacher", "phase_corrected", "phase_perturbed", "exact", "both", "all"),
        default="both",
    )
    parser.add_argument(
        "--model-init",
        choices=("inherited", "reinitialized", "perturbed", "both"),
        default="inherited",
        help="Use interval checkpoint weights, fresh configured-seed weights, or both",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Parent directory; run name and interval are appended automatically",
    )
    parser.add_argument("--phase-perturbation", type=float, default=0.0)
    parser.add_argument("--parameter-relative-scale", type=float, default=1.0e-4)
    parser.add_argument("--parameter-direction-seed", type=int, default=0)
    parser.add_argument("--adam-epochs", type=int, help="Override for smoke tests; omit for original schedule")
    parser.add_argument("--lbfgs-max-iter", type=int, help="Override for smoke tests; omit for original schedule")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    config = load_yaml(run_dir / "config.resolved.json")
    output_dir = resolve_output_dir(args.output_dir, run_dir, args.interval)
    if args.initial_source == "both":
        sources = ("teacher", "exact")
    elif args.initial_source == "all":
        sources = ("teacher", "phase_corrected", "exact")
    else:
        sources = (args.initial_source,)
    model_initializations = (
        ("inherited", "reinitialized") if args.model_init == "both" else (args.model_init,)
    )
    results = []
    for source in sources:
        for model_init in model_initializations:
            results.append(
                run_arm(
                    source=source,
                    model_init=model_init,
                    run_dir=run_dir,
                    output_dir=output_dir,
                    config=config,
                    interval=args.interval,
                    adam_epochs_override=args.adam_epochs,
                    lbfgs_max_iter_override=args.lbfgs_max_iter,
                    dry_run=args.dry_run,
                    overwrite=args.overwrite,
                    reuse_existing=args.reuse_existing,
                    phase_perturbation=args.phase_perturbation,
                    parameter_relative_scale=args.parameter_relative_scale,
                    parameter_direction_seed=args.parameter_direction_seed,
                )
            )
            gc.collect()

    if sources == ("teacher", "exact") and model_initializations == ("inherited",) and not args.dry_run:
        teacher, exact = results
        summary = {
            "run_dir": str(run_dir),
            "interval": args.interval,
            "teacher": teacher["metrics"],
            "exact": exact["metrics"],
            "exact_vs_teacher_relative_change": {
                key: float(exact["metrics"][key] / teacher["metrics"][key] - 1.0)
                for key in ("all", "shock", "mid", "far", "max_absolute_error")
            },
        }
        summary_path = output_dir / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n" + "=" * 92)
        print("exact vs teacher")
        for key, value in summary["exact_vs_teacher_relative_change"].items():
            print(f"  {key:<18} {value:+.2%}")
        print(f"summary = {summary_path}")

    if len(sources) == 1 and model_initializations == ("inherited", "reinitialized") and not args.dry_run:
        inherited, reinitialized = results
        summary = {
            "run_dir": str(run_dir),
            "interval": args.interval,
            "initial_source": sources[0],
            "inherited": inherited["metrics"],
            "reinitialized": reinitialized["metrics"],
            "reinitialized_vs_inherited_relative_change": {
                key: float(reinitialized["metrics"][key] / inherited["metrics"][key] - 1.0)
                for key in ("all", "shock", "mid", "far", "max_absolute_error")
            },
        }
        summary_path = output_dir / f"{sources[0]}_model_initialization_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n" + "=" * 92)
        print(f"{sources[0]}: reinitialized vs inherited model weights")
        for key, value in summary["reinitialized_vs_inherited_relative_change"].items():
            print(f"  {key:<18} {value:+.2%}")
        print(f"summary = {summary_path}")


if __name__ == "__main__":
    main()
