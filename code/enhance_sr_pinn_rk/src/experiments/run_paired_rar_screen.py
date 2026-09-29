"""Low-cost single-interval screen for unpaired versus paired RAR."""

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
    compute_loss_terms,
    make_batch,
    mirror_pair_indices,
    refine_training_points,
)
from src.models.mlp import build_mlp_from_config  # noqa: E402
from src.models.rk import RKNetwork  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402


def resolve(path: str, config_path: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def build_model(config: dict, problem, checkpoint: Path | None):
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


def teacher_values(teacher, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import tensorflow as tf

    tensor = tf.constant(points.reshape(-1, 1), dtype=teacher.dtype)
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        values = teacher.next_solution(tensor)
    derivatives = tape.batch_jacobian(values, tensor)
    return values.numpy().reshape(-1), derivatives.numpy().reshape(-1)


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def parity_defect(model, x_grid: np.ndarray, parity: str) -> float:
    import tensorflow as tf

    x = tf.constant(x_grid.reshape(-1, 1), dtype=model.dtype)
    reflected = tf.constant((-x_grid).reshape(-1, 1), dtype=model.dtype)
    values = model.next_solution(x).numpy().reshape(-1)
    mirror_values = model.next_solution(reflected).numpy().reshape(-1)
    defect = values + mirror_values if parity == "odd" else values - mirror_values
    return float(np.linalg.norm(defect) / np.linalg.norm(values))


def run_arm(
    *,
    arm: str,
    validation_config: dict,
    base_config: dict,
    source_dir: Path,
    output_dir: Path,
    adam_epochs: int,
    rar_steps: list[int],
    candidate_points: int,
    overwrite: bool,
) -> dict:
    import tensorflow as tf

    replacement_points = validation_config["screen"]["replacement_points"]

    result_path = output_dir / arm / "result.json"
    if result_path.exists() and not overwrite:
        raise FileExistsError(f"Result exists: {result_path}; pass --overwrite to replace it")

    seed = int(base_config["experiment"]["seed"])
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)

    problem = get_problem(str(base_config["equation"]["name"]))
    dtype = str(base_config["model"]["dtype"])
    interval = int(validation_config["source"]["interval"])
    checkpoint = None
    if interval > 0:
        checkpoint = source_dir / "checkpoints" / f"interval_{interval - 1:02d}_end.weights.h5"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing interval-start checkpoint: {checkpoint}")

    model = build_model(base_config, problem, checkpoint)
    teacher = build_model(base_config, problem, checkpoint) if checkpoint is not None else None
    if teacher is not None:
        teacher.trainable = False

    x_grid = np.load(source_dir / "x_grid.npy").reshape(-1)
    reference = np.load(source_dir / "reference.npy")
    prediction = np.load(source_dir / "prediction.npy")
    metadata = json.loads((source_dir / "train_metadata.json").read_text(encoding="utf-8"))
    index_key = str(validation_config["source"]["training_indices_key"])
    initial_indices = np.asarray(metadata[index_key], dtype=np.int64)
    x_train = x_grid[initial_indices].reshape(-1, 1)

    if interval > 0:
        current_labels_full, _ = teacher_values(teacher, x_grid)
        current_train, current_train_x = teacher_values(teacher, x_train)
        start_prediction = model.next_solution(tf.constant(x_grid.reshape(-1, 1), dtype=dtype)).numpy().reshape(-1)
        checkpoint_match = float(np.max(np.abs(start_prediction - prediction[interval])))
        if checkpoint_match > 1.0e-6:
            raise ValueError("Interval checkpoint does not reproduce the saved source prediction")
        initial_spline = None
    else:
        current_labels_full = reference[0].copy()
        initial_spline = CubicSpline(x_grid, reference[0], bc_type="natural")
        current_train = initial_spline(x_train.reshape(-1)).reshape(-1)
        current_train_x = initial_spline(x_train.reshape(-1), 1).reshape(-1)
        checkpoint_match = None

    rar_cfg = dict(validation_config["enhancement"]["rar"])
    rar_cfg["mirror_pairs"] = arm == "paired"
    rar_cfg["candidate_points"] = candidate_points
    rar_cfg["update_adam_steps"] = rar_steps
    rar_cfg["add_points_by_trigger"] = {
        f"adam_step_{step}": int(replacement_points[index])
        for index, step in enumerate(rar_steps)
    }
    rar_cfg["add_points"] = int(replacement_points[-1])
    rar_rng = np.random.RandomState(seed + 7919)
    rar_state = {"mean_residual_score_threshold": None}
    events: list[dict] = []

    def rebuild_batch():
        return make_batch(
            x_train,
            current_train,
            float(base_config["train"]["delta_t"]),
            dtype,
            x_left_value=float(x_grid.min()),
            x_right_value=float(x_grid.max()),
            x_label=x_grid,
            current_label=current_labels_full,
            current_x_derivative=current_train_x,
        )

    batch = rebuild_batch()
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(base_config["optimizer"].get("lr", 1.0e-3)))
    if hasattr(optimizer, "build"):
        optimizer.build(model.trainable_variables)
    started = time.monotonic()

    for step in range(adam_epochs):
        with tf.GradientTape() as tape:
            terms = compute_loss_terms(model, problem.name, batch, {"gradient": {"enabled": False}})
            loss = terms["loss"]
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        completed_step = step + 1
        if completed_step == 1 or completed_step % 100 == 0 or completed_step == adam_epochs:
            print(f"  {arm} Adam {completed_step:4d}/{adam_epochs}: loss={float(loss.numpy()):.6e}")

        if completed_step in rar_steps:
            trigger = f"adam_step_{completed_step}"
            trigger_code = sum((index + 1) * ord(character) for index, character in enumerate(trigger))
            candidate_seed = (seed + 16127 + interval * 1000003 + trigger_code) % (2**32)
            x_train, current_train, event = refine_training_points(
                model=model,
                x_full=x_grid.reshape(-1, 1),
                current_labels_full=current_labels_full,
                active_x=x_train,
                active_labels=current_train,
                dt=float(base_config["train"]["delta_t"]),
                dtype=dtype,
                rar_cfg=rar_cfg,
                rar_state=rar_state,
                rng=rar_rng,
                interval=interval,
                trigger=trigger,
                teacher=teacher,
                candidate_rng=np.random.RandomState(candidate_seed),
            )
            if event is None:
                raise RuntimeError(f"RAR produced no event for {arm} at {trigger}")
            events.append(event)
            if interval > 0:
                current_train, current_train_x = teacher_values(teacher, x_train)
            else:
                current_train = initial_spline(x_train.reshape(-1)).reshape(-1)
                current_train_x = initial_spline(x_train.reshape(-1), 1).reshape(-1)
            batch = rebuild_batch()
            print(
                f"  {arm} {trigger}: points={x_train.shape[0]} "
                f"unmatched={event['unmatched_points_before']}->{event['unmatched_points_after']}"
            )

    final_terms = compute_loss_terms(model, problem.name, batch, {"gradient": {"enabled": False}})
    output_prediction = model.next_solution(
        tf.constant(x_grid.reshape(-1, 1), dtype=dtype)
    ).numpy().reshape(-1)
    target = reference[interval + 1]
    _, final_unmatched = mirror_pair_indices(x_train, center=float(rar_cfg.get("mirror_center", 0.0)))
    result = {
        "arm": arm,
        "problem": problem.name,
        "interval": interval,
        "input_time": float(base_config["train"]["start_time"]) + interval * float(base_config["train"]["delta_t"]),
        "output_time": float(base_config["train"]["start_time"]) + (interval + 1) * float(base_config["train"]["delta_t"]),
        "adam_epochs": adam_epochs,
        "rar_steps": rar_steps,
        "replacement_points": list(map(int, replacement_points)),
        "checkpoint_match_max_abs": checkpoint_match,
        "relative_l2_error": relative_l2(output_prediction, target),
        "max_absolute_error": float(np.max(np.abs(output_prediction - target))),
        "symmetry_parity": str(validation_config["symmetry"]["parity"]),
        "symmetry_defect": parity_defect(model, x_grid, str(validation_config["symmetry"]["parity"])),
        "final_loss": float(final_terms["loss"].numpy()),
        "final_points": int(x_train.shape[0]),
        "final_unmatched_points": len(final_unmatched),
        "rar_events": events,
        "elapsed_seconds": time.monotonic() - started,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(result_path.parent / "prediction.npy", output_prediction)
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{arm}: relL2={result['relative_l2_error']:.6e} "
        f"symmetry={result['symmetry_defect']:.6e} loss={result['final_loss']:.6e}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--adam-epochs", type=int)
    parser.add_argument("--rar-steps", help="Comma-separated override, e.g. 1,2 for smoke tests")
    parser.add_argument("--candidate-points", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    validation_config = load_yaml(args.config)
    if str(validation_config["enhancement"]["rar"].get("strategy")) != "replace":
        raise ValueError("paired RAR screen only supports the fixed-point replace strategy")
    source_config_path = resolve(str(validation_config["source"]["config"]), args.config)
    source_dir = resolve(str(validation_config["source"]["run_dir"]), args.config)
    base_config = load_yaml(source_config_path)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else resolve(str(validation_config["experiment"]["output_dir"]), args.config)
    )
    adam_epochs = int(args.adam_epochs or validation_config["screen"]["adam_epochs"])
    rar_steps = (
        [int(value) for value in args.rar_steps.split(",")]
        if args.rar_steps
        else [int(value) for value in validation_config["screen"]["rar_steps"]]
    )
    if len(rar_steps) != len(validation_config["screen"]["replacement_points"]):
        raise ValueError("rar_steps and replacement_points must have the same length")
    if max(rar_steps) > adam_epochs:
        raise ValueError("RAR steps must not exceed Adam epochs")
    candidate_points = int(args.candidate_points or validation_config["enhancement"]["rar"]["candidate_points"])

    results = []
    for arm in ("unpaired", "paired"):
        results.append(
            run_arm(
                arm=arm,
                validation_config=validation_config,
                base_config=base_config,
                source_dir=source_dir,
                output_dir=output_dir,
                adam_epochs=adam_epochs,
                rar_steps=rar_steps,
                candidate_points=candidate_points,
                overwrite=args.overwrite,
            )
        )
        gc.collect()

    unpaired, paired = results
    summary = {
        "config": str(args.config.resolve()),
        "unpaired": unpaired,
        "paired": paired,
        "paired_vs_unpaired": {
            key: float(paired[key] / unpaired[key] - 1.0)
            for key in ("relative_l2_error", "max_absolute_error", "symmetry_defect", "final_loss")
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\npaired vs unpaired")
    for key, value in summary["paired_vs_unpaired"].items():
        print(f"  {key:<24} {value:+.2%}")
    print(f"summary = {summary_path}")


if __name__ == "__main__":
    main()
