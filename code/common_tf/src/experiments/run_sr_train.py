"""Train SR-PINN-RK with TensorFlow."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data.problems import get_problem, interpolate_time, load_reference
from src.models.mlp import build_mlp_from_config
from src.models.rk import RKNetwork
from src.optim.lbfgsb import minimize_lbfgsb
from src.utils.io import ensure_dir, load_yaml, save_array, save_json
from src.utils.metrics import max_absolute_error, relative_l2_error, step_relative_errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def resolve_path(config: dict, path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    config_dir = Path(config["__config_path__"]).parent
    repo_root = Path(__file__).resolve().parents[4]
    for base in (config_dir, repo_root):
        resolved = base / candidate
        if resolved.exists():
            return resolved
    return repo_root / candidate


def build_reference(config: dict):
    train_cfg = config["train"]
    ref_cfg = train_cfg["reference"]
    x, t, u = load_reference(
        resolve_path(config, ref_cfg["path"]),
        x_key=str(ref_cfg["x_key"]),
        t_key=str(ref_cfg["t_key"]),
        u_key=str(ref_cfg["u_key"]),
    )
    target_t = float(train_cfg["start_time"]) + float(train_cfg["delta_t"]) * np.arange(
        int(train_cfg["interval_count"]) + 1,
        dtype=np.float64,
    )
    snapshots = interpolate_time(u, t, target_t)
    return x.reshape(-1, 1), target_t, snapshots


def select_training_indices(config: dict, x: np.ndarray) -> np.ndarray:
    n_points = config["train"].get("n_spatial_points")
    if n_points is None:
        return np.arange(x.shape[0])
    n_points = int(n_points)
    if n_points <= 0 or n_points > x.shape[0]:
        raise ValueError("train.n_spatial_points must be between 1 and the reference grid size.")
    seed = int(config.get("experiment", {}).get("seed", 1234))
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(x.shape[0], n_points, replace=False))


def compute_loss_terms(model: RKNetwork, problem_name: str, batch: dict[str, tf.Tensor]) -> dict[str, tf.Tensor]:
    estimates = model.unified_state_estimates(batch["x"], batch["dt"])
    sse_n = tf.add_n([tf.reduce_sum(tf.square(estimate - batch["u_start"])) for estimate in estimates])
    outputs_left = model.all_outputs(batch["x_left"])
    outputs_right = model.all_outputs(batch["x_right"])
    if problem_name == "allen_cahn_1d":
        sse_b = tf.add_n([tf.reduce_sum(tf.square(l - r)) for l, r in zip(outputs_left, outputs_right)])
        derivatives_left = model.all_output_derivatives(batch["x_left"])
        derivatives_right = model.all_output_derivatives(batch["x_right"])
        sse_b = sse_b + tf.add_n(
            [tf.reduce_sum(tf.square(l - r)) for l, r in zip(derivatives_left, derivatives_right)]
        )
    else:
        sse_b = tf.add_n([tf.reduce_sum(tf.square(l)) + tf.reduce_sum(tf.square(r)) for l, r in zip(outputs_left, outputs_right)])
    total = sse_n + sse_b
    return {
        "loss": total,
        "sse_n": sse_n,
        "sse_b": sse_b,
    }


def compute_loss(model: RKNetwork, problem_name: str, batch: dict[str, tf.Tensor]) -> tf.Tensor:
    return compute_loss_terms(model, problem_name, batch)["loss"]


def get_loss_threshold(phase_cfg: dict) -> float | None:
    threshold = phase_cfg.get("loss_threshold")
    if threshold is None:
        return None
    return float(threshold)


def get_log_every(logging_cfg: dict, key: str, default: int) -> int:
    value = logging_cfg.get(key, default)
    return max(1, int(value))


def format_log_line(
    *,
    timestamp: str,
    phase: str,
    interval: int,
    iteration_label: str,
    iteration_value: int,
    loss: float,
    sse_n: float | None = None,
    sse_b: float | None = None,
    extra_parts: list[str] | None = None,
) -> str:
    parts = [
        timestamp,
        f"phase={phase}",
        f"interval={interval}",
        f"{iteration_label}={iteration_value}",
        f"loss={loss:.12e}",
    ]
    if sse_n is not None:
        parts.append(f"sse_n={sse_n:.12e}")
    if sse_b is not None:
        parts.append(f"sse_b={sse_b:.12e}")
    if extra_parts:
        parts.extend(extra_parts)
    return ", ".join(parts)


def build_progress_metrics(model: RKNetwork, problem_name: str, batch: dict[str, tf.Tensor]) -> dict[str, float]:
    terms = compute_loss_terms(model, problem_name, batch)
    return {
        "loss": float(terms["loss"].numpy()),
        "sse_n": float(terms["sse_n"].numpy()),
        "sse_b": float(terms["sse_b"].numpy()),
    }


def make_batch(
    x: np.ndarray,
    current: np.ndarray,
    dt: float,
    dtype: str,
    x_left_value: float | None = None,
    x_right_value: float | None = None,
) -> dict[str, tf.Tensor]:
    n = x.shape[0]
    x_left_value = float(x.min()) if x_left_value is None else float(x_left_value)
    x_right_value = float(x.max()) if x_right_value is None else float(x_right_value)
    return {
        "x": tf.constant(x, dtype=dtype),
        "u_start": tf.constant(current.reshape(-1, 1), dtype=dtype),
        "dt": tf.constant(np.full((n, 1), dt, dtype=np.float64), dtype=dtype),
        "x_left": tf.constant([[x_left_value]], dtype=dtype),
        "x_right": tf.constant([[x_right_value]], dtype=dtype),
    }


def train(config: dict) -> dict:
    tf.random.set_seed(int(config.get("experiment", {}).get("seed", 1234)))
    np.random.seed(int(config.get("experiment", {}).get("seed", 1234)))
    dtype = str(config.get("model", {}).get("dtype", "float32"))
    problem = get_problem(str(config["equation"]["name"]))
    x, time_grid, reference = build_reference(config)
    training_indices = select_training_indices(config, x)
    x_train = x[training_indices]
    reference_train = reference[:, training_indices]
    network = build_mlp_from_config(config)
    model = RKNetwork(network, problem, stages=int(config["model"]["rk_stages"]), dtype=dtype)
    _ = model(tf.constant(x[:1], dtype=dtype))

    output_dir = ensure_dir(config["experiment"]["output_dir"])
    opt_cfg = config["optimizer"]
    logging_cfg = config.get("logging", {})
    history = []
    predictions = [reference[0].copy()]
    current_train = reference_train[0].copy()
    optimizer_step = 0
    adam_log_every = get_log_every(logging_cfg, "adam_log_every", 100)
    lbfgs_log_every = get_log_every(logging_cfg, "lbfgs_log_every", 50)

    def append_history(record: dict) -> None:
        history.append(record)

    for interval in range(int(config["train"]["interval_count"])):
        phase_cfg = opt_cfg["initial_interval"] if interval == 0 else opt_cfg["later_intervals"]
        print(
            ", ".join(
                [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "phase=interval_start",
                    f"interval={interval}",
                    f"total_intervals={int(config['train']['interval_count'])}",
                    f"adam_epochs={int(phase_cfg.get('adam_epochs', 0))}",
                    f"adam_loss_threshold={get_loss_threshold(phase_cfg.get('adam', {}))}",
                        f"lbfgs_enabled={bool(phase_cfg.get('lbfgs', {}).get('enabled', False))}",
                        f"lbfgs_max_iter={int(phase_cfg.get('lbfgs', {}).get('max_iter', 0))}",
                        f"lbfgs_loss_threshold={get_loss_threshold(phase_cfg.get('lbfgs', {}))}",
                        f"n_spatial_points={int(x_train.shape[0])}",
                ]
            )
        )
        batch = make_batch(
            x_train,
            current_train,
            float(config["train"]["delta_t"]),
            dtype,
            x_left_value=float(x.min()),
            x_right_value=float(x.max()),
        )
        adam = tf.keras.optimizers.Adam(learning_rate=float(opt_cfg.get("lr", 1.0e-3)))
        adam_threshold = get_loss_threshold(phase_cfg.get("adam", {}))
        adam_epochs = int(phase_cfg.get("adam_epochs", 0))
        for step in range(adam_epochs):
            optimizer_step += 1
            with tf.GradientTape() as tape:
                terms = compute_loss_terms(model, problem.name, batch)
                loss = terms["loss"]
            grads = tape.gradient(loss, model.trainable_variables)
            adam.apply_gradients(zip(grads, model.trainable_variables))
            loss_value = float(loss.numpy())
            sse_n_value = float(terms["sse_n"].numpy())
            sse_b_value = float(terms["sse_b"].numpy())
            record = {
                "interval": interval,
                "phase": "adam",
                "step": step + 1,
                "optimizer_step": optimizer_step,
                "loss": loss_value,
                "sse_n": sse_n_value,
                "sse_b": sse_b_value,
            }
            if step == 0 or (step + 1) % adam_log_every == 0 or (step + 1) == adam_epochs:
                print(
                    format_log_line(
                        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        phase="adam",
                        interval=interval,
                        iteration_label="step",
                        iteration_value=step + 1,
                        loss=loss_value,
                        sse_n=sse_n_value,
                        sse_b=sse_b_value,
                        extra_parts=[f"optimizer_step={optimizer_step}"],
                    )
                )
            if adam_threshold is not None and loss_value <= adam_threshold:
                record["stopped_by_loss_threshold"] = True
                append_history(record)
                print(
                    format_log_line(
                        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        phase="adam_early_stop",
                        interval=interval,
                        iteration_label="step",
                        iteration_value=step + 1,
                        loss=loss_value,
                        sse_n=sse_n_value,
                        sse_b=sse_b_value,
                        extra_parts=[
                            f"optimizer_step={optimizer_step}",
                            f"loss_threshold={adam_threshold:.12e}",
                        ],
                    )
                )
                break
            append_history(record)
        lbfgs_cfg = phase_cfg.get("lbfgs", {})
        if bool(lbfgs_cfg.get("enabled", False)):
            lbfgs_iteration_base = optimizer_step
            result = minimize_lbfgsb(
                model.trainable_variables,
                lambda: compute_loss(model, problem.name, batch),
                maxiter=int(lbfgs_cfg.get("max_iter", 0)),
                maxfun=int(lbfgs_cfg.get("max_eval", lbfgs_cfg.get("max_iter", 0))),
                ftol=float(lbfgs_cfg.get("ftol", np.finfo(float).eps)),
                gtol=float(lbfgs_cfg.get("gtol", 1.0e-5)),
                loss_threshold=get_loss_threshold(lbfgs_cfg),
                log_every=lbfgs_log_every,
                progress_metrics_fn=lambda current_model=model, current_problem=problem.name, current_batch=batch: build_progress_metrics(
                    current_model, current_problem, current_batch
                ),
                history_recorder=lambda record, current_interval=interval, base=lbfgs_iteration_base: append_history(
                    {
                        "interval": current_interval,
                        "optimizer_step": base + int(record["iteration"]),
                        "record_type": "trace",
                        **record,
                    }
                ),
            )
            optimizer_step += int(result["nit"])
            append_history(
                {
                    "interval": interval,
                    "phase": "lbfgsb",
                    "record_type": "summary",
                    "optimizer_step": optimizer_step,
                    **result,
                }
            )
            lbfgs_terms = build_progress_metrics(model, problem.name, batch)
            print(
                format_log_line(
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    phase="lbfgsb_end",
                    interval=interval,
                    iteration_label="iteration",
                    iteration_value=int(result["nit"]),
                    loss=float(result["loss"]),
                    sse_n=lbfgs_terms["sse_n"],
                    sse_b=lbfgs_terms["sse_b"],
                    extra_parts=[
                        f"success={result['success']}",
                        f"nfev={int(result['nfev'])}",
                        f"grad_inf_norm={float(result['grad_inf_norm']):.12e}",
                        f"stopped_by_loss_threshold={result['stopped_by_loss_threshold']}",
                    ],
                )
            )
        current_train = model.next_solution(tf.constant(x_train, dtype=dtype)).numpy().reshape(-1)
        current_full = model.next_solution(tf.constant(x, dtype=dtype)).numpy().reshape(-1)
        predictions.append(current_full.copy())
        interval_prediction = np.stack(predictions, axis=0)
        interval_errors = step_relative_errors(interval_prediction, reference[: interval_prediction.shape[0]])
        print(
            ", ".join(
                [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "phase=interval_end",
                    f"interval={interval}",
                    f"current_time={float(time_grid[interval + 1]):.2f}",
                    f"last_step_relative_l2_error={float(interval_errors[-1]):.12e}",
                    f"max_step_relative_l2_error_so_far={float(max(interval_errors)):.12e}",
                ]
            )
        )

    prediction = np.stack(predictions, axis=0)
    errors = step_relative_errors(prediction, reference)
    metrics = {
        "relative_l2_error": relative_l2_error(prediction, reference),
        "max_step_relative_l2_error": float(max(errors)),
        "max_absolute_error": max_absolute_error(prediction, reference),
        "step_relative_errors": errors,
        "time_grid": time_grid.tolist(),
    }
    save_array(prediction, output_dir / "prediction.npy")
    save_array(reference, output_dir / "reference.npy")
    save_array(x.reshape(-1), output_dir / "x_grid.npy")
    save_json(history, output_dir / "train_history.json")
    save_json(metrics, output_dir / "eval_metrics.json")
    save_json({"training_indices": training_indices.tolist()}, output_dir / "train_metadata.json")
    model.save_weights(str(output_dir / "model.weights.h5"))
    return metrics


def evaluate(config: dict) -> dict:
    output_dir = ensure_dir(config["experiment"]["output_dir"])
    prediction_path = output_dir / "prediction.npy"
    reference_path = output_dir / "reference.npy"
    if not prediction_path.exists() or not reference_path.exists():
        raise FileNotFoundError(f"Missing saved SR-PINN-RK outputs under {output_dir}; run training first.")
    prediction = np.load(prediction_path)
    reference = np.load(reference_path)
    _, time_grid, _ = build_reference(config)
    errors = step_relative_errors(prediction, reference)
    metrics = {
        "relative_l2_error": relative_l2_error(prediction, reference),
        "max_step_relative_l2_error": float(max(errors)),
        "max_absolute_error": max_absolute_error(prediction, reference),
        "step_relative_errors": errors,
        "time_grid": time_grid.tolist(),
    }
    save_json(metrics, output_dir / "eval_metrics.json")
    print(metrics)
    return metrics


def main() -> None:
    train(load_yaml(parse_args().config))


if __name__ == "__main__":
    main()
