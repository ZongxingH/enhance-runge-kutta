"""Train continuous-time PINN with TensorFlow."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data.problems import get_problem, load_reference
from src.models.mlp import build_manual_mlp_from_config
from src.optim.lbfgsb import minimize_lbfgsb
from src.utils.io import ensure_dir, load_yaml, save_array, save_json
from src.utils.metrics import max_absolute_error, relative_l2_error


def lhs(dimensions: int, samples: int, rng: np.random.RandomState) -> np.ndarray:
    cut = np.linspace(0.0, 1.0, samples + 1)
    u = rng.rand(samples, dimensions)
    a = cut[:samples]
    b = cut[1 : samples + 1]
    points = u * (b - a)[:, None] + a[:, None]
    result = np.zeros_like(points)
    for dimension in range(dimensions):
        result[:, dimension] = points[rng.permutation(samples), dimension]
    return result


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


def sample_training_data(config: dict, dtype: str) -> dict[str, tf.Tensor]:
    train_cfg = config["train"]
    seed = int(config.get("experiment", {}).get("seed", 1234))
    rng = np.random.RandomState(seed)
    n_observed = int(train_cfg["n_observed"])
    n_collocation = int(train_cfg["n_collocation"])
    x_ref, t_ref, reference = load_test_reference(config)

    x_initial_pool = x_ref[:, None]
    t_initial_pool = np.full_like(x_initial_pool, t_ref.min())
    u_initial_pool = reference[0:1, :].T

    t_boundary_pool = t_ref[:, None]
    x_left_pool = np.full_like(t_boundary_pool, x_ref.min())
    x_right_pool = np.full_like(t_boundary_pool, x_ref.max())
    u_left_pool = reference[:, 0:1]
    u_right_pool = reference[:, -1:]

    x_observed_pool = np.vstack([x_initial_pool, x_left_pool, x_right_pool])
    t_observed_pool = np.vstack([t_initial_pool, t_boundary_pool, t_boundary_pool])
    u_observed_pool = np.vstack([u_initial_pool, u_left_pool, u_right_pool])
    indices = rng.choice(x_observed_pool.shape[0], n_observed, replace=False)
    x_observed = x_observed_pool[indices]
    t_observed = t_observed_pool[indices]
    u_observed = u_observed_pool[indices]

    lb = np.array([x_ref.min(), t_ref.min()], dtype=np.float64)
    ub = np.array([x_ref.max(), t_ref.max()], dtype=np.float64)
    collocation = lb + (ub - lb) * lhs(2, n_collocation, rng)
    x_collocation = np.vstack([collocation[:, 0:1], x_observed_pool])
    t_collocation = np.vstack([collocation[:, 1:2], t_observed_pool])

    return {
        "x_observed": tf.constant(x_observed, dtype=dtype),
        "t_observed": tf.constant(t_observed, dtype=dtype),
        "u_observed": tf.constant(u_observed, dtype=dtype),
        "x_collocation": tf.constant(x_collocation, dtype=dtype),
        "t_collocation": tf.constant(t_collocation, dtype=dtype),
    }


def predict(model: tf.keras.Model, x: tf.Tensor, t: tf.Tensor) -> tf.Tensor:
    return model(tf.concat([x, t], axis=1), training=True)


def burgers_residual(model: tf.keras.Model, x: tf.Tensor, t: tf.Tensor, viscosity: float) -> tf.Tensor:
    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch([x, t])
        with tf.GradientTape(persistent=True) as tape1:
            tape1.watch([x, t])
            u = predict(model, x, t)
        u_x = tape1.gradient(u, x)
        u_t = tape1.gradient(u, t)
    u_xx = tape2.gradient(u_x, x)
    del tape1, tape2
    return u_t + u * u_x - float(viscosity) * u_xx


def compute_loss(model: tf.keras.Model, batch: dict[str, tf.Tensor], viscosity: float) -> tuple[tf.Tensor, dict[str, float]]:
    u_observed_pred = predict(model, batch["x_observed"], batch["t_observed"])
    residual = burgers_residual(model, batch["x_collocation"], batch["t_collocation"], viscosity)

    loss_observed = tf.reduce_mean(tf.square(u_observed_pred - batch["u_observed"]))
    loss_pde = tf.reduce_mean(tf.square(residual))
    total = loss_observed + loss_pde
    metrics = {
        "loss_total": float(total.numpy()),
        "loss_observed": float(loss_observed.numpy()),
        "loss_pde": float(loss_pde.numpy()),
    }
    return total, metrics


def load_test_reference(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref_cfg = config["train"]["reference"]
    return load_reference(
        resolve_path(config, ref_cfg["path"]),
        x_key=str(ref_cfg["x_key"]),
        t_key=str(ref_cfg["t_key"]),
        u_key=str(ref_cfg["u_key"]),
    )


def evaluate(model: tf.keras.Model, config: dict, dtype: str) -> dict:
    x, t, reference = load_test_reference(config)
    test_cfg = config.get("test", {})
    nx = int(test_cfg.get("nx", x.shape[0]))
    nt = int(test_cfg.get("nt", t.shape[0]))
    x_eval = np.linspace(float(x.min()), float(x.max()), nx)
    t_eval = np.linspace(float(t.min()), float(t.max()), nt)

    reference_interp_t = np.stack([np.interp(t_eval, t, trace) for trace in reference.T], axis=1)
    reference_eval = np.stack([np.interp(x_eval, x, row) for row in reference_interp_t], axis=0)

    xx, tt = np.meshgrid(x_eval, t_eval, indexing="xy")
    pred = model(
        tf.constant(np.column_stack([xx.reshape(-1), tt.reshape(-1)]), dtype=dtype),
        training=False,
    ).numpy().reshape(nt, nx)
    return {
        "prediction": pred,
        "reference": reference_eval,
        "x": x_eval,
        "t": t_eval,
        "metrics": {
            "relative_l2_error": relative_l2_error(pred, reference_eval),
            "endpoint_relative_l2_error": relative_l2_error(pred[-1], reference_eval[-1]),
            "max_absolute_error": max_absolute_error(pred, reference_eval),
        },
    }


def train(config: dict) -> dict:
    seed = int(config.get("experiment", {}).get("seed", 1234))
    tf.random.set_seed(seed)
    np.random.seed(seed)
    dtype = str(config.get("model", {}).get("dtype", "float32"))
    problem = get_problem(str(config["equation"]["name"]))
    if problem.name != "viscous_burgers_1d":
        raise ValueError("Continuous PINN stage currently supports viscous_burgers_1d.")

    output_dir = ensure_dir(config["experiment"]["output_dir"])
    x_ref, t_ref, _ = load_test_reference(config)
    config.setdefault("model", {})["input_lower_bound"] = [float(x_ref.min()), float(t_ref.min())]
    config.setdefault("model", {})["input_upper_bound"] = [float(x_ref.max()), float(t_ref.max())]
    model = build_manual_mlp_from_config(config)
    _ = model(tf.zeros((1, 2), dtype=dtype))
    batch = sample_training_data(config, dtype)
    opt_cfg = config["optimizer"]
    adam = tf.keras.optimizers.Adam(learning_rate=float(opt_cfg.get("lr", 1.0e-3)))
    history = []

    for epoch in range(1, int(opt_cfg.get("adam_epochs", 0)) + 1):
        with tf.GradientTape() as tape:
            loss, _ = compute_loss(model, batch, float(problem.viscosity))
        grads = tape.gradient(loss, model.trainable_variables)
        adam.apply_gradients(zip(grads, model.trainable_variables))
        if epoch == 1 or epoch % int(opt_cfg.get("log_every", 1000)) == 0 or epoch == int(opt_cfg.get("adam_epochs", 0)):
            _, metrics = compute_loss(model, batch, float(problem.viscosity))
            metrics["epoch"] = epoch
            metrics["phase"] = "adam"
            history.append(metrics)
            print(metrics)

    lbfgs_cfg = opt_cfg.get("lbfgs", {})
    if bool(lbfgs_cfg.get("enabled", False)):
        result = minimize_lbfgsb(
            model.trainable_variables,
            lambda: compute_loss(model, batch, float(problem.viscosity))[0],
            maxiter=int(lbfgs_cfg.get("max_iter", 0)),
            maxfun=int(lbfgs_cfg.get("max_eval", lbfgs_cfg.get("max_iter", 0))),
            ftol=float(lbfgs_cfg.get("ftol", np.finfo(float).eps)),
            gtol=float(lbfgs_cfg.get("gtol", 1.0e-5)),
            log_every=int(lbfgs_cfg.get("log_every", opt_cfg.get("log_every", 100))),
        )
        history.append({"phase": "lbfgsb", **result})
        print(history[-1])

    evaluation = evaluate(model, config, dtype)
    save_json(history, output_dir / "train_history.json")
    save_json(evaluation["metrics"], output_dir / "eval_metrics.json")
    save_array(evaluation["prediction"], output_dir / "prediction.npy")
    save_array(evaluation["reference"], output_dir / "reference.npy")
    weights = {f"arr_{index}": variable.numpy() for index, variable in enumerate(model.trainable_variables)}
    np.savez(output_dir / "model_weights.npz", **weights)
    print(evaluation["metrics"])
    return evaluation["metrics"]


def main() -> None:
    train(load_yaml(parse_args().config))


if __name__ == "__main__":
    main()
