"""Train discrete-time PINN-RK for Allen-Cahn with source-aligned settings."""

from __future__ import annotations

import argparse
from datetime import datetime
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from absl import logging as absl_logging

from src.data.problems import load_reference
from src.models.mlp import build_manual_mlp_from_config, load_manual_mlp_weights
from src.optim.lbfgsb import minimize_lbfgsb
from src.utils.io import ensure_dir, load_yaml, save_array, save_json
from src.utils.metrics import max_absolute_error, relative_l2_error

tf.get_logger().setLevel(logging.ERROR)
absl_logging.set_verbosity(absl_logging.ERROR)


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


def load_reference_bundle(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref_cfg = config["train"]["reference"]
    return load_reference(
        resolve_path(config, ref_cfg["path"]),
        x_key=str(ref_cfg["x_key"]),
        t_key=str(ref_cfg["t_key"]),
        u_key=str(ref_cfg["u_key"]),
    )


def load_irk_weights(config: dict, dtype: str) -> tuple[tf.Tensor, np.ndarray]:
    q = int(config["model"]["rk_stages"])
    path = resolve_path(config, str(config["model"]["irk_weights_path"]))
    raw = np.loadtxt(path, ndmin=2).astype(np.float32).reshape(-1)
    weights = raw[: q * q + q].reshape(q + 1, q)
    times = raw[q * q + q :]
    return tf.constant(weights, dtype=dtype), times


class AllenCahnPINNRK:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.dtype = str(config["model"].get("dtype", "float32"))
        self.dtype_tf = tf.dtypes.as_dtype(self.dtype)
        self.q = max(int(config["model"]["rk_stages"]), 1)
        self.irk_weights, self.irk_times = load_irk_weights(config, self.dtype)
        self.irk_weights_t = tf.transpose(self.irk_weights)
        x, t, exact = load_reference_bundle(config)
        self.x_ref = x.reshape(-1, 1)
        self.t_ref = t.reshape(-1, 1)
        self.exact = exact
        self.idx_t0 = int(np.argmin(np.abs(t - float(config["train"]["start_time"]))))
        self.idx_t1 = int(np.argmin(np.abs(t - float(config["train"]["start_time"]) - float(config["train"]["delta_t"]))))
        self.dt = float(t[self.idx_t1] - t[self.idx_t0])
        self.lb = np.array([float(config["train"].get("lb", -1.0))], dtype=np.float32)
        self.ub = np.array([float(config["train"].get("ub", 1.0))], dtype=np.float32)
        self.n_initial = int(config["train"]["n_initial"])

        config = dict(config)
        config["model"] = dict(config["model"])
        config["model"]["input_lower_bound"] = self.lb.tolist()
        config["model"]["input_upper_bound"] = self.ub.tolist()
        self.network = build_manual_mlp_from_config(config)
        self._compiled_net_u0 = tf.function(
            self._net_u0_impl,
            input_signature=[tf.TensorSpec(shape=[self.n_initial, 1], dtype=self.dtype_tf)],
        )
        self._compiled_net_u1 = tf.function(
            self._net_u1_impl,
            input_signature=[tf.TensorSpec(shape=[2, 1], dtype=self.dtype_tf)],
        )

    @property
    def trainable_variables(self) -> list[tf.Variable]:
        return self.network.trainable_variables

    def sample_training_data(self) -> dict[str, tf.Tensor]:
        train_cfg = self.config["train"]
        n_initial = int(train_cfg["n_initial"])
        seed = int(self.config.get("experiment", {}).get("seed", 1234))
        rng = np.random.RandomState(seed)
        exact = self.exact

        idx_x = rng.choice(exact.shape[1], n_initial, replace=False)
        x0 = self.x_ref[idx_x, :]
        u0 = exact[self.idx_t0 : self.idx_t0 + 1, idx_x].T
        noise = float(train_cfg.get("noise_u0", 0.0))
        if noise != 0.0:
            u0 = u0 + noise * np.std(u0) * rng.randn(*u0.shape)
        x1 = np.vstack((self.lb.reshape(1, 1), self.ub.reshape(1, 1))).astype(np.float32)

        return {
            "x0": tf.constant(x0, dtype=self.dtype),
            "u0": tf.constant(u0, dtype=self.dtype),
            "x1": tf.constant(x1, dtype=self.dtype),
        }

    def _net_u0_impl(self, x0: tf.Tensor) -> tf.Tensor:
        x0 = tf.convert_to_tensor(x0, dtype=self.dtype)
        with tf.GradientTape(persistent=True) as tape_xx:
            tape_xx.watch(x0)
            with tf.GradientTape() as tape_x:
                tape_x.watch(x0)
                u1 = self.network(x0, training=False)
            u1_x = tf.squeeze(tape_x.batch_jacobian(u1, x0), axis=-1)
        u1_xx = tf.squeeze(tape_xx.batch_jacobian(u1_x, x0), axis=-1)
        del tape_xx
        u_x = u1_x[:, :-1]
        u_xx = u1_xx[:, :-1]
        u = u1[:, :-1]
        f = 5.0 * u - 5.0 * tf.pow(u, 3) + 1.0e-4 * u_xx
        return u1 - self.dt * tf.matmul(f, self.irk_weights_t)

    def _net_u1_impl(self, x1: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        x1 = tf.convert_to_tensor(x1, dtype=self.dtype)
        with tf.GradientTape() as tape_x:
            tape_x.watch(x1)
            u1 = self.network(x1, training=False)
        u1_x = tf.squeeze(tape_x.batch_jacobian(u1, x1), axis=-1)
        return u1, u1_x

    def net_u0(self, x0: tf.Tensor) -> tf.Tensor:
        return self._compiled_net_u0(x0)

    def net_u1(self, x1: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return self._compiled_net_u1(x1)

    @tf.function(reduce_retracing=True)
    def compute_loss_tensors(self, x0: tf.Tensor, u0: tf.Tensor, x1: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        u0_pred = self.net_u0(x0)
        u1_pred, u1_x_pred = self.net_u1(x1)
        loss_u0 = tf.reduce_sum(tf.square(u0 - u0_pred))
        loss_boundary_value = tf.reduce_sum(tf.square(u1_pred[0, :] - u1_pred[1, :]))
        loss_boundary_derivative = tf.reduce_sum(tf.square(u1_x_pred[0, :] - u1_x_pred[1, :]))
        total = loss_u0 + loss_boundary_value + loss_boundary_derivative
        return total, loss_u0, loss_boundary_value, loss_boundary_derivative

    def compute_loss(self, batch: dict[str, tf.Tensor]) -> tuple[tf.Tensor, dict[str, float]]:
        total, loss_u0, loss_boundary_value, loss_boundary_derivative = self.compute_loss_tensors(
            batch["x0"],
            batch["u0"],
            batch["x1"],
        )
        metrics = {
            "loss_total": float(total.numpy()),
            "loss_u0": float(loss_u0.numpy()),
            "loss_boundary_value": float(loss_boundary_value.numpy()),
            "loss_boundary_derivative": float(loss_boundary_derivative.numpy()),
        }
        return total, metrics

    def predict(self, x_star: np.ndarray) -> np.ndarray:
        return self.network(tf.constant(x_star, dtype=self.dtype), training=False).numpy()


def save_manual_weights(model: AllenCahnPINNRK, output_dir: Path) -> None:
    weights = {f"arr_{index}": variable.numpy() for index, variable in enumerate(model.trainable_variables)}
    np.savez(output_dir / "model_weights.npz", **weights)


def collect_metrics(model: AllenCahnPINNRK, config: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    u1_pred = model.predict(model.x_ref)
    final_prediction = u1_pred[:, -1]
    final_reference = model.exact[model.idx_t1, :]
    metrics = {
        "relative_l2_error": relative_l2_error(final_prediction, final_reference),
        "max_absolute_error": max_absolute_error(final_prediction, final_reference),
        "start_time": float(model.t_ref[model.idx_t0, 0]),
        "end_time": float(model.t_ref[model.idx_t1, 0]),
        "dt": float(model.dt),
        "n_initial": int(config["train"]["n_initial"]),
        "q": int(config["model"]["rk_stages"]),
    }
    return u1_pred, final_reference, metrics


def train(config: dict) -> dict:
    seed = int(config.get("experiment", {}).get("seed", 1234))
    tf.random.set_seed(seed)
    np.random.seed(seed)
    model = AllenCahnPINNRK(config)
    batch = model.sample_training_data()
    output_dir = ensure_dir(config["experiment"]["output_dir"])

    history = []
    opt_cfg = config["optimizer"]
    adam = tf.keras.optimizers.Adam(learning_rate=float(opt_cfg.get("lr", 1.0e-3)))
    adam_epochs = int(opt_cfg["initial_interval"].get("adam_epochs", 0))
    adam_log_every = int(opt_cfg["initial_interval"].get("log_every", 10))

    @tf.function(reduce_retracing=True)
    def adam_step() -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            total, loss_u0, loss_boundary_value, loss_boundary_derivative = model.compute_loss_tensors(
                batch["x0"],
                batch["u0"],
                batch["x1"],
            )
        grads = tape.gradient(total, model.trainable_variables)
        adam.apply_gradients(zip(grads, model.trainable_variables))
        return total, loss_u0, loss_boundary_value, loss_boundary_derivative

    for step in range(adam_epochs):
        total, loss_u0, loss_boundary_value, loss_boundary_derivative = adam_step()
        if step == 0 or (step + 1) % adam_log_every == 0 or (step + 1) == adam_epochs:
            record = {
                "phase": "adam",
                "step": step + 1,
                "log_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "loss_total": float(total.numpy()),
                "loss_u0": float(loss_u0.numpy()),
                "loss_boundary_value": float(loss_boundary_value.numpy()),
                "loss_boundary_derivative": float(loss_boundary_derivative.numpy()),
            }
            history.append(record)
            print(record)

    lbfgs_cfg = opt_cfg["initial_interval"]["lbfgs"]
    if bool(lbfgs_cfg.get("enabled", False)):
        result = minimize_lbfgsb(
            model.trainable_variables,
            lambda: model.compute_loss_tensors(batch["x0"], batch["u0"], batch["x1"])[0],
            maxiter=int(lbfgs_cfg.get("max_iter", 50000)),
            maxfun=int(lbfgs_cfg.get("max_eval", lbfgs_cfg.get("max_iter", 50000))),
            ftol=float(lbfgs_cfg.get("ftol", np.finfo(float).eps)),
            log_every=int(lbfgs_cfg.get("log_every", 500)),
            progress_metrics_fn=lambda: model.compute_loss(batch)[1],
        )
        history.append({"phase": "lbfgsb", **result})
        print(history[-1])

    u1_pred, final_reference, metrics = collect_metrics(model, config)
    save_array(u1_pred, output_dir / "stage_outputs.npy")
    save_array(u1_pred[:, -1], output_dir / "prediction.npy")
    save_array(final_reference, output_dir / "reference.npy")
    save_json(history, output_dir / "train_history.json")
    save_json(metrics, output_dir / "eval_metrics.json")
    save_manual_weights(model, output_dir)
    print(metrics)
    return metrics


def evaluate(config: dict) -> dict:
    model = AllenCahnPINNRK(config)
    output_dir = ensure_dir(config["experiment"]["output_dir"])
    weights_path = output_dir / "model_weights.npz"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing trained weights: {weights_path}")
    _ = model.network(tf.zeros((1, 1), dtype=model.dtype))
    load_manual_mlp_weights(model.network, str(weights_path))
    u1_pred, final_reference, metrics = collect_metrics(model, config)
    save_array(u1_pred, output_dir / "stage_outputs.npy")
    save_array(u1_pred[:, -1], output_dir / "prediction.npy")
    save_array(final_reference, output_dir / "reference.npy")
    save_json(metrics, output_dir / "eval_metrics.json")
    print(metrics)
    return metrics


def main() -> None:
    train(load_yaml(parse_args().config))


if __name__ == "__main__":
    main()
