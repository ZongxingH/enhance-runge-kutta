"""Train enhanced SR-PINN-RK with gradient loss and residual adaptive refinement."""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.interpolate import CubicSpline

from src.data.problems import interpolate_time, load_reference, problem_from_config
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


def problem_boundary_values(problem) -> tuple[float, float]:
    return float(problem.domain.x_min), float(problem.domain.x_max)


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


def compute_residual_stack(model: RKNetwork, batch: dict[str, tf.Tensor]) -> tf.Tensor:
    x = tf.convert_to_tensor(batch["x"], dtype=model.dtype)
    dt = tf.convert_to_tensor(batch["dt"], dtype=model.dtype)
    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch(x)
        with tf.GradientTape() as tape1:
            tape1.watch(x)
            raw = model(x, training=True)
        u_x = tf.squeeze(tape1.batch_jacobian(raw, x), axis=-1)
    u_xx = tf.squeeze(tape2.batch_jacobian(u_x, x), axis=-1)
    del tape2

    if model.problem.name == "viscous_burgers_1d":
        operators = raw * u_x - float(model.problem.viscosity) * u_xx
    elif model.problem.name == "allen_cahn_1d":
        operators = (
            -float(model.problem.diffusion) * u_xx
            + float(model.problem.reaction_coefficient) * (raw**3)
            - float(model.problem.reaction_coefficient) * raw
        )
    elif model.problem.name == "heat_1d":
        operators = -float(model.problem.diffusion) * u_xx
    else:
        raise ValueError(f"Unsupported problem: {model.problem.name}")

    coupled = tf.linalg.matmul(operators, model.tableau.a_unified, transpose_b=True)
    estimates = raw + dt * coupled
    return estimates - batch["u_start"]


def componentwise_x_derivative(values: tf.Tensor, x: tf.Tensor, tape: tf.GradientTape) -> tf.Tensor:
    derivatives = []
    width = int(values.shape[1])
    for index in range(width):
        mask = tf.one_hot(index, width, dtype=values.dtype)
        mask = tf.broadcast_to(mask[tf.newaxis, :], tf.shape(values))
        derivative = tape.gradient(values, x, output_gradients=mask)
        if derivative is None:
            derivative = tf.zeros_like(x)
        derivatives.append(derivative)
    return tf.concat(derivatives, axis=1)


def compute_residual_and_gradient_stacks(
    model: RKNetwork,
    batch: dict[str, tf.Tensor],
) -> tuple[tf.Tensor, tf.Tensor]:
    x = tf.convert_to_tensor(batch["x"], dtype=model.dtype)
    dt = tf.convert_to_tensor(batch["dt"], dtype=model.dtype)

    with tf.GradientTape(persistent=True) as tape3:
        tape3.watch(x)
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(x)
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(x)
                raw = model(x, training=True)
            u_x = componentwise_x_derivative(raw, x, tape1)
            del tape1
        u_xx = componentwise_x_derivative(u_x, x, tape2)
        del tape2
    u_xxx = componentwise_x_derivative(u_xx, x, tape3)
    del tape3

    if model.problem.name == "viscous_burgers_1d":
        operators = raw * u_x - float(model.problem.viscosity) * u_xx
        operator_x = tf.square(u_x) + raw * u_xx - float(model.problem.viscosity) * u_xxx
    elif model.problem.name == "allen_cahn_1d":
        reaction = float(model.problem.reaction_coefficient)
        diffusion = float(model.problem.diffusion)
        operators = -diffusion * u_xx + reaction * (raw**3) - reaction * raw
        operator_x = -diffusion * u_xxx + reaction * (3.0 * tf.square(raw) * u_x) - reaction * u_x
    elif model.problem.name == "heat_1d":
        operators = -float(model.problem.diffusion) * u_xx
        operator_x = -float(model.problem.diffusion) * u_xxx
    else:
        raise ValueError(f"Unsupported problem: {model.problem.name}")

    coupled = tf.linalg.matmul(operators, model.tableau.a_unified, transpose_b=True)
    coupled_x = tf.linalg.matmul(operator_x, model.tableau.a_unified, transpose_b=True)
    residual_stack = raw + dt * coupled - batch["u_start"]
    residual_x = u_x + dt * coupled_x
    if "u_start_x" in batch:
        residual_x = residual_x - batch["u_start_x"]
    return residual_stack, residual_x


def compute_finite_difference_residual_gradient_stack(
    model: RKNetwork,
    batch: dict[str, tf.Tensor],
    epsilon: float,
) -> tf.Tensor:
    x = tf.convert_to_tensor(batch["x"], dtype=model.dtype)
    step = tf.cast(epsilon, model.dtype)

    plus_batch = dict(batch)
    plus_batch["x"] = x + step
    minus_batch = dict(batch)
    minus_batch["x"] = x - step
    if "u_start_x" in batch:
        plus_batch["u_start"] = batch["u_start"] + step * batch["u_start_x"]
        minus_batch["u_start"] = batch["u_start"] - step * batch["u_start_x"]
    elif "x_label" in batch and "u_start_label" in batch:
        plus_batch["u_start"] = interpolate_labels_1d(batch["x_label"], batch["u_start_label"], plus_batch["x"])
        minus_batch["u_start"] = interpolate_labels_1d(batch["x_label"], batch["u_start_label"], minus_batch["x"])

    residual_plus = compute_residual_stack(model, plus_batch)
    residual_minus = compute_residual_stack(model, minus_batch)
    return (residual_plus - residual_minus) / (2.0 * step)


def interpolate_labels_1d(x_label: tf.Tensor, values: tf.Tensor, query_x: tf.Tensor) -> tf.Tensor:
    x_flat = tf.reshape(tf.cast(x_label, query_x.dtype), [-1])
    y_flat = tf.reshape(tf.cast(values, query_x.dtype), [-1])
    q_flat = tf.reshape(tf.cast(query_x, query_x.dtype), [-1])
    q_clipped = tf.clip_by_value(q_flat, x_flat[0], x_flat[-1])

    right = tf.searchsorted(x_flat, q_clipped, side="left")
    right = tf.clip_by_value(right, 1, tf.shape(x_flat)[0] - 1)
    left = right - 1

    x0 = tf.gather(x_flat, left)
    x1 = tf.gather(x_flat, right)
    y0 = tf.gather(y_flat, left)
    y1 = tf.gather(y_flat, right)
    denom = tf.maximum(x1 - x0, tf.cast(1.0e-12, query_x.dtype))
    weight = (q_clipped - x0) / denom
    return tf.reshape(y0 + weight * (y1 - y0), tf.shape(query_x))


def compute_residual_tensors(model: RKNetwork, batch: dict[str, tf.Tensor]) -> list[tf.Tensor]:
    residual_stack = compute_residual_stack(model, batch)
    return [residual_stack[:, i : i + 1] for i in range(model.stages + 1)]


def compute_gradient_loss(model: RKNetwork, batch: dict[str, tf.Tensor]) -> tf.Tensor:
    x = tf.convert_to_tensor(batch["x"], dtype=model.dtype)
    local_batch = dict(batch)
    local_batch["x"] = x
    with tf.GradientTape() as tape:
        tape.watch(x)
        residual_stack = compute_residual_stack(model, local_batch)
    residual_x = tf.squeeze(tape.batch_jacobian(residual_stack, x), axis=-1)
    return tf.reduce_sum(tf.square(residual_x))


def compute_weighted_residual_sse(
    residual_stack: tf.Tensor,
    final_residual_weight: float,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    if final_residual_weight <= 0.0:
        raise ValueError("enhancement.residual_loss.final_residual_weight must be positive")
    squared = tf.square(residual_stack)
    stage_sse = tf.reduce_sum(squared[:, :-1])
    final_sse = tf.reduce_sum(squared[:, -1:])
    if final_residual_weight == 1.0:
        return tf.reduce_sum(squared), stage_sse, final_sse
    stage_count = tf.cast(tf.shape(residual_stack)[1] - 1, residual_stack.dtype)
    weight = tf.cast(final_residual_weight, residual_stack.dtype)
    scale = (stage_count + 1.0) / (stage_count + weight)
    return scale * (stage_sse + weight * final_sse), stage_sse, final_sse


def compute_loss_terms(
    model: RKNetwork,
    problem_name: str,
    batch: dict[str, tf.Tensor],
    enhancement_cfg: dict | None = None,
) -> dict[str, tf.Tensor]:
    gradient_cfg = normalize_feature_config((enhancement_cfg or {}).get("gradient", {}))
    gradient_enabled = bool(gradient_cfg.get("enabled", False))
    gradient_weight = float(gradient_cfg.get("weight", 1.0))
    residual_stack = compute_residual_stack(model, batch)
    residual_loss_cfg = dict((enhancement_cfg or {}).get("residual_loss", {}))
    final_residual_weight = float(residual_loss_cfg.get("final_residual_weight", 1.0))
    sse_n, sse_n_stage_raw, sse_n_final_raw = compute_weighted_residual_sse(
        residual_stack,
        final_residual_weight,
    )
    residual_normalization = str(residual_loss_cfg.get("normalization", "legacy_sse"))
    if residual_normalization == "fixed_mass":
        base_points = int(residual_loss_cfg["base_points"])
        if base_points <= 0:
            raise ValueError("enhancement.residual_loss.base_points must be positive")
        current_points = tf.cast(tf.shape(residual_stack)[0], model.dtype)
        sse_n = sse_n * tf.cast(base_points, model.dtype) / current_points
    elif residual_normalization != "legacy_sse":
        raise ValueError(f"Unsupported residual_loss.normalization: {residual_normalization}")
    if gradient_enabled and gradient_weight != 0.0:
        gradient_batch = make_gradient_batch(batch)
        if gradient_batch is batch:
            gradient_residual_stack = residual_stack
        else:
            gradient_residual_stack = compute_residual_stack(model, gradient_batch)
        gradient_method = str(gradient_cfg.get("method", "finite_difference"))
        if gradient_method == "autodiff":
            gradient_residual_stack, residual_x = compute_residual_and_gradient_stacks(model, gradient_batch)
        elif gradient_method == "finite_difference":
            residual_x = compute_finite_difference_residual_gradient_stack(
                model,
                gradient_batch,
                epsilon=float(gradient_cfg.get("epsilon", 1.0e-3)),
            )
        else:
            raise ValueError(f"Unsupported gradient.method: {gradient_method}")
        gradient_target = str(gradient_cfg.get("target", "all_residuals"))
        gradient_values = select_gradient_components(residual_x, gradient_target)
        residual_values = select_gradient_components(gradient_residual_stack, gradient_target)
        gradient_weighting = str(gradient_cfg.get("weighting", "none"))
        residual_risk = tf.reduce_mean(tf.square(residual_values))
        # 基础损失 sse_n 是 reduce_sum，因此梯度风险也使用 reduce_sum。
        # 正式 all_residuals 口径下两项都有 N*(q+1) 个标量，固定 weight
        # 直接对应 gPINN 的“残差均值 + w_g*梯度均值”。单分量 target
        # 的项数不同，只保留为历史探索，不能沿用这一权重解释。
        # 修正前此处是 reduce_mean，使 weight 与 wgi 相差 N*C 倍（250*51=12750），
        # 该超参失去可解释量纲（见 docs/02-实验方案/2026-09-23-已跑实验与待跑实验.md 第三节）。
        component_scale = float(gradient_cfg.get("component_scale", 1.0))
        if not np.isfinite(component_scale) or component_scale <= 0:
            raise ValueError("gradient.component_scale must be finite and positive")
        if gradient_weighting == "none":
            sse_g = component_scale * tf.reduce_sum(tf.square(gradient_values))
        elif gradient_weighting == "residual_magnitude":
            scores = tf.stop_gradient(tf.abs(residual_values))
            mean_score = tf.reduce_mean(scores) + tf.cast(1.0e-12, model.dtype)
            weights = tf.stop_gradient(scores / mean_score)
            sse_g = component_scale * tf.reduce_sum(weights * tf.square(gradient_values))
            residual_risk = tf.reduce_mean(weights * tf.square(residual_values))
        else:
            raise ValueError(f"Unsupported gradient.weighting: {gradient_weighting}")
    else:
        sse_g = tf.zeros_like(sse_n)
        residual_risk = tf.zeros_like(sse_n)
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
    gradient_normalize = str(gradient_cfg.get("normalize", "none"))
    if not gradient_enabled or gradient_weight == 0.0:
        gradient_loss = tf.zeros_like(sse_n)
    elif gradient_normalize == "relative_to_sse_n":
        alpha = float(gradient_cfg.get("alpha", gradient_weight))
        normalize_epsilon = tf.cast(float(gradient_cfg.get("normalize_epsilon", 1.0e-12)), model.dtype)
        gradient_scale = tf.stop_gradient(sse_n / (sse_g + normalize_epsilon))
        gradient_loss = alpha * gradient_scale * sse_g
    elif gradient_normalize == "ratio_to_sse_n":
        alpha = float(gradient_cfg.get("alpha", 0.01))
        normalize_epsilon = tf.cast(float(gradient_cfg.get("normalize_epsilon", 1.0e-12)), model.dtype)
        gradient_loss = alpha * tf.stop_gradient(sse_n) * sse_g / tf.stop_gradient(sse_g + normalize_epsilon)
    elif gradient_normalize == "bounded_relative_roughness":
        alpha = float(gradient_cfg.get("alpha", 0.01))
        normalize_epsilon = tf.cast(float(gradient_cfg.get("normalize_epsilon", 1.0e-12)), model.dtype)
        spatial_scale = tf.reduce_mean(tf.abs(batch["x_right"] - batch["x_left"]))
        spatial_scale = tf.maximum(spatial_scale, normalize_epsilon)
        # 该分支的 roughness_ratio 是「梯度风险 / 残差风险」的比值，必须与 residual_risk（均值）
        # 同口径，故此处显式用均值，不受上面 sse_g 改为求和的影响。
        mean_gradient_risk = tf.reduce_mean(tf.square(gradient_values))
        scaled_gradient_risk = tf.square(spatial_scale) * mean_gradient_risk
        roughness_ratio = scaled_gradient_risk / tf.stop_gradient(residual_risk + scaled_gradient_risk + normalize_epsilon)
        gradient_loss = alpha * tf.stop_gradient(sse_n) * roughness_ratio
        sse_g = scaled_gradient_risk
    elif gradient_normalize == "none":
        gradient_loss = gradient_weight * sse_g
    else:
        raise ValueError(f"Unsupported gradient.normalize: {gradient_normalize}")
    total = sse_n + sse_b + gradient_loss
    terms = {
        "loss": total,
        "sse_n": sse_n,
        "sse_n_stage_raw": sse_n_stage_raw,
        "sse_n_final_raw": sse_n_final_raw,
        "final_residual_weight": tf.cast(final_residual_weight, model.dtype),
        "sse_b": sse_b,
        "sse_g": sse_g,
        "sse_g_loss": gradient_loss,
    }
    return terms


def make_gradient_batch(batch: dict[str, tf.Tensor]) -> dict[str, tf.Tensor]:
    if "gradient_x" not in batch:
        return batch
    gradient_x = batch["gradient_x"]
    return {
        **batch,
        "x": gradient_x,
        "u_start": batch["gradient_u_start"],
        "dt": tf.ones_like(gradient_x) * batch["dt"][0, 0],
    }


def compute_loss(
    model: RKNetwork,
    problem_name: str,
    batch: dict[str, tf.Tensor],
    enhancement_cfg: dict | None = None,
) -> tf.Tensor:
    return compute_loss_terms(model, problem_name, batch, enhancement_cfg)["loss"]


def slice_training_batch(batch: dict[str, tf.Tensor], start: int, stop: int) -> dict[str, tf.Tensor]:
    sliced = dict(batch)
    for key in ("x", "u_start", "dt", "u_start_x"):
        if key in batch:
            sliced[key] = batch[key][start:stop]
    return sliced


def select_gradient_components(values: tf.Tensor, target: str) -> tf.Tensor:
    if target == "all_residuals":
        return values
    if target == "stage_residuals":
        return values[:, :-1]
    if target == "final_residual":
        return values[:, -1:]
    raise ValueError(f"Unsupported gradient.target: {target}")


def compute_plain_gradient_penalty(
    model: RKNetwork,
    batch: dict[str, tf.Tensor],
    gradient_cfg: dict,
) -> tf.Tensor:
    method = str(gradient_cfg.get("method", "autodiff"))
    if method == "autodiff":
        _, residual_x = compute_residual_and_gradient_stacks(model, batch)
    elif method == "finite_difference":
        residual_x = compute_finite_difference_residual_gradient_stack(
            model, batch, epsilon=float(gradient_cfg.get("epsilon", 1.0e-3))
        )
    else:
        raise ValueError(f"Unsupported gradient.method: {method}")
    target = str(gradient_cfg.get("target", "final_residual"))
    residual_x = select_gradient_components(residual_x, target)
    if str(gradient_cfg.get("weighting", "none")) != "none":
        raise ValueError("gradient microbatch currently requires gradient.weighting=none")
    if str(gradient_cfg.get("normalize", "none")) != "none":
        raise ValueError("gradient microbatch currently requires gradient.normalize=none")
    # 与 compute_loss_terms 保持一致：返回**求和**而非均值（见该函数内的归一化口径说明）。
    component_scale = float(gradient_cfg.get("component_scale", 1.0))
    if not np.isfinite(component_scale) or component_scale <= 0:
        raise ValueError("gradient.component_scale must be finite and positive")
    return component_scale * tf.reduce_sum(tf.square(residual_x))


def adam_gradients_with_microbatch(
    model: RKNetwork,
    problem_name: str,
    batch: dict[str, tf.Tensor],
    enhancement_cfg: dict,
    microbatch_size: int,
) -> tuple[dict[str, tf.Tensor], list[tf.Tensor]]:
    gradient_cfg = normalize_feature_config(enhancement_cfg.get("gradient", {}))
    base_cfg = {**enhancement_cfg, "gradient": {**gradient_cfg, "enabled": False}}
    with tf.GradientTape() as tape:
        terms = compute_loss_terms(model, problem_name, batch, base_cfg)
    base_grads = tape.gradient(terms["loss"], model.trainable_variables)
    accumulated = [tf.zeros_like(variable) for variable in model.trainable_variables]
    n_points = int(batch["x"].shape[0])
    gradient_risk = tf.zeros((), dtype=model.dtype)
    gradient_loss = tf.zeros((), dtype=model.dtype)
    gradient_weight = tf.cast(float(gradient_cfg.get("weight", 1.0)), model.dtype)
    for start in range(0, n_points, microbatch_size):
        stop = min(start + microbatch_size, n_points)
        # micro_risk 现在是该 microbatch 上的**求和**（见 compute_plain_gradient_penalty），
        # 所以直接相加即得全批次的求和，不需要再乘 (n_mb/N) 的均值权重。
        microbatch = slice_training_batch(batch, start, stop)
        with tf.GradientTape() as gradient_tape:
            micro_risk = compute_plain_gradient_penalty(model, microbatch, gradient_cfg)
            weighted_loss = gradient_weight * micro_risk
        micro_grads = gradient_tape.gradient(weighted_loss, model.trainable_variables)
        accumulated = [
            current + (tf.zeros_like(variable) if grad is None else grad)
            for current, grad, variable in zip(accumulated, micro_grads, model.trainable_variables)
        ]
        gradient_risk = gradient_risk + micro_risk
        gradient_loss = gradient_loss + weighted_loss
        del microbatch, micro_grads
    grads = [
        (tf.zeros_like(variable) if base is None else base) + extra
        for base, extra, variable in zip(base_grads, accumulated, model.trainable_variables)
    ]
    terms = {**terms, "loss": terms["loss"] + gradient_loss, "sse_g": gradient_risk, "sse_g_loss": gradient_loss}
    return terms, grads


def get_loss_threshold(phase_cfg: dict) -> float | None:
    threshold = phase_cfg.get("loss_threshold")
    if threshold is None:
        return None
    return float(threshold)


def get_log_every(logging_cfg: dict, key: str, default: int) -> int:
    value = logging_cfg.get(key, default)
    return max(1, int(value))


def process_peak_memory_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux and the other supported Unix platforms report KiB.
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def select_diverse_candidates(
    candidate_x: np.ndarray,
    scores: np.ndarray,
    count: int,
    active_x: np.ndarray,
    min_distance: float,
) -> np.ndarray:
    order = np.argsort(scores)[::-1]
    selected: list[int] = []
    occupied = active_x.reshape(-1).astype(float).tolist()
    for index in order:
        value = float(candidate_x[index, 0])
        if min_distance > 0.0 and any(abs(value - other) < min_distance for other in occupied):
            continue
        selected.append(int(index))
        occupied.append(value)
        if len(selected) >= count:
            break
    return np.asarray(selected, dtype=np.int64)


def mirror_pair_indices(values: np.ndarray, center: float = 0.0, decimals: int = 12) -> tuple[list[tuple[int, int]], list[int]]:
    """Return exact reflected pairs and indices without a reflected partner."""
    flat = np.asarray(values).reshape(-1)
    by_value = {round(float(value), decimals): index for index, value in enumerate(flat)}
    pairs: list[tuple[int, int]] = []
    matched: set[int] = set()
    for index, value in enumerate(flat):
        if index in matched:
            continue
        partner = by_value.get(round(2.0 * center - float(value), decimals))
        if partner is None or partner == index or partner in matched:
            continue
        pairs.append((index, partner))
        matched.update((index, partner))
    unmatched = [index for index in range(flat.size) if index not in matched]
    return pairs, unmatched


def select_diverse_mirror_pairs(
    candidate_x: np.ndarray,
    scores: np.ndarray,
    point_count: int,
    min_distance: float,
    center: float = 0.0,
) -> np.ndarray:
    """Select reflected candidate pairs using max pair score and point spacing."""
    if point_count <= 0 or point_count % 2 != 0:
        raise ValueError("paired RAR requires a positive even point count")
    pairs, _ = mirror_pair_indices(candidate_x, center=center)
    order = sorted(pairs, key=lambda pair: max(float(scores[pair[0]]), float(scores[pair[1]])), reverse=True)
    selected: list[int] = []
    occupied: list[float] = []
    for left, right in order:
        pair_values = [float(candidate_x[left, 0]), float(candidate_x[right, 0])]
        if min_distance > 0.0:
            if abs(pair_values[0] - pair_values[1]) < min_distance:
                continue
            if any(abs(value - other) < min_distance for value in pair_values for other in occupied):
                continue
        selected.extend((left, right))
        occupied.extend(pair_values)
        if len(selected) >= point_count:
            break
    return np.asarray(selected[:point_count], dtype=np.int64)


def max_gradient_protected_pair(
    active_x: np.ndarray,
    active_labels: np.ndarray,
    center: float = 0.0,
) -> tuple[int, int] | None:
    """Find the complete active pair nearest the steepest current-state location."""
    x = np.asarray(active_x).reshape(-1)
    labels = np.asarray(active_labels).reshape(-1)
    pairs, _ = mirror_pair_indices(x, center=center)
    if not pairs or x.size < 3:
        return None
    order = np.argsort(x)
    gradient = np.gradient(labels[order], x[order])
    peak_x = float(x[order[int(np.argmax(np.abs(gradient)))]])
    target_radius = abs(peak_x - center)
    return min(pairs, key=lambda pair: abs(abs(float(x[pair[0]]) - center) - target_radius))


def normalize_feature_config(value, default_enabled: bool = False) -> dict:
    if isinstance(value, bool):
        return {"enabled": value}
    if value is None:
        return {"enabled": default_enabled}
    return dict(value)


def enhancement_for_interval(enhancement_cfg: dict, interval: int) -> dict:
    gradient_cfg = normalize_feature_config(enhancement_cfg.get("gradient", {}))
    enabled_intervals = gradient_cfg.get("enabled_intervals")
    if enabled_intervals is None:
        return enhancement_cfg
    if not isinstance(enabled_intervals, list) or not enabled_intervals:
        raise ValueError("gradient.enabled_intervals must be a non-empty list")
    normalized = [int(value) for value in enabled_intervals]
    if len(set(normalized)) != len(normalized) or min(normalized) < 0:
        raise ValueError("gradient.enabled_intervals must contain unique non-negative intervals")
    active_gradient_cfg = {
        **gradient_cfg,
        "enabled": bool(gradient_cfg.get("enabled", False)) and interval in normalized,
    }
    return {**enhancement_cfg, "gradient": active_gradient_cfg}


def enhancement_for_lbfgs(enhancement_cfg: dict, interval: int) -> dict:
    gradient_cfg = normalize_feature_config(enhancement_cfg.get("gradient", {}))
    apply_to_lbfgs = bool(gradient_cfg.get("apply_to_lbfgs", True))
    apply_initial_only = bool(gradient_cfg.get("lbfgs_apply_initial_only", False))
    if apply_to_lbfgs and (not apply_initial_only or interval == 0):
        lbfgs_gradient_cfg = dict(gradient_cfg)
        if "lbfgs_weight" in gradient_cfg:
            lbfgs_gradient_cfg["weight"] = float(gradient_cfg["lbfgs_weight"])
        if interval == 0 and "lbfgs_alpha_initial" in gradient_cfg:
            lbfgs_gradient_cfg["alpha"] = float(gradient_cfg["lbfgs_alpha_initial"])
        elif interval > 0 and "lbfgs_alpha_later" in gradient_cfg:
            lbfgs_gradient_cfg["alpha"] = float(gradient_cfg["lbfgs_alpha_later"])
        elif "lbfgs_alpha" in gradient_cfg:
            lbfgs_gradient_cfg["alpha"] = float(gradient_cfg["lbfgs_alpha"])
        return {**enhancement_cfg, "gradient": lbfgs_gradient_cfg}
    lbfgs_gradient_cfg = {**gradient_cfg, "enabled": False}
    return {**enhancement_cfg, "gradient": lbfgs_gradient_cfg}


def add_fixed_gradient_subset(
    batch: dict[str, tf.Tensor],
    x_train: np.ndarray,
    current_train: np.ndarray,
    dtype: str,
    sample_ratio: float,
    seed: int,
) -> tuple[dict[str, tf.Tensor], int]:
    if sample_ratio <= 0.0 or sample_ratio >= 1.0:
        return batch, int(x_train.shape[0])
    sample_count = max(1, int(np.ceil(x_train.shape[0] * sample_ratio)))
    rng = np.random.RandomState(seed)
    local_indices = np.sort(rng.choice(x_train.shape[0], sample_count, replace=False))
    subset_batch = dict(batch)
    subset_batch["gradient_x"] = tf.constant(x_train[local_indices], dtype=dtype)
    subset_batch["gradient_u_start"] = tf.constant(current_train[local_indices].reshape(-1, 1), dtype=dtype)
    return subset_batch, sample_count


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
    sse_g: float | None = None,
    sse_g_loss: float | None = None,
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
    if sse_g is not None:
        parts.append(f"sse_g={sse_g:.12e}")
    if sse_g_loss is not None:
        parts.append(f"sse_g_loss={sse_g_loss:.12e}")
    if extra_parts:
        parts.extend(extra_parts)
    return ", ".join(parts)


def build_progress_metrics(
    model: RKNetwork,
    problem_name: str,
    batch: dict[str, tf.Tensor],
    enhancement_cfg: dict | None = None,
) -> dict[str, float]:
    terms = compute_loss_terms(model, problem_name, batch, enhancement_cfg)
    return {
        "loss": float(terms["loss"].numpy()),
        "sse_n": float(terms["sse_n"].numpy()),
        "sse_n_stage_raw": float(terms["sse_n_stage_raw"].numpy()),
        "sse_n_final_raw": float(terms["sse_n_final_raw"].numpy()),
        "final_residual_weight": float(terms["final_residual_weight"].numpy()),
        "sse_b": float(terms["sse_b"].numpy()),
        "sse_g": float(terms["sse_g"].numpy()),
        "sse_g_loss": float(terms["sse_g_loss"].numpy()),
    }


def make_batch(
    x: np.ndarray,
    current: np.ndarray,
    dt: float,
    dtype: str,
    x_left_value: float | None = None,
    x_right_value: float | None = None,
    x_label: np.ndarray | None = None,
    current_label: np.ndarray | None = None,
    current_x_derivative: np.ndarray | None = None,
) -> dict[str, tf.Tensor]:
    n = x.shape[0]
    x_left_value = float(x.min()) if x_left_value is None else float(x_left_value)
    x_right_value = float(x.max()) if x_right_value is None else float(x_right_value)
    x_label = x if x_label is None else x_label
    current_label = current if current_label is None else current_label
    batch = {
        "x": tf.constant(x, dtype=dtype),
        "u_start": tf.constant(current.reshape(-1, 1), dtype=dtype),
        "x_label": tf.constant(x_label, dtype=dtype),
        "u_start_label": tf.constant(current_label.reshape(-1, 1), dtype=dtype),
        "dt": tf.constant(np.full((n, 1), dt, dtype=np.float64), dtype=dtype),
        "x_left": tf.constant([[x_left_value]], dtype=dtype),
        "x_right": tf.constant([[x_right_value]], dtype=dtype),
    }
    if current_x_derivative is not None:
        batch["u_start_x"] = tf.constant(current_x_derivative.reshape(-1, 1), dtype=dtype)
    return batch


def residual_scores_for_candidates(
    model: RKNetwork,
    x_candidates: np.ndarray,
    labels: np.ndarray,
    dt: float,
    dtype: str,
    x_left_value: float,
    x_right_value: float,
    chunk_size: int | None = None,
    score_mode: str = "all_rms",
) -> np.ndarray:
    # Paper RAR ranks candidates by the absolute PDE residual, not by the
    # gradient-enhancement terms or a combined squared score. Keep the
    # candidate pool deterministic while evaluating it in bounded chunks.
    chunk_size = int(chunk_size or x_candidates.shape[0])
    if chunk_size <= 0:
        raise ValueError("rar.candidate_chunk_size must be positive")
    scores = []
    for start in range(0, x_candidates.shape[0], chunk_size):
        stop = min(start + chunk_size, x_candidates.shape[0])
        batch = make_batch(
            x_candidates[start:stop],
            labels[start:stop],
            dt,
            dtype,
            x_left_value=x_left_value,
            x_right_value=x_right_value,
        )
        residual = compute_residual_stack(model, batch)
        if score_mode == "all_rms":
            chunk_scores = tf.sqrt(tf.reduce_mean(tf.square(residual), axis=1))
        elif score_mode == "final":
            chunk_scores = tf.abs(residual[:, -1])
        elif score_mode == "max_stage":
            chunk_scores = tf.reduce_max(tf.abs(residual), axis=1)
        else:
            raise ValueError(f"Unsupported rar.score_mode: {score_mode}")
        scores.append(chunk_scores.numpy().reshape(-1))
        del batch, residual, chunk_scores
    return np.concatenate(scores) if scores else np.empty((0,), dtype=np.float32)


def interpolate_labels_numpy(x_label: np.ndarray, values: np.ndarray, query_x: np.ndarray) -> np.ndarray:
    x_flat = x_label.reshape(-1)
    y_flat = values.reshape(-1)
    q_flat = query_x.reshape(-1)
    return np.interp(q_flat, x_flat, y_flat).reshape(-1)


def candidate_points_for_rar(
    *,
    x_full: np.ndarray,
    current_labels_full: np.ndarray,
    active_x: np.ndarray,
    rar_cfg: dict,
    rng: np.random.RandomState,
    teacher: RKNetwork | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int] | None]:
    source = str(rar_cfg.get("candidate_source", "continuous"))
    candidate_count = int(rar_cfg.get("candidate_points", x_full.shape[0]))

    if source == "reference_grid":
        active_values = np.round(active_x.reshape(-1), decimals=14)
        full_values = np.round(x_full.reshape(-1), decimals=14)
        active_mask = np.isin(full_values, active_values)
        inactive_indices = np.flatnonzero(~active_mask)
        if inactive_indices.size == 0:
            return np.empty((0, 1)), np.empty((0,)), []
        candidate_count = min(candidate_count, inactive_indices.size)
        if candidate_count < inactive_indices.size:
            candidate_indices = np.sort(rng.choice(inactive_indices, candidate_count, replace=False))
        else:
            candidate_indices = inactive_indices
        return x_full[candidate_indices], current_labels_full[candidate_indices], candidate_indices.tolist()

    if source not in {"continuous", "uniform", "fixed_uniform"}:
        raise ValueError(f"Unsupported rar.candidate_source: {source}")

    x_min = float(rar_cfg.get("x_min", float(x_full.min())))
    x_max = float(rar_cfg.get("x_max", float(x_full.max())))
    mirror_pool = bool(rar_cfg.get("mirror_candidate_pool", False))
    mirror_center = float(rar_cfg.get("mirror_center", 0.5 * (x_min + x_max)))
    if mirror_pool:
        if candidate_count <= 0 or candidate_count % 2 != 0:
            raise ValueError("rar.candidate_points must be a positive even number for a mirror candidate pool")
        half_count = candidate_count // 2
        if source == "fixed_uniform":
            right = np.linspace(mirror_center, x_max, half_count + 2, dtype=np.float64)[1:-1]
        else:
            right = rng.uniform(mirror_center, x_max, size=half_count)
        left = 2.0 * mirror_center - right
        if min_distance := float(rar_cfg.get("min_distance", 0.0)):
            if active_x.size:
                active = active_x.reshape(1, -1)
                keep = (np.min(np.abs(left.reshape(-1, 1) - active), axis=1) >= min_distance) & (
                    np.min(np.abs(right.reshape(-1, 1) - active), axis=1) >= min_distance
                )
                left, right = left[keep], right[keep]
        candidate_x = np.concatenate([left, right]).reshape(-1, 1)
    elif source == "fixed_uniform":
        candidate_x = np.linspace(x_min, x_max, candidate_count + 2, dtype=np.float64)[1:-1].reshape(-1, 1)
    else:
        candidate_x = rng.uniform(x_min, x_max, size=(candidate_count, 1))

    min_distance = float(rar_cfg.get("min_distance", 0.0))
    if not mirror_pool and min_distance > 0.0 and active_x.size:
        distances = np.min(np.abs(candidate_x - active_x.reshape(1, -1)), axis=1)
        candidate_x = candidate_x[distances >= min_distance]
    candidate_x = np.unique(np.round(candidate_x.reshape(-1), decimals=14)).reshape(-1, 1)
    candidate_x = np.sort(candidate_x, axis=0)
    if teacher is None:
        spline = CubicSpline(x_full.reshape(-1), current_labels_full.reshape(-1), bc_type="natural")
        candidate_labels = spline(candidate_x.reshape(-1)).reshape(-1)
    else:
        candidate_labels = (
            teacher.next_solution(tf.constant(candidate_x, dtype=teacher.dtype))
            .numpy()
            .reshape(-1)
        )
    return candidate_x, candidate_labels, None


def refine_training_points(
    *,
    model: RKNetwork,
    x_full: np.ndarray,
    current_labels_full: np.ndarray,
    active_x: np.ndarray,
    active_labels: np.ndarray,
    dt: float,
    dtype: str,
    rar_cfg: dict,
    rar_state: dict,
    rng: np.random.RandomState,
    interval: int,
    trigger: str,
    teacher: RKNetwork | None = None,
    candidate_rng: np.random.RandomState | None = None,
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    add_points = int(rar_cfg.get("add_points", 0))
    # 允许按触发点覆盖单次点数（例如第 300 步换 15 点、第 600 步换 10 点）。
    # 未列在表中的触发点沿用 add_points。
    add_points_by_trigger = rar_cfg.get("add_points_by_trigger") or {}
    if trigger in add_points_by_trigger:
        add_points = int(add_points_by_trigger[trigger])
    max_points = int(rar_cfg.get("max_points", active_x.shape[0]))
    strategy = str(rar_cfg.get("strategy", "add"))
    if add_points <= 0 or (strategy != "replace" and active_x.shape[0] >= max_points):
        return active_x, active_labels, None

    candidate_x, candidate_labels, candidate_indices = candidate_points_for_rar(
        x_full=x_full,
        current_labels_full=current_labels_full,
        active_x=active_x,
        rar_cfg=rar_cfg,
        rng=candidate_rng if candidate_rng is not None else rng,
        teacher=teacher,
    )
    if candidate_x.shape[0] == 0:
        return active_x, active_labels, None

    remaining_capacity = max_points - active_x.shape[0]
    if strategy == "replace":
        add_points = min(add_points, active_x.shape[0] - 2, candidate_x.shape[0])
    else:
        add_points = min(add_points, remaining_capacity, candidate_x.shape[0])
    if add_points <= 0:
        return active_x, active_labels, None
    selection_method = str(rar_cfg.get("selection", "residual"))
    removal_method = str(rar_cfg.get("removal", "low_residual"))
    threshold_requested = rar_cfg.get("mean_residual_score_threshold") is not None or rar_cfg.get(
        "auto_mean_residual_score_threshold_ratio"
    ) is not None
    needs_candidate_residual = selection_method == "residual" or threshold_requested
    if needs_candidate_residual:
        scores = residual_scores_for_candidates(
            model,
            candidate_x,
            candidate_labels,
            dt,
            dtype,
            x_left_value=float(x_full.min()),
            x_right_value=float(x_full.max()),
            chunk_size=int(rar_cfg.get("candidate_chunk_size", candidate_x.shape[0])),
            score_mode=str(rar_cfg.get("score_mode", "all_rms")),
        )
    else:
        scores = np.zeros(candidate_x.shape[0], dtype=np.float32)
    max_candidate_score = float(np.max(scores)) if scores.size else 0.0
    mean_candidate_score = float(np.mean(scores)) if scores.size else 0.0
    mean_score_threshold = rar_cfg.get("mean_residual_score_threshold")
    threshold_source = "config"
    if mean_score_threshold is None:
        ratio = rar_cfg.get("auto_mean_residual_score_threshold_ratio")
        if ratio is not None:
            ratio = float(ratio)
            if ratio <= 0.0:
                raise ValueError("rar.auto_mean_residual_score_threshold_ratio must be positive")
            if rar_state.get("mean_residual_score_threshold") is None:
                rar_state["mean_residual_score_threshold"] = mean_candidate_score * ratio
                event = {
                    "interval": interval,
                    "trigger": trigger,
                    "candidate_source": str(rar_cfg.get("candidate_source", "continuous")),
                    "added_points": 0,
                    "total_points": int(active_x.shape[0]),
                    "selected_indices": [],
                    "selected_x": [],
                    "selected_scores": [],
                    "max_candidate_score": max_candidate_score,
                    "mean_candidate_score": mean_candidate_score,
                    "mean_residual_score_threshold": float(rar_state["mean_residual_score_threshold"]),
                    "threshold_source": "auto_initial_ratio",
                    "threshold_calibrated": True,
                    "skipped_by_threshold": True,
                }
                return active_x, active_labels, event
            mean_score_threshold = rar_state["mean_residual_score_threshold"]
            threshold_source = "auto_initial_ratio"
    if mean_score_threshold is not None and mean_candidate_score <= float(mean_score_threshold):
        event = {
            "interval": interval,
            "trigger": trigger,
            "candidate_source": str(rar_cfg.get("candidate_source", "continuous")),
            "added_points": 0,
            "total_points": int(active_x.shape[0]),
            "selected_indices": [],
            "selected_x": [],
            "selected_scores": [],
            "max_candidate_score": max_candidate_score,
            "mean_candidate_score": mean_candidate_score,
            "mean_residual_score_threshold": float(mean_score_threshold),
            "threshold_source": threshold_source,
            "threshold_calibrated": False,
            "skipped_by_threshold": True,
        }
        return active_x, active_labels, event
    selection_scores = scores
    mirror_pairs_enabled = bool(rar_cfg.get("mirror_pairs", False))
    mirror_center = float(rar_cfg.get("mirror_center", 0.0))
    if selection_method == "random":
        selection_scores = rng.uniform(size=scores.shape[0])
    if mirror_pairs_enabled:
        chosen_local = select_diverse_mirror_pairs(
            candidate_x,
            selection_scores,
            add_points,
            float(rar_cfg.get("selection_min_distance", rar_cfg.get("min_distance", 0.0))),
            center=mirror_center,
        )
    elif selection_method == "fixed":
        chosen_local = np.unique(np.linspace(0, candidate_x.shape[0] - 1, add_points, dtype=np.int64))
    elif selection_method in {"random", "residual"}:
        chosen_local = select_diverse_candidates(
            candidate_x,
            selection_scores,
            add_points,
            np.empty((0, 1), dtype=active_x.dtype),
            float(rar_cfg.get("selection_min_distance", rar_cfg.get("min_distance", 0.0))),
        )
    else:
        raise ValueError(f"Unsupported rar.selection: {selection_method}")
    chosen_local = chosen_local[:add_points]
    chosen_x = candidate_x[chosen_local]
    chosen_labels = candidate_labels[chosen_local]
    selected_count = int(chosen_x.shape[0])
    if selected_count == 0:
        return active_x, active_labels, None
    initial_pairs, initial_unmatched = mirror_pair_indices(active_x, center=mirror_center)
    protected_x: list[float] = []
    if strategy == "replace":
        if removal_method == "low_residual":
            active_scores = residual_scores_for_candidates(
                model,
                active_x,
                active_labels,
                dt,
                dtype,
                x_left_value=float(x_full.min()),
                x_right_value=float(x_full.max()),
                chunk_size=int(rar_cfg.get("active_chunk_size", 128)),
                score_mode=str(rar_cfg.get("score_mode", "all_rms")),
            )
        else:
            active_scores = np.zeros(active_x.shape[0], dtype=np.float32)
        protected = np.isclose(active_x.reshape(-1), float(x_full.min())) | np.isclose(
            active_x.reshape(-1), float(x_full.max())
        )
        if bool(rar_cfg.get("protect_max_gradient_pair", False)):
            protected_pair = max_gradient_protected_pair(active_x, active_labels, center=mirror_center)
            if protected_pair is not None:
                protected[list(protected_pair)] = True
                protected_x = active_x[list(protected_pair)].reshape(-1).astype(float).tolist()
        removable = np.flatnonzero(~protected)
        if mirror_pairs_enabled:
            if selected_count % 2 != 0:
                raise ValueError("paired RAR selected an odd number of points")
            removable_set = set(map(int, removable))
            removable_pairs = [
                pair for pair in initial_pairs if pair[0] in removable_set and pair[1] in removable_set
            ]
            if removal_method == "random":
                pair_order = [removable_pairs[index] for index in rng.permutation(len(removable_pairs))]
            else:
                pair_order = sorted(
                    removable_pairs,
                    key=lambda pair: max(float(active_scores[pair[0]]), float(active_scores[pair[1]])),
                )
            remove_selected: list[int] = []
            for pair in pair_order:
                trial_remove = remove_selected + [int(pair[0]), int(pair[1])]
                trial_mask = np.ones(active_x.shape[0], dtype=bool)
                trial_mask[trial_remove] = False
                combined = np.sort(np.concatenate([active_x[trial_mask].reshape(-1), chosen_x.reshape(-1)]))
                if combined.size < 2 or float(np.max(np.diff(combined))) <= float(
                    rar_cfg.get("max_gap_factor", 3.0)
                ) * float(np.median(np.diff(np.sort(x_full.reshape(-1))))):
                    remove_selected.extend((int(pair[0]), int(pair[1])))
                if len(remove_selected) >= selected_count:
                    break
        else:
            if removal_method == "random":
                removal_order = rng.permutation(removable)
            else:
                removal_order = removable[np.argsort(active_scores[removable])]
            max_gap_factor = float(rar_cfg.get("max_gap_factor", 3.0))
            reference_spacing = float(np.median(np.diff(np.sort(x_full.reshape(-1)))))
            remove_selected = []
            for index in removal_order:
                trial_mask = np.ones(active_x.shape[0], dtype=bool)
                trial_mask[remove_selected + [int(index)]] = False
                combined = np.sort(np.concatenate([active_x[trial_mask].reshape(-1), chosen_x.reshape(-1)]))
                if combined.size < 2 or float(np.max(np.diff(combined))) <= max_gap_factor * reference_spacing:
                    remove_selected.append(int(index))
                if len(remove_selected) >= selected_count:
                    break
        if len(remove_selected) < selected_count:
            return active_x, active_labels, None
        remove_local = np.asarray(remove_selected, dtype=np.int64)
        keep_mask = np.ones(active_x.shape[0], dtype=bool)
        keep_mask[remove_local] = False
        refined_x = np.concatenate([active_x[keep_mask], chosen_x], axis=0)
        refined_labels = np.concatenate([active_labels.reshape(-1)[keep_mask], chosen_labels.reshape(-1)], axis=0)
        removed_x = active_x[remove_local].reshape(-1).astype(float).tolist()
    else:
        refined_x = np.concatenate([active_x, chosen_x], axis=0)
        refined_labels = np.concatenate([active_labels.reshape(-1), chosen_labels.reshape(-1)], axis=0)
        removed_x = []
    order = np.argsort(refined_x.reshape(-1))
    refined_x = refined_x[order]
    refined_labels = refined_labels[order]
    refined_spacing = np.diff(refined_x.reshape(-1))
    _, final_unmatched = mirror_pair_indices(refined_x, center=mirror_center)
    if mirror_pairs_enabled:
        selected_pairs, selected_unmatched = mirror_pair_indices(chosen_x, center=mirror_center)
        removed_pairs, removed_unmatched = mirror_pair_indices(np.asarray(removed_x), center=mirror_center)
        if len(selected_pairs) * 2 != selected_count or selected_unmatched:
            raise RuntimeError("paired RAR produced non-mirrored selected points")
        if strategy == "replace" and (len(removed_pairs) * 2 != len(removed_x) or removed_unmatched):
            raise RuntimeError("paired RAR produced non-mirrored removed points")
        if len(final_unmatched) != len(initial_unmatched):
            raise RuntimeError("paired RAR changed the number of points without mirror partners")
    event = {
        "interval": interval,
        "trigger": trigger,
        "candidate_source": str(rar_cfg.get("candidate_source", "continuous")),
        "added_points": int(chosen_x.shape[0]),
        "replaced_points": int(chosen_x.shape[0]) if strategy == "replace" else 0,
        "removed_x": removed_x,
        "mirror_candidate_pool": bool(rar_cfg.get("mirror_candidate_pool", False)),
        "mirror_pairs": mirror_pairs_enabled,
        "mirror_center": mirror_center,
        "protected_x": protected_x,
        "unmatched_points_before": len(initial_unmatched),
        "unmatched_points_after": len(final_unmatched),
        "strategy": strategy,
        "total_points": int(refined_x.shape[0]),
        "min_spacing": float(np.min(refined_spacing)) if refined_spacing.size else None,
        "max_gap": float(np.max(refined_spacing)) if refined_spacing.size else None,
        "selected_indices": None if candidate_indices is None else [candidate_indices[index] for index in chosen_local],
        "selected_x": chosen_x.reshape(-1).astype(float).tolist(),
        "selected_scores": selection_scores[chosen_local].astype(float).tolist(),
        "residual_scores_evaluated": needs_candidate_residual,
        "max_candidate_score": max_candidate_score,
        "mean_candidate_score": mean_candidate_score,
        "mean_residual_score_threshold": None if mean_score_threshold is None else float(mean_score_threshold),
        "threshold_source": None if mean_score_threshold is None else threshold_source,
        "threshold_calibrated": False,
        "skipped_by_threshold": False,
    }
    return refined_x, refined_labels, event


def train(config: dict) -> dict:
    training_started_at = time.monotonic()
    rar_elapsed_seconds = 0.0
    experiment_seed = int(config.get("experiment", {}).get("seed", 1234))
    tf.random.set_seed(experiment_seed)
    np.random.seed(experiment_seed)
    dtype = str(config.get("model", {}).get("dtype", "float32"))
    enhancement_cfg = config.get("enhancement", {})
    gradient_cfg = normalize_feature_config(enhancement_cfg.get("gradient", {}))
    enhancement_cfg = {**enhancement_cfg, "gradient": gradient_cfg}
    rar_cfg = normalize_feature_config(enhancement_cfg.get("rar", enhancement_cfg.get("adaptive_sampling", {})))
    enhancement_cfg = {**enhancement_cfg, "rar": rar_cfg}
    rar_enabled = bool(rar_cfg.get("enabled", False))
    rar_rng = np.random.RandomState(experiment_seed + 7919)
    problem = problem_from_config(config)
    boundary_left, boundary_right = problem_boundary_values(problem)
    x, time_grid, reference = build_reference(config)
    initial_active_indices = select_training_indices(config, x)
    x_train = x[initial_active_indices].copy()
    network = build_mlp_from_config(config)
    model = RKNetwork(network, problem, stages=int(config["model"]["rk_stages"]), dtype=dtype)
    _ = model(tf.constant(x[:1], dtype=dtype))
    teacher_network = build_mlp_from_config(config)
    teacher = RKNetwork(teacher_network, problem, stages=int(config["model"]["rk_stages"]), dtype=dtype)
    _ = teacher(tf.constant(x[:1], dtype=dtype))
    teacher.trainable = False

    output_dir = ensure_dir(config["experiment"]["output_dir"])
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    memory_soft_limit_mb = config.get("resources", {}).get("memory_soft_limit_mb")
    resume_enabled = bool(config.get("resources", {}).get("resume", False))
    checkpoint_every_adam = int(config.get("resources", {}).get("checkpoint_every_adam", 100))
    checkpoint_every_lbfgs = int(config.get("resources", {}).get("checkpoint_every_lbfgs", 50))
    history_path = output_dir / "train_history.jsonl"
    runtime_state_path = checkpoint_dir / "runtime_state.npz"
    completed_path = checkpoint_dir / "completed.json"
    if completed_path.exists() and not runtime_state_path.exists():
        raise FileExistsError(f"Completed output already exists: {output_dir}")
    resolved_config_path = output_dir / "config.resolved.json"
    if runtime_state_path.exists() and resolved_config_path.exists():
        previous_config = json.loads(resolved_config_path.read_text(encoding="utf-8"))
        if previous_config != config:
            raise ValueError(f"Resume config differs from the saved config under {output_dir}")
    save_json(config, resolved_config_path)
    opt_cfg = config["optimizer"]
    logging_cfg = config.get("logging", {})
    rar_events = []
    rar_state = {"mean_residual_score_threshold": None}
    predictions = [reference[0].copy()]
    current_labels_full = reference[0].copy()
    initial_spline = CubicSpline(x.reshape(-1), reference[0].reshape(-1), bc_type="natural")
    optimizer_step = 0
    start_interval = 0
    resume_adam_step = 0
    resume_optimizer_kind = "adam"
    resumed_x_train = None
    resumed_current_train = None
    resumed_current_train_x = None
    if resume_enabled and runtime_state_path.exists():
        state = np.load(runtime_state_path, allow_pickle=True)
        start_interval = int(state["interval"])
        resume_adam_step = int(state["adam_step"])
        if "optimizer_kind" in state:
            resume_optimizer_kind = str(state["optimizer_kind"])
        optimizer_step = int(state["optimizer_step"])
        predictions = [row.copy() for row in state["predictions"]]
        current_labels_full = state["current_labels_full"].copy()
        resumed_x_train = state["x_train"].copy()
        resumed_current_train = state["current_train"].copy()
        resumed_current_train_x = state["current_train_x"].copy() if state["current_train_x"].size else None
        if "rar_events_json" in state:
            rar_events = json.loads(str(state["rar_events_json"]))
        model.load_weights(str(checkpoint_dir / "resume_model.weights.h5"))
        if (checkpoint_dir / "resume_teacher.weights.h5").exists():
            teacher.load_weights(str(checkpoint_dir / "resume_teacher.weights.h5"))
        if "rar_rng_keys" in state:
            rar_rng.set_state(
                (
                    str(state["rar_rng_name"]),
                    state["rar_rng_keys"].astype(np.uint32),
                    int(state["rar_rng_pos"]),
                    int(state["rar_rng_has_gauss"]),
                    float(state["rar_rng_cached_gaussian"]),
                )
            )
    elif history_path.exists():
        history_path.unlink()
    adam_log_every = get_log_every(logging_cfg, "adam_log_every", 100)
    lbfgs_log_every = get_log_every(logging_cfg, "lbfgs_log_every", 50)

    def append_history(record: dict) -> None:
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def save_runtime_state(
        interval: int,
        adam_step: int,
        adam: tf.keras.optimizers.Optimizer | None,
        current_train: np.ndarray,
        current_train_x: np.ndarray | None,
    ) -> None:
        model.save_weights(str(checkpoint_dir / "resume_model.weights.h5"))
        teacher.save_weights(str(checkpoint_dir / "resume_teacher.weights.h5"))
        if adam is not None:
            tf.train.Checkpoint(model=model, teacher=teacher, optimizer=adam).write(str(checkpoint_dir / "adam_state"))
        rng_name, rng_keys, rng_pos, rng_has_gauss, rng_cached_gaussian = rar_rng.get_state()
        np.savez(
            runtime_state_path,
            interval=interval,
            adam_step=adam_step,
            optimizer_step=optimizer_step,
            optimizer_kind="adam" if adam is not None else "weights_only",
            predictions=np.stack(predictions),
            current_labels_full=current_labels_full,
            x_train=x_train,
            current_train=current_train,
            current_train_x=np.empty((0,)) if current_train_x is None else current_train_x,
            rar_rng_name=rng_name,
            rar_rng_keys=rng_keys,
            rar_rng_pos=rng_pos,
            rar_rng_has_gauss=rng_has_gauss,
            rar_rng_cached_gaussian=rng_cached_gaussian,
            rar_events_json=json.dumps(rar_events, ensure_ascii=False),
        )

    for interval in range(start_interval, int(config["train"]["interval_count"])):
        interval_enhancement_cfg = enhancement_for_interval(enhancement_cfg, interval)
        interval_gradient_cfg = normalize_feature_config(interval_enhancement_cfg.get("gradient", {}))
        resuming_interval = interval == start_interval and resume_adam_step > 0
        if interval > 0 and not resuming_interval:
            teacher.set_weights(model.get_weights())
        if resuming_interval:
            x_train = resumed_x_train.copy()
            current_train = resumed_current_train.copy()
            current_train_x = None if resumed_current_train_x is None else resumed_current_train_x.copy()
        elif interval == 0 or (rar_enabled and bool(rar_cfg.get("reset_each_interval", False))):
            x_train = x[initial_active_indices].copy()
        if not resuming_interval and interval > 0:
            current_train = teacher.next_solution(tf.constant(x_train, dtype=dtype)).numpy().reshape(-1)
            with tf.GradientTape() as teacher_tape:
                teacher_x = tf.constant(x_train, dtype=dtype)
                teacher_tape.watch(teacher_x)
                teacher_values = teacher.next_solution(teacher_x)
            current_train_x = teacher_tape.batch_jacobian(teacher_values, teacher_x).numpy().reshape(-1)
        elif not resuming_interval:
            current_train = initial_spline(x_train.reshape(-1)).reshape(-1)
            current_train_x = initial_spline(x_train.reshape(-1), 1).reshape(-1)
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
                        f"gradient_enabled={bool(interval_gradient_cfg.get('enabled', False))}",
                        f"gradient_apply_to_lbfgs={bool(interval_gradient_cfg.get('apply_to_lbfgs', True))}",
                        f"gradient_lbfgs_apply_initial_only={bool(interval_gradient_cfg.get('lbfgs_apply_initial_only', False))}",
                        f"final_residual_weight={float(interval_enhancement_cfg.get('residual_loss', {}).get('final_residual_weight', 1.0))}",
                        f"rar_enabled={rar_enabled}",
                ]
            )
        )
        batch = make_batch(
            x_train,
            current_train,
            float(config["train"]["delta_t"]),
            dtype,
            x_left_value=boundary_left,
            x_right_value=boundary_right,
            x_label=x,
            current_label=current_labels_full,
            current_x_derivative=current_train_x,
        )

        def apply_rar(trigger: str) -> bool:
            nonlocal x_train, current_train, current_train_x, batch, rar_elapsed_seconds
            rar_started_at = time.monotonic()
            seed_trigger = str(rar_cfg.get("candidate_seed_aliases", {}).get(trigger, trigger))
            trigger_code = sum((index + 1) * ord(character) for index, character in enumerate(seed_trigger))
            candidate_seed = (experiment_seed + 16127 + interval * 1000003 + trigger_code) % (2**32)
            x_train, current_train, event = refine_training_points(
                model=model,
                x_full=x,
                current_labels_full=current_labels_full,
                active_x=x_train,
                active_labels=current_train,
                dt=float(config["train"]["delta_t"]),
                dtype=dtype,
                rar_cfg=rar_cfg,
                rar_state=rar_state,
                rng=rar_rng,
                interval=interval,
                trigger=trigger,
                teacher=teacher if interval > 0 else None,
                candidate_rng=np.random.RandomState(candidate_seed),
            )
            if event is None:
                rar_elapsed_seconds += time.monotonic() - rar_started_at
                return False
            event["elapsed_seconds"] = time.monotonic() - rar_started_at
            event["candidate_seed"] = int(candidate_seed)
            event["candidate_seed_trigger"] = seed_trigger
            rar_elapsed_seconds += float(event["elapsed_seconds"])
            rar_events.append(event)
            append_history({"phase": "rar", **event})
            print(
                ", ".join(
                    [
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "phase=rar",
                        f"interval={interval}",
                        f"trigger={trigger}",
                        f"added_points={event['added_points']}",
                        f"total_points={event['total_points']}",
                        f"max_candidate_score={event['max_candidate_score']:.12e}",
                        f"mean_candidate_score={event['mean_candidate_score']:.12e}",
                        f"mean_residual_score_threshold={event['mean_residual_score_threshold']}",
                        f"threshold_calibrated={event.get('threshold_calibrated', False)}",
                        f"skipped_by_threshold={event['skipped_by_threshold']}",
                    ]
                )
            )
            if int(event["added_points"]) > 0:
                if interval > 0:
                    with tf.GradientTape() as teacher_tape:
                        teacher_x = tf.constant(x_train, dtype=dtype)
                        teacher_tape.watch(teacher_x)
                        teacher_values = teacher.next_solution(teacher_x)
                    current_train_x = teacher_tape.batch_jacobian(teacher_values, teacher_x).numpy().reshape(-1)
                else:
                    current_train_x = initial_spline(x_train.reshape(-1), 1).reshape(-1)
                batch = make_batch(
                    x_train,
                    current_train,
                    float(config["train"]["delta_t"]),
                    dtype,
                    x_left_value=boundary_left,
                    x_right_value=boundary_right,
                    x_label=x,
                    current_label=current_labels_full,
                    current_x_derivative=current_train_x,
                )
                return True
            return False

        if rar_enabled and bool(rar_cfg.get("at_interval_start", False)) and interval > 0:
            apply_rar("interval_start")
        adam = tf.keras.optimizers.Adam(learning_rate=float(opt_cfg.get("lr", 1.0e-3)))
        if hasattr(adam, "build"):
            adam.build(model.trainable_variables)
        if (
            resuming_interval
            and resume_optimizer_kind == "adam"
            and (checkpoint_dir / "adam_state.index").exists()
        ):
            tf.train.Checkpoint(model=model, teacher=teacher, optimizer=adam).restore(
                str(checkpoint_dir / "adam_state")
            ).expect_partial()
        adam_threshold = get_loss_threshold(phase_cfg.get("adam", {}))
        adam_epochs = int(phase_cfg.get("adam_epochs", 0))
        configured_rar_steps = rar_cfg.get("update_adam_steps") if rar_enabled else None
        if configured_rar_steps is not None:
            if not isinstance(configured_rar_steps, list) or not configured_rar_steps:
                raise ValueError("rar.update_adam_steps must be a non-empty list")
            rar_steps = {int(value) for value in configured_rar_steps}
            if len(rar_steps) != len(configured_rar_steps) or min(rar_steps) <= 0 or max(rar_steps) > adam_epochs:
                raise ValueError("rar.update_adam_steps must contain unique steps within the Adam phase")
            rar_every = 0
        else:
            rar_steps = set()
            rar_every = int(rar_cfg.get("update_every_adam", 0)) if rar_enabled else 0
        gradient_microbatch_size = int(interval_gradient_cfg.get("microbatch_size", 0))
        for step in range(resume_adam_step, adam_epochs):
            optimizer_step += 1
            if bool(interval_gradient_cfg.get("enabled", False)) and gradient_microbatch_size > 0:
                terms, grads = adam_gradients_with_microbatch(
                    model, problem.name, batch, interval_enhancement_cfg, gradient_microbatch_size
                )
                loss = terms["loss"]
            else:
                with tf.GradientTape() as tape:
                    terms = compute_loss_terms(model, problem.name, batch, interval_enhancement_cfg)
                    loss = terms["loss"]
                grads = tape.gradient(loss, model.trainable_variables)
            adam.apply_gradients(zip(grads, model.trainable_variables))
            loss_value = float(loss.numpy())
            sse_n_value = float(terms["sse_n"].numpy())
            sse_b_value = float(terms["sse_b"].numpy())
            sse_g_value = float(terms["sse_g"].numpy())
            sse_g_loss_value = float(terms["sse_g_loss"].numpy())
            record = {
                "interval": interval,
                "phase": "adam",
                "step": step + 1,
                "optimizer_step": optimizer_step,
                "loss": loss_value,
                "sse_n": sse_n_value,
                "sse_n_stage_raw": float(terms["sse_n_stage_raw"].numpy()),
                "sse_n_final_raw": float(terms["sse_n_final_raw"].numpy()),
                "final_residual_weight": float(terms["final_residual_weight"].numpy()),
                "sse_b": sse_b_value,
                "sse_g": sse_g_value,
                "sse_g_loss": sse_g_loss_value,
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
                        sse_g=sse_g_value,
                        sse_g_loss=sse_g_loss_value,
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
                        sse_g=sse_g_value,
                        sse_g_loss=sse_g_loss_value,
                        extra_parts=[
                            f"optimizer_step={optimizer_step}",
                            f"loss_threshold={adam_threshold:.12e}",
                        ],
                    )
                )
                break
            append_history(record)
            if (step + 1) in rar_steps or (rar_every > 0 and (step + 1) % rar_every == 0):
                apply_rar(f"adam_step_{step + 1}")
            if checkpoint_every_adam > 0 and (step + 1) % checkpoint_every_adam == 0:
                save_runtime_state(interval, step + 1, adam, current_train, current_train_x)
            if memory_soft_limit_mb is not None and process_peak_memory_mb() >= float(memory_soft_limit_mb):
                save_runtime_state(interval, step + 1, adam, current_train, current_train_x)
                raise MemoryError(
                    f"memory soft limit reached: {process_peak_memory_mb():.1f} MB >= {float(memory_soft_limit_mb):.1f} MB"
                )
        lbfgs_cfg = phase_cfg.get("lbfgs", {})
        if bool(lbfgs_cfg.get("enabled", False)):
            lbfgs_status_path = checkpoint_dir / f"interval_{interval:02d}_lbfgs_status.json"
            lbfgs_restarted = False
            if lbfgs_status_path.exists():
                previous_status = json.loads(lbfgs_status_path.read_text(encoding="utf-8"))
                lbfgs_restarted = previous_status.get("status") == "running"
            save_json({"status": "running", "lbfgs_restarted": lbfgs_restarted}, lbfgs_status_path)
            if rar_enabled and bool(rar_cfg.get("before_lbfgs", False)):
                apply_rar("before_lbfgs")
            lbfgs_enhancement_cfg = enhancement_for_lbfgs(interval_enhancement_cfg, interval)
            lbfgs_gradient_cfg = normalize_feature_config(lbfgs_enhancement_cfg.get("gradient", {}))
            lbfgs_batch = batch
            lbfgs_gradient_sample_points = int(x_train.shape[0])
            lbfgs_gradient_alpha = 0.0
            if bool(lbfgs_gradient_cfg.get("enabled", False)):
                lbfgs_gradient_alpha = float(lbfgs_gradient_cfg.get("alpha", 0.0))
                lbfgs_sample_ratio = float(lbfgs_gradient_cfg.get("lbfgs_sample_ratio", 1.0))
                lbfgs_batch, lbfgs_gradient_sample_points = add_fixed_gradient_subset(
                    batch,
                    x_train,
                    current_train,
                    dtype,
                    sample_ratio=lbfgs_sample_ratio,
                    seed=int(config.get("experiment", {}).get("seed", 1234)) + 104729 + interval,
                )
            lbfgs_iteration_base = optimizer_step

            def lbfgs_iteration_checkpoint(record: dict) -> None:
                iteration = int(record["iteration"])
                memory_limit_reached = memory_soft_limit_mb is not None and process_peak_memory_mb() >= float(
                    memory_soft_limit_mb
                )
                if (checkpoint_every_lbfgs > 0 and iteration % checkpoint_every_lbfgs == 0) or memory_limit_reached:
                    save_runtime_state(interval, adam_epochs, None, current_train, current_train_x)
                if memory_limit_reached:
                    raise MemoryError(
                        f"memory soft limit reached during L-BFGS-B: {process_peak_memory_mb():.1f} MB "
                        f">= {float(memory_soft_limit_mb):.1f} MB"
                    )

            result = minimize_lbfgsb(
                model.trainable_variables,
                lambda: compute_loss(model, problem.name, lbfgs_batch, lbfgs_enhancement_cfg),
                maxiter=int(lbfgs_cfg.get("max_iter", 0)),
                maxfun=int(lbfgs_cfg.get("max_eval", lbfgs_cfg.get("max_iter", 0))),
                ftol=float(lbfgs_cfg.get("ftol", np.finfo(float).eps)),
                gtol=float(lbfgs_cfg.get("gtol", 1.0e-5)),
                loss_threshold=get_loss_threshold(lbfgs_cfg),
                log_every=lbfgs_log_every,
                progress_metrics_fn=lambda current_model=model, current_problem=problem.name, current_batch=lbfgs_batch: build_progress_metrics(
                    current_model, current_problem, current_batch, lbfgs_enhancement_cfg
                ),
                history_recorder=lambda record, current_interval=interval, base=lbfgs_iteration_base: append_history(
                    {
                        "interval": current_interval,
                        "optimizer_step": base + int(record["iteration"]),
                        "record_type": "trace",
                        **record,
                    }
                ),
                iteration_callback=lbfgs_iteration_checkpoint,
                maxcor=int(lbfgs_cfg.get("maxcor", 50)),
            )
            optimizer_step += int(result["nit"])
            append_history(
                {
                    "interval": interval,
                    "phase": "lbfgsb",
                    "record_type": "summary",
                    "optimizer_step": optimizer_step,
                    "gradient_sample_points": lbfgs_gradient_sample_points,
                    "gradient_alpha": lbfgs_gradient_alpha,
                    "lbfgs_restarted": lbfgs_restarted,
                    **result,
                }
            )
            save_json({"status": "completed", "lbfgs_restarted": lbfgs_restarted}, lbfgs_status_path)
            lbfgs_terms = build_progress_metrics(model, problem.name, lbfgs_batch, lbfgs_enhancement_cfg)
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
                    sse_g=lbfgs_terms["sse_g"],
                    sse_g_loss=lbfgs_terms["sse_g_loss"],
                    extra_parts=[
                        f"success={result['success']}",
                        f"nfev={int(result['nfev'])}",
                        f"grad_inf_norm={float(result['grad_inf_norm']):.12e}",
                        f"stopped_by_loss_threshold={result['stopped_by_loss_threshold']}",
                        f"gradient_sample_points={lbfgs_gradient_sample_points}",
                        f"gradient_alpha={lbfgs_gradient_alpha:.12e}",
                    ],
                )
            )
        current_full = model.next_solution(tf.constant(x, dtype=dtype)).numpy().reshape(-1)
        current_labels_full = current_full.copy()
        predictions.append(current_full.copy())
        model.save_weights(str(checkpoint_dir / f"interval_{interval:02d}_end.weights.h5"))
        resume_adam_step = 0
        if interval + 1 < int(config["train"]["interval_count"]):
            save_runtime_state(interval + 1, 0, None, current_train, current_train_x)
        gc.collect()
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
        "propagated_relative_l2_error": relative_l2_error(prediction[1:], reference[1:]),
        "max_step_relative_l2_error": float(max(errors)),
        "endpoint_relative_l2_error": float(errors[-1]),
        "step_error_auc": float(np.trapz(errors[1:], time_grid[1:])),
        "max_absolute_error": max_absolute_error(prediction, reference),
        "step_relative_errors": errors,
        "time_grid": time_grid.tolist(),
        "rar_elapsed_seconds": rar_elapsed_seconds,
        "wall_clock_seconds": time.monotonic() - training_started_at,
        "peak_memory_mb": process_peak_memory_mb(),
    }
    save_array(prediction, output_dir / "prediction.npy")
    save_array(reference, output_dir / "reference.npy")
    save_array(x.reshape(-1), output_dir / "x_grid.npy")
    save_json({"format": "jsonl", "path": history_path.name}, output_dir / "train_history.json")
    save_json(metrics, output_dir / "eval_metrics.json")
    save_json(
        {
            "initial_training_indices": initial_active_indices.tolist(),
            "final_training_x": x_train.reshape(-1).astype(float).tolist(),
            "rar_events": rar_events,
            "enhancement": enhancement_cfg,
        },
        output_dir / "train_metadata.json",
    )
    model.save_weights(str(output_dir / "model.weights.h5"))
    if runtime_state_path.exists():
        runtime_state_path.unlink()
    save_json({"completed": True}, completed_path)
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
    metrics_path = output_dir / "eval_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics.update({
        "relative_l2_error": relative_l2_error(prediction, reference),
        "propagated_relative_l2_error": relative_l2_error(prediction[1:], reference[1:]),
        "max_step_relative_l2_error": float(max(errors)),
        "endpoint_relative_l2_error": float(errors[-1]),
        "step_error_auc": float(np.trapz(errors[1:], time_grid[1:])),
        "max_absolute_error": max_absolute_error(prediction, reference),
        "step_relative_errors": errors,
        "time_grid": time_grid.tolist(),
    })
    save_json(metrics, metrics_path)
    print(metrics)
    return metrics


def main() -> None:
    train(load_yaml(parse_args().config))


if __name__ == "__main__":
    main()
