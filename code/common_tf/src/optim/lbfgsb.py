"""SciPy L-BFGS-B bridge for TensorFlow models."""

from __future__ import annotations

from datetime import datetime
from typing import Callable

import numpy as np
import tensorflow as tf
from scipy.optimize import minimize


def _pack(variables: list[tf.Variable]) -> np.ndarray:
    return np.concatenate([tf.reshape(v, [-1]).numpy() for v in variables]).astype(np.float64)


def _unpack(values: np.ndarray, variables: list[tf.Variable]) -> None:
    offset = 0
    for variable in variables:
        size = int(np.prod(variable.shape))
        value = tf.convert_to_tensor(values[offset : offset + size], dtype=variable.dtype)
        variable.assign(tf.reshape(value, variable.shape))
        offset += size


def _format_log_line(
    *,
    timestamp: str,
    phase: str,
    interval: int | None,
    iteration_label: str,
    iteration_value: int,
    loss: float,
    sse_n: float | None = None,
    sse_b: float | None = None,
    sse_g: float | None = None,
    sse_g_loss: float | None = None,
    grad_inf_norm: float | None = None,
) -> str:
    parts = [
        timestamp,
        f"phase={phase}",
    ]
    if interval is not None:
        parts.append(f"interval={interval}")
    parts.append(f"{iteration_label}={iteration_value}")
    parts.append(f"loss={loss:.12e}")
    if sse_n is not None:
        parts.append(f"sse_n={sse_n:.12e}")
    if sse_b is not None:
        parts.append(f"sse_b={sse_b:.12e}")
    if sse_g is not None:
        parts.append(f"sse_g={sse_g:.12e}")
    if sse_g_loss is not None:
        parts.append(f"sse_g_loss={sse_g_loss:.12e}")
    if grad_inf_norm is not None:
        parts.append(f"grad_inf_norm={grad_inf_norm:.12e}")
    return ", ".join(parts)


def minimize_lbfgsb(
    variables: list[tf.Variable],
    loss_fn: Callable[[], tf.Tensor],
    maxiter: int,
    maxfun: int | None = None,
    ftol: float | None = None,
    gtol: float | None = None,
    loss_threshold: float | None = None,
    log_every: int | None = None,
    progress_metrics_fn: Callable[[], dict[str, float]] | None = None,
    history_recorder: Callable[[dict[str, float | int | str | bool]], None] | None = None,
    iteration_callback: Callable[[dict[str, float | int | str | bool]], None] | None = None,
    maxcor: int = 50,
) -> dict:
    """Run SciPy L-BFGS-B over TensorFlow variables."""

    state = {"nit": 0, "stop_requested": False}

    def objective(values: np.ndarray) -> tuple[float, np.ndarray]:
        _unpack(values, variables)
        with tf.GradientTape() as tape:
            loss = loss_fn()
        grads = tape.gradient(loss, variables)
        grad_values = np.concatenate([tf.reshape(g, [-1]).numpy() for g in grads]).astype(np.float64)
        return float(loss.numpy()), grad_values

    def callback(values: np.ndarray) -> None:
        state["nit"] += 1
        loss, grad = objective(values)
        record = {
            "phase": "lbfgsb",
            "iteration": state["nit"],
            "log_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "loss": loss,
            "grad_inf_norm": float(np.max(np.abs(grad))),
        }
        if progress_metrics_fn is not None:
            record.update(progress_metrics_fn())
        if history_recorder is not None:
            history_recorder(record)
        if iteration_callback is not None:
            iteration_callback(record)
        if log_every and state["nit"] % int(log_every) == 0:
            print(
                _format_log_line(
                    timestamp=record["log_time"],
                    phase="lbfgsb",
                    interval=int(record["interval"]) if "interval" in record else None,
                    iteration_label="iteration",
                    iteration_value=state["nit"],
                    loss=float(record["loss"]),
                    sse_n=float(record["sse_n"]) if "sse_n" in record else None,
                    sse_b=float(record["sse_b"]) if "sse_b" in record else None,
                    sse_g=float(record["sse_g"]) if "sse_g" in record else None,
                    sse_g_loss=float(record["sse_g_loss"]) if "sse_g_loss" in record else None,
                    grad_inf_norm=float(record["grad_inf_norm"]),
                )
            )
        if loss_threshold is not None and loss <= float(loss_threshold):
            state["stop_requested"] = True
            raise StopIteration

    x0 = _pack(variables)
    result = minimize(
        fun=objective,
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={
            "maxiter": int(maxiter),
            "maxfun": int(maxfun or maxiter),
            "maxcor": int(maxcor),
            "maxls": 50,
            "ftol": float(np.finfo(float).eps if ftol is None else ftol),
            "gtol": float(1.0e-5 if gtol is None else gtol),
        },
    )
    if state["stop_requested"]:
        current_values = _pack(variables)
        final_loss, final_grad = objective(current_values)
        success = True
        message = f"Stopped early because loss <= {float(loss_threshold)}."
        nfev = state["nit"]
        nit = state["nit"]
    else:
        _unpack(result.x, variables)
        final_loss = float(result.fun)
        final_grad = result.jac
        success = bool(result.success)
        message = str(result.message)
        nfev = int(result.nfev)
        nit = int(result.nit)
    return {
        "success": success,
        "message": message,
        "loss": final_loss,
        "nit": nit,
        "nfev": nfev,
        "grad_inf_norm": float(np.max(np.abs(final_grad))),
        "stopped_by_loss_threshold": bool(state["stop_requested"]),
    }
