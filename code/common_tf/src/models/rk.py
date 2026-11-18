"""Runge-Kutta model helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from src.data.problems import Problem
from src.models.mlp import MLP


@dataclass(frozen=True)
class RKTableau:
    a: tf.Tensor
    b: tf.Tensor
    c: tf.Tensor
    a_unified: tf.Tensor


def _barycentric_weight_logs(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    signs = np.ones(nodes.shape[0], dtype=np.float64)
    logs = np.zeros(nodes.shape[0], dtype=np.float64)
    for j in range(nodes.shape[0]):
        diffs = nodes[j] - np.delete(nodes, j)
        signs[j] = np.prod(np.sign(diffs))
        logs[j] = -np.sum(np.log(np.abs(diffs)))
    return signs, logs


def _lagrange_basis(points: np.ndarray, nodes: np.ndarray, signs: np.ndarray, logs: np.ndarray) -> np.ndarray:
    basis = np.zeros((points.shape[0], nodes.shape[0]), dtype=np.float64)
    for i, point in enumerate(points):
        diffs = point - nodes
        exact = np.argmin(np.abs(diffs))
        if abs(diffs[exact]) < 1.0e-14:
            basis[i, exact] = 1.0
            continue
        log_terms = logs - np.log(np.abs(diffs))
        max_log = np.max(log_terms)
        scaled = signs * np.sign(diffs) * np.exp(log_terms - max_log)
        basis[i, :] = scaled / np.sum(scaled)
    return basis


def gauss_legendre_tableau(stages: int, dtype: str = "float32") -> RKTableau:
    nodes, weights = np.polynomial.legendre.leggauss(stages)
    c = 0.5 * (nodes + 1.0)
    b = 0.5 * weights
    quad_nodes, quad_weights = np.polynomial.legendre.leggauss(stages)
    signs, logs = _barycentric_weight_logs(c)
    a = np.zeros((stages, stages), dtype=np.float64)
    for i, c_i in enumerate(c):
        points = 0.5 * c_i * (quad_nodes + 1.0)
        weights_i = 0.5 * c_i * quad_weights
        a[i, :] = weights_i @ _lagrange_basis(points, c, signs, logs)
    unified = np.zeros((stages + 1, stages + 1), dtype=np.float64)
    unified[:stages, :stages] = a
    unified[stages, :stages] = b
    return RKTableau(
        a=tf.constant(a, dtype=dtype),
        b=tf.constant(b, dtype=dtype),
        c=tf.constant(c, dtype=dtype),
        a_unified=tf.constant(unified, dtype=dtype),
    )


class RKNetwork(tf.keras.Model):
    """Network wrapper for discrete-time PINN-RK and SR-PINN-RK."""

    def __init__(self, network: MLP, problem: Problem, stages: int, dtype: str = "float32") -> None:
        super().__init__(dtype=dtype)
        self.network = network
        self.problem = problem
        self.stages = stages
        self.tableau = gauss_legendre_tableau(stages, dtype=dtype)

    def call(self, x, training: bool = False):
        return self.network(tf.convert_to_tensor(x, dtype=self.dtype), training=training)

    def all_outputs(self, x):
        raw = self(x, training=True)
        return [raw[:, i : i + 1] for i in range(self.stages + 1)]

    def all_output_derivatives(self, x):
        x = tf.convert_to_tensor(x, dtype=self.dtype)
        with tf.GradientTape() as tape:
            tape.watch(x)
            raw = self(x, training=True)
        derivatives = tf.squeeze(tape.batch_jacobian(raw, x), axis=-1)
        return [derivatives[:, i : i + 1] for i in range(self.stages + 1)]

    def next_solution(self, x):
        return self(x, training=False)[:, self.stages : self.stages + 1]

    def _operator_for_outputs(self, x, outputs: list[tf.Tensor]) -> list[tf.Tensor]:
        values = []
        for index in range(len(outputs)):
            with tf.GradientTape(persistent=True) as tape2:
                tape2.watch(x)
                with tf.GradientTape() as tape1:
                    tape1.watch(x)
                    u = self(x, training=True)[:, index : index + 1]
                u_x = tape1.gradient(u, x)
            u_xx = tape2.gradient(u_x, x)
            del tape2
            if self.problem.name == "viscous_burgers_1d":
                values.append(u * u_x - float(self.problem.viscosity) * u_xx)
            elif self.problem.name == "allen_cahn_1d":
                values.append(
                    -float(self.problem.diffusion) * u_xx
                    + float(self.problem.reaction_coefficient) * (u**3)
                    - float(self.problem.reaction_coefficient) * u
                )
            elif self.problem.name == "heat_1d":
                values.append(-float(self.problem.diffusion) * u_xx)
            else:
                raise ValueError(f"Unsupported problem: {self.problem.name}")
        return values

    def unified_state_estimates(self, x, dt) -> list[tf.Tensor]:
        x = tf.convert_to_tensor(x, dtype=self.dtype)
        dt = tf.convert_to_tensor(dt, dtype=self.dtype)
        outputs = self.all_outputs(x)
        operators = self._operator_for_outputs(x, outputs)
        estimates = []
        for i, output in enumerate(outputs):
            coupled = tf.zeros_like(output)
            for j, operator in enumerate(operators):
                coupled = coupled + self.tableau.a_unified[i, j] * operator
            estimates.append(output + dt * coupled)
        return estimates
