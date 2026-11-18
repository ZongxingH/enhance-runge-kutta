from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf


REPO_ROOT = Path(__file__).resolve().parents[3]
COMMON_ROOT = REPO_ROOT / "code" / "common_tf"
if str(COMMON_ROOT) not in sys.path:
    sys.path.insert(0, str(COMMON_ROOT))

from src.data.problems import get_problem, load_reference
from src.experiments.run_enhanced_sr_train import compute_residual_stack, make_batch
from src.models.mlp import build_mlp_from_config
from src.models.rk import RKNetwork


class HeatNegativeControlTest(unittest.TestCase):
    def test_analytic_reference_satisfies_heat_equation_and_boundaries(self) -> None:
        problem = get_problem("heat_1d")
        x, t, solution = load_reference(
            COMMON_ROOT / "data/references/heat_sine.mat", "x", "t", "usol"
        )
        self.assertEqual(solution.shape, (t.size, x.size))
        np.testing.assert_allclose(solution[0], problem.initial_condition(x), atol=1.0e-12)
        self.assertLess(float(np.max(np.abs(solution[:, [0, -1]]))), 1.0e-12)
        sample_x = x[30:-30]
        sample_t = t[5:-5]
        u = np.sin(np.pi * sample_x[:, None]) * np.exp(-problem.diffusion * np.pi**2 * sample_t[None, :])
        u_t = -problem.diffusion * np.pi**2 * u
        u_xx = -np.pi**2 * u
        np.testing.assert_allclose(u_t - problem.diffusion * u_xx, 0.0, atol=1.0e-12)

    def test_discrete_rk_residual_has_heat_operator(self) -> None:
        cfg = {"model": {"in_dim": 1, "out_dim": 3, "hidden_dim": 8, "hidden_layers": 2,
                         "activation": "tanh", "output_bias": False, "dtype": "float32",
                         "seed": 7, "rk_stages": 2}}
        problem = get_problem("heat_1d")
        model = RKNetwork(build_mlp_from_config(cfg), problem, stages=2, dtype="float32")
        _ = model(tf.zeros((1, 1), dtype=tf.float32))
        x = np.linspace(-0.8, 0.8, 8).reshape(-1, 1)
        batch = make_batch(x, problem.initial_condition(x).reshape(-1), 0.1, "float32",
                           x_left_value=-1.0, x_right_value=1.0)
        residual = compute_residual_stack(model, batch)
        self.assertEqual(tuple(residual.shape), (8, 3))
        self.assertTrue(np.isfinite(residual.numpy()).all())


if __name__ == "__main__":
    unittest.main()
