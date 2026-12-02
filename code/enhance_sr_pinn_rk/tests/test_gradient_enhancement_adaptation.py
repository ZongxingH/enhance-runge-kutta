from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf


REPO_ROOT = Path(__file__).resolve().parents[3]
COMMON_ROOT = REPO_ROOT / "code" / "common_tf"
EXPERIMENT_ROOT = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "src" / "experiments"
for path in (COMMON_ROOT, EXPERIMENT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_gradient_chain_validation import gradient_enabled_for_arm, gradient_enhancement
from run_gradient_chain_validation import evaluate_interval
from src.data.problems import get_problem
from src.experiments.run_enhanced_sr_train import (
    adam_gradients_with_microbatch,
    compute_finite_difference_residual_gradient_stack,
    compute_loss_terms,
    compute_residual_and_gradient_stacks,
    make_batch,
    problem_boundary_values,
)
from src.models.mlp import build_mlp_from_config
from src.models.rk import RKNetwork


class GradientEnhancementAdaptationTest(unittest.TestCase):
    def test_allen_cahn_metrics_do_not_use_burgers_shock_regions(self) -> None:
        x = np.linspace(-1.0, 1.0, 9)
        reference = np.cos(np.pi * x)
        metrics = evaluate_interval(reference + 0.01, reference, x, "allen_cahn_1d")
        self.assertIn("max_spatial_gradient", metrics)
        self.assertNotIn("shock", metrics)
        self.assertNotIn("shock_shift", metrics)

    def test_allen_cahn_uses_problem_domain_for_periodic_boundary(self) -> None:
        problem = get_problem("allen_cahn_1d")
        self.assertEqual(problem_boundary_values(problem), (-1.0, 1.0))

    def setUp(self) -> None:
        tf.keras.backend.clear_session()
        tf.random.set_seed(123)
        config = {
            "model": {
                "in_dim": 1,
                "out_dim": 3,
                "hidden_dim": 8,
                "hidden_layers": 2,
                "activation": "tanh",
                "output_bias": False,
                "dtype": "float64",
                "seed": 123,
                "rk_stages": 2,
            }
        }
        network = build_mlp_from_config(config)
        self.model = RKNetwork(network, get_problem("viscous_burgers_1d"), stages=2, dtype="float64")
        x = np.linspace(-0.6, 0.6, 6, dtype=np.float64).reshape(-1, 1)
        current = np.sin(x.reshape(-1))
        current_x = np.cos(x.reshape(-1))
        self.batch = make_batch(
            x,
            current,
            0.1,
            "float64",
            x_left_value=-1.0,
            x_right_value=1.0,
            x_label=x,
            current_label=current,
            current_x_derivative=current_x,
        )
        _ = self.model(tf.constant(x[:1], dtype=tf.float64))
        self.enhancement = gradient_enhancement(
            enabled=True,
            weight=1.0e-3,
            epsilon=1.0e-4,
            microbatch_size=2,
            apply_to_lbfgs=False,
        )

    def test_finite_difference_matches_autodiff_for_all_components(self) -> None:
        _, autodiff = compute_residual_and_gradient_stacks(self.model, self.batch)
        finite_difference = compute_finite_difference_residual_gradient_stack(
            self.model, self.batch, epsilon=1.0e-4
        )
        self.assertEqual(tuple(finite_difference.shape), (6, 3))
        np.testing.assert_allclose(
            finite_difference.numpy(), autodiff.numpy(), rtol=3.0e-3, atol=3.0e-4
        )

    def test_teacher_derivative_is_subtracted_from_every_component(self) -> None:
        _, with_teacher = compute_residual_and_gradient_stacks(self.model, self.batch)
        without_derivative = dict(self.batch)
        without_derivative.pop("u_start_x")
        _, without_teacher = compute_residual_and_gradient_stacks(self.model, without_derivative)
        expected = np.broadcast_to(self.batch["u_start_x"].numpy(), with_teacher.shape)
        np.testing.assert_allclose(
            (without_teacher - with_teacher).numpy(), expected, rtol=1.0e-8, atol=1.0e-8
        )

    def test_microbatch_matches_full_batch_loss_and_parameter_gradients(self) -> None:
        terms_micro, gradients_micro = adam_gradients_with_microbatch(
            self.model,
            "viscous_burgers_1d",
            self.batch,
            self.enhancement,
            microbatch_size=2,
        )
        with tf.GradientTape() as tape:
            terms_full = compute_loss_terms(
                self.model, "viscous_burgers_1d", self.batch, self.enhancement
            )
        gradients_full = tape.gradient(terms_full["loss"], self.model.trainable_variables)
        self.assertAlmostEqual(float(terms_micro["loss"].numpy()), float(terms_full["loss"].numpy()), places=8)
        self.assertAlmostEqual(float(terms_micro["sse_g"].numpy()), float(terms_full["sse_g"].numpy()), places=8)
        for micro, full in zip(gradients_micro, gradients_full):
            np.testing.assert_allclose(micro.numpy(), full.numpy(), rtol=1.0e-8, atol=1.0e-8)

    def test_component_targets_match_full_batch_and_microbatch(self) -> None:
        full = compute_loss_terms(self.model, "viscous_burgers_1d", self.batch, self.enhancement)
        component_risks = {}
        for target, scale in (("stage_residuals", 1.5), ("final_residual", 3.0)):
            enhancement = gradient_enhancement(
                enabled=True, weight=1.0e-3, epsilon=1.0e-4,
                microbatch_size=2, apply_to_lbfgs=False,
                target=target, component_scale=scale,
            )
            micro, micro_grads = adam_gradients_with_microbatch(
                self.model, "viscous_burgers_1d", self.batch, enhancement, 2
            )
            with tf.GradientTape() as tape:
                whole = compute_loss_terms(self.model, "viscous_burgers_1d", self.batch, enhancement)
            whole_grads = tape.gradient(whole["loss"], self.model.trainable_variables)
            self.assertAlmostEqual(float(micro["sse_g"].numpy()), float(whole["sse_g"].numpy()), places=8)
            component_risks[target] = float(whole["sse_g"].numpy()) / scale
            for left, right in zip(micro_grads, whole_grads):
                np.testing.assert_allclose(left.numpy(), right.numpy(), rtol=1.0e-8, atol=1.0e-8)
        self.assertAlmostEqual(
            component_risks["stage_residuals"] + component_risks["final_residual"],
            float(full["sse_g"].numpy()), places=8,
        )

    def test_zero_weight_recovers_base_loss(self) -> None:
        disabled = gradient_enhancement(
            enabled=False,
            weight=1.0e-3,
            epsilon=1.0e-4,
            microbatch_size=2,
            apply_to_lbfgs=False,
        )
        zero_weight = gradient_enhancement(
            enabled=True,
            weight=0.0,
            epsilon=1.0e-4,
            microbatch_size=2,
            apply_to_lbfgs=False,
        )
        base = compute_loss_terms(self.model, "viscous_burgers_1d", self.batch, disabled)
        recovered = compute_loss_terms(self.model, "viscous_burgers_1d", self.batch, zero_weight)
        self.assertEqual(float(base["loss"].numpy()), float(recovered["loss"].numpy()))

    def test_chain_arm_schedule(self) -> None:
        self.assertFalse(gradient_enabled_for_arm("baseline", 3, 3))
        self.assertFalse(gradient_enabled_for_arm("baseline", 4, 3))
        self.assertTrue(gradient_enabled_for_arm("gradient_prevent", 3, 3))
        self.assertFalse(gradient_enabled_for_arm("gradient_prevent", 4, 3))
        self.assertTrue(gradient_enabled_for_arm("gradient_continuous", 3, 3))
        self.assertTrue(gradient_enabled_for_arm("gradient_continuous", 4, 3))


if __name__ == "__main__":
    unittest.main()
