from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "src" / "experiments"
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from compare_interval_initial_condition import perturb_model_parameters, phase_correction_shift, resolve_output_dir, source_values, zero_crossing


class PhaseCorrectionTest(unittest.TestCase):
    def test_shift_aligns_teacher_zero_crossing(self) -> None:
        x = np.linspace(-1.0, 1.0, 257)
        displacement = 0.0125
        reference = np.tanh(-20.0 * x)
        teacher = np.tanh(-20.0 * (x - displacement))

        shift = phase_correction_shift(x, teacher, reference)
        corrected = np.tanh(-20.0 * ((x + shift) - displacement))

        self.assertAlmostEqual(shift, displacement, places=5)
        self.assertAlmostEqual(zero_crossing(x, corrected), zero_crossing(x, reference), places=5)

    def test_missing_zero_crossing_is_rejected(self) -> None:
        x = np.linspace(-1.0, 1.0, 17)
        with self.assertRaises(ValueError):
            phase_correction_shift(x, np.ones_like(x), x)

    def test_output_root_appends_run_and_interval(self) -> None:
        root = Path("/tmp/initial-condition-results").resolve()
        seed42 = Path("/tmp/burgers_q50_seed42_n250_unified_baseline")
        seed7 = Path("/tmp/burgers_q50_seed7_n250_unified_baseline")

        output42 = resolve_output_dir(root, seed42, 4)
        output7 = resolve_output_dir(root, seed7, 4)

        self.assertEqual(
            output42,
            root / "burgers_q50_seed42_n250_unified_baseline" / "interval_04",
        )
        self.assertEqual(
            output7,
            root / "burgers_q50_seed7_n250_unified_baseline" / "interval_04",
        )
        self.assertNotEqual(output42, output7)

    def test_phase_perturbation_preserves_boundary_values(self) -> None:
        import tensorflow as tf

        class Teacher:
            dtype = tf.float32

            @staticmethod
            def next_solution(x):
                return tf.square(x)

        points = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
        values, _ = source_values(
            "phase_perturbed", points, Teacher(), None, phase_shift=0.1
        )
        self.assertAlmostEqual(float(values[0]), 1.0, places=6)
        self.assertAlmostEqual(float(values[-1]), 1.0, places=6)

    def test_parameter_perturbation_has_requested_relative_norm(self) -> None:
        import tensorflow as tf

        model = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(3)])
        before = model.get_weights()
        base_norm = np.sqrt(sum(np.sum(np.square(value)) for value in before))
        perturb_model_parameters(model, 1.0e-3, 17)
        after = model.get_weights()
        delta_norm = np.sqrt(
            sum(np.sum(np.square(new - old)) for new, old in zip(after, before))
        )
        self.assertAlmostEqual(float(delta_norm / base_norm), 1.0e-3, places=6)


if __name__ == "__main__":
    unittest.main()
