from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat


REPO_ROOT = Path(__file__).resolve().parents[3]
COMMON_ROOT = REPO_ROOT / "code" / "common_tf"
if str(COMMON_ROOT) not in sys.path:
    sys.path.insert(0, str(COMMON_ROOT))

from src.data.problems import problem_from_config


REFERENCE_SCRIPT = COMMON_ROOT / "data" / "references" / "build_burgers_parameter_references.py"
spec = importlib.util.spec_from_file_location("burgers_parameter_reference", REFERENCE_SCRIPT)
reference_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_module)
INTERVAL_SCRIPT = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "src" / "diagnostics" / "select_burgers_parameter_interval.py"
interval_spec = importlib.util.spec_from_file_location("select_burgers_parameter_interval", INTERVAL_SCRIPT)
interval_module = importlib.util.module_from_spec(interval_spec)
interval_spec.loader.exec_module(interval_module)


class BurgersParameterReferenceTest(unittest.TestCase):
    def test_configured_viscosity_changes_problem_without_changing_legacy_default(self) -> None:
        legacy = problem_from_config({"equation": {"name": "viscous_burgers_1d"}})
        changed = problem_from_config({"equation": {"name": "viscous_burgers_1d", "viscosity": 0.005 / np.pi}})
        self.assertAlmostEqual(legacy.viscosity, 0.01 / np.pi)
        self.assertAlmostEqual(changed.viscosity, 0.005 / np.pi)
        with self.assertRaises(ValueError):
            problem_from_config({"equation": {"name": "viscous_burgers_1d", "viscosity": -1}})

    def test_unseen_initial_amplitude_changes_only_initial_condition(self) -> None:
        problem = problem_from_config({"equation": {"name": "viscous_burgers_1d", "initial_amplitude": 0.8}})
        x = np.array([-0.5, 0.0, 0.5])
        np.testing.assert_allclose(problem.initial_condition(x), [0.8, 0.0, -0.8])
        self.assertAlmostEqual(problem.viscosity, 0.01 / np.pi)
        with self.assertRaises(ValueError):
            problem_from_config({"equation": {"name": "viscous_burgers_1d", "initial_amplitude": -0.8}})

    def test_reference_matches_published_benchmark_at_legacy_viscosity(self) -> None:
        benchmark = loadmat(reference_module.BENCHMARK)
        x = benchmark["x"].reshape(-1)
        result = reference_module.solve(0.01 / np.pi, 1024, 1.0e-4, x, np.array([0.1, 0.5, 0.9]))
        for index, benchmark_index in enumerate((10, 50, 90)):
            expected = benchmark["usol"][:, benchmark_index]
            relative_error = np.linalg.norm(result[:, index] - expected) / np.linalg.norm(expected)
            self.assertLess(relative_error, 1.0e-5)
            self.assertLess(abs(result[0, index]), 1.0e-8)
            self.assertLess(abs(result[-1, index]), 1.0e-8)

    def test_frozen_dimensionless_rule_selects_existing_burgers_key_interval(self) -> None:
        outputs = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "outputs" / "formal_gradient"
        for seed in (101, 1009, 5003, 12007, 65537):
            run_dir = outputs / f"burgers_q50_seed{seed}_n250_formal_baseline"
            decision = interval_module.select_interval(run_dir)
            self.assertEqual(decision["selected_interval"], 3)
            self.assertLess(decision["indicators"][2], decision["threshold"])


if __name__ == "__main__":
    unittest.main()
