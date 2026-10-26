from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path

import tensorflow as tf
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
COMMON_ROOT = REPO_ROOT / "code" / "common_tf"
if str(COMMON_ROOT) not in sys.path:
    sys.path.insert(0, str(COMMON_ROOT))

from src.experiments.run_enhanced_sr_train import (
    compute_weighted_residual_sse,
    enhancement_for_interval,
)


CONFIG_DIR = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "configs"
ARCHIVE_CONFIG_DIR = CONFIG_DIR / "archive" / "original-direction-2026-10"


def load_config(name: str) -> dict:
    path = CONFIG_DIR / name
    if not path.exists():
        path = ARCHIVE_CONFIG_DIR / name
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def without_experiment(config: dict) -> dict:
    result = deepcopy(config)
    result.pop("experiment")
    return result


class PropagationLossTest(unittest.TestCase):
    def test_weight_one_is_legacy_sum(self) -> None:
        residual = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
        weighted, stage, final = compute_weighted_residual_sse(residual, 1.0)
        self.assertEqual(float(weighted.numpy()), 91.0)
        self.assertEqual(float(stage.numpy()), 46.0)
        self.assertEqual(float(final.numpy()), 45.0)

    def test_weighted_loss_preserves_configured_scale(self) -> None:
        residual = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
        weighted, _, _ = compute_weighted_residual_sse(residual, 2.0)
        self.assertAlmostEqual(float(weighted.numpy()), 102.0, places=6)

    def test_invalid_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_weighted_residual_sse(tf.ones((2, 3)), 0.0)

    def test_gradient_interval_gate(self) -> None:
        config = {"gradient": {"enabled": True, "enabled_intervals": [0, 1, 2]}}
        self.assertTrue(enhancement_for_interval(config, 2)["gradient"]["enabled"])
        self.assertFalse(enhancement_for_interval(config, 3)["gradient"]["enabled"])


class PropagationConfigTest(unittest.TestCase):
    def test_final_rar_changes_only_score_mode(self) -> None:
        original = without_experiment(load_config("burgers_q50_seed42_n250_rar_replace.yaml"))
        final = without_experiment(load_config("burgers_q50_seed42_n250_rar_final_replace.yaml"))
        self.assertEqual(original["enhancement"]["rar"].pop("score_mode"), "all_rms")
        self.assertEqual(final["enhancement"]["rar"].pop("score_mode"), "final")
        self.assertEqual(final, original)

    def test_p_screens_differ_only_by_weight(self) -> None:
        p2 = without_experiment(load_config("validation/burgers_q50_seed42_n250_p2_screen_t06.yaml"))
        p5 = without_experiment(load_config("validation/burgers_q50_seed42_n250_p5_screen_t06.yaml"))
        self.assertEqual(p2["enhancement"]["residual_loss"].pop("final_residual_weight"), 2.0)
        self.assertEqual(p5["enhancement"]["residual_loss"].pop("final_residual_weight"), 5.0)
        self.assertEqual(p2, p5)
        self.assertEqual(p2["train"]["interval_count"], 5)

    def test_full_p_configs_keep_eight_intervals(self) -> None:
        for weight in (2, 5):
            config = load_config(f"burgers_q50_seed42_n250_p{weight}.yaml")
            self.assertEqual(config["train"]["interval_count"], 8)
            self.assertEqual(config["enhancement"]["residual_loss"]["final_residual_weight"], float(weight))

    def test_pr_pg_and_pgr_factor_switches(self) -> None:
        for weight in (2, 5):
            p = load_config(f"burgers_q50_seed42_n250_p{weight}.yaml")
            pr = load_config(f"burgers_q50_seed42_n250_p{weight}_rar_final.yaml")
            pg = load_config(f"burgers_q50_seed42_n250_p{weight}_gradient_early.yaml")
            pgr = load_config(f"burgers_q50_seed42_n250_p{weight}_gradient_early_rar_final.yaml")
            self.assertFalse(p["enhancement"]["gradient"]["enabled"])
            self.assertFalse(p["enhancement"]["rar"]["enabled"])
            self.assertTrue(pr["enhancement"]["rar"]["enabled"])
            self.assertEqual(pr["enhancement"]["rar"]["score_mode"], "final")
            self.assertEqual(pg["enhancement"]["gradient"]["enabled_intervals"], [0, 1, 2])
            self.assertFalse(pg["enhancement"]["rar"]["enabled"])
            self.assertTrue(pgr["enhancement"]["rar"]["enabled"])
            self.assertEqual(pgr["enhancement"]["gradient"]["enabled_intervals"], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
