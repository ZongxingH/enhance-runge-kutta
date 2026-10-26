from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
COMMON_ROOT = REPO_ROOT / "code" / "common_tf"
if str(COMMON_ROOT) not in sys.path:
    sys.path.insert(0, str(COMMON_ROOT))

from src.experiments.run_enhanced_sr_train import (
    max_gradient_protected_pair,
    mirror_pair_indices,
    select_diverse_candidates,
    select_diverse_mirror_pairs,
)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class Fixed250DesignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config_dir = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "configs"
        archive_dir = config_dir / "archive" / "original-direction-2026-10"
        cls.baseline = load_yaml(REPO_ROOT / "code" / "sr_pinn_rk" / "configs" / "burgers_q50_seed42_n250.yaml")
        cls.configs = {
            "B": load_yaml(archive_dir / "burgers_q50_seed42_n250_gradient_final.yaml"),
            "R": load_yaml(archive_dir / "burgers_q50_seed42_n250_random_replace.yaml"),
            "C": load_yaml(archive_dir / "burgers_q50_seed42_n250_rar_replace.yaml"),
            "C50": load_yaml(archive_dir / "burgers_q50_seed42_n250_rar_replace50.yaml"),
            "C800": load_yaml(archive_dir / "burgers_q50_seed42_n250_rar_replace_500_800.yaml"),
            "D": load_yaml(archive_dir / "burgers_q50_seed42_n250_gfinal_rar_replace.yaml"),
        }

    def test_all_groups_keep_paper_baseline_budget_and_model(self) -> None:
        for name, config in self.configs.items():
            with self.subTest(group=name):
                self.assertEqual(config["train"], self.baseline["train"])
                self.assertEqual(config["model"], self.baseline["model"])
                self.assertEqual(config["optimizer"]["lr"], self.baseline["optimizer"]["lr"])
                for phase in ("initial_interval", "later_intervals"):
                    self.assertEqual(config["optimizer"][phase]["adam_epochs"], self.baseline["optimizer"][phase]["adam_epochs"])
                    for key in ("enabled", "max_iter", "max_eval", "ftol", "gtol"):
                        self.assertEqual(
                            config["optimizer"][phase]["lbfgs"][key],
                            self.baseline["optimizer"][phase]["lbfgs"][key],
                        )

    def test_ablation_switches_are_independent(self) -> None:
        self.assertTrue(self.configs["B"]["enhancement"]["gradient"]["enabled"])
        self.assertFalse(self.configs["B"]["enhancement"]["rar"]["enabled"])
        self.assertFalse(self.configs["C"]["enhancement"]["gradient"]["enabled"])
        self.assertTrue(self.configs["C"]["enhancement"]["rar"]["enabled"])
        self.assertEqual(self.configs["D"]["enhancement"]["gradient"], self.configs["B"]["enhancement"]["gradient"])
        self.assertEqual(self.configs["D"]["enhancement"]["rar"], self.configs["C"]["enhancement"]["rar"])

    def test_replace_groups_keep_exact_250_budget(self) -> None:
        for name in ("R", "C", "C50", "C800", "D"):
            rar = self.configs[name]["enhancement"]["rar"]
            with self.subTest(group=name):
                self.assertEqual(rar["strategy"], "replace")
                self.assertEqual(rar["max_points"], 250)
                self.assertTrue(rar["reset_each_interval"])
                self.assertGreater(rar["candidate_chunk_size"], 0)

    def test_replace50_group_changes_only_replacement_quantity(self) -> None:
        original = deepcopy(self.configs["C"])
        replace50 = deepcopy(self.configs["C50"])
        original.pop("experiment")
        replace50.pop("experiment")
        self.assertEqual(original["enhancement"]["rar"].pop("add_points"), 10)
        self.assertEqual(replace50["enhancement"]["rar"].pop("add_points"), 25)
        self.assertEqual(replace50, original)

    def test_500_800_group_changes_only_the_second_rar_time(self) -> None:
        original = deepcopy(self.configs["C"])
        scheduled = deepcopy(self.configs["C800"])
        original.pop("experiment")
        scheduled.pop("experiment")
        original_rar = original["enhancement"]["rar"]
        scheduled_rar = scheduled["enhancement"]["rar"]
        self.assertEqual(original_rar.pop("update_every_adam"), 500)
        self.assertEqual(scheduled_rar.pop("update_adam_steps"), [500, 800])
        self.assertEqual(scheduled_rar.pop("candidate_seed_aliases"), {"adam_step_800": "adam_step_1000"})
        self.assertEqual(scheduled, original)

    def test_diversity_never_falls_back_to_near_duplicates(self) -> None:
        candidates = np.array([[0.50], [0.50001], [0.70]])
        scores = np.array([3.0, 2.0, 1.0])
        selected = select_diverse_candidates(candidates, scores, 3, np.array([[0.0], [1.0]]), 0.1)
        self.assertEqual(selected.tolist(), [0, 2])

    def test_standard_gradient_enhancement_matches_unified_baseline(self) -> None:
        config_dir = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "configs"
        enhanced = load_yaml(config_dir / "burgers_q50_seed42_n250_unified_gradient_enhanced.yaml")
        baseline = load_yaml(
            REPO_ROOT
            / "code"
            / "enhance_sr_pinn_rk"
            / "configs"
            / "burgers_q50_seed42_n250_unified_baseline.yaml"
        )
        self.assertEqual(enhanced["train"], baseline["train"])
        self.assertEqual(enhanced["model"], baseline["model"])
        self.assertEqual(enhanced["optimizer"], baseline["optimizer"])
        self.assertFalse(enhanced["enhancement"]["rar"]["enabled"])
        gradient = enhanced["enhancement"]["gradient"]
        self.assertTrue(gradient["enabled"])
        self.assertEqual(gradient["enabled_intervals"], [3])
        self.assertEqual(gradient["target"], "all_residuals")
        self.assertEqual(gradient["weighting"], "none")
        self.assertEqual(gradient["normalize"], "none")
        self.assertEqual(gradient["weight"], 0.001)
        self.assertFalse(gradient["apply_to_lbfgs"])

    def test_mirror_pair_detection_preserves_unmatched_initial_points(self) -> None:
        values = np.array([[-1.0], [-0.5], [-0.2], [0.2], [0.5], [0.8], [1.0]])
        pairs, unmatched = mirror_pair_indices(values)
        paired_values = [{float(values[a, 0]), float(values[b, 0])} for a, b in pairs]
        self.assertIn({-1.0, 1.0}, paired_values)
        self.assertIn({-0.5, 0.5}, paired_values)
        self.assertIn({-0.2, 0.2}, paired_values)
        self.assertEqual([float(values[index, 0]) for index in unmatched], [0.8])

    def test_mirror_selection_returns_complete_pairs(self) -> None:
        candidates = np.array([[-0.8], [-0.4], [-0.2], [0.2], [0.4], [0.8]])
        scores = np.array([1.0, 2.0, 5.0, 4.0, 3.0, 0.5])
        selected = select_diverse_mirror_pairs(candidates, scores, 4, 0.1)
        values = candidates[selected].reshape(-1)
        self.assertEqual(len(values), 4)
        self.assertEqual(sorted(np.round(values, 12)), sorted(np.round(-values, 12)))

    def test_mirror_selection_rejects_odd_point_count(self) -> None:
        with self.assertRaises(ValueError):
            select_diverse_mirror_pairs(np.array([[-0.5], [0.5]]), np.ones(2), 1, 0.0)

    def test_protected_pair_tracks_steepest_complete_pair(self) -> None:
        x = np.array([[-0.9], [-0.4], [-0.1], [0.1], [0.4], [0.9]])
        labels = np.tanh(20.0 * (x.reshape(-1) - 0.35)) + np.tanh(20.0 * (x.reshape(-1) + 0.35))
        pair = max_gradient_protected_pair(x, labels)
        self.assertIsNotNone(pair)
        protected = sorted(abs(float(x[index, 0])) for index in pair)
        self.assertEqual(protected, [0.4, 0.4])


class PairedRarScreenConfigTest(unittest.TestCase):
    def test_screen_configs_keep_original_random_point_budgets(self) -> None:
        config_dir = (
            REPO_ROOT
            / "code"
            / "enhance_sr_pinn_rk"
            / "configs"
            / "archive"
            / "original-direction-2026-10"
        )
        cases = (
            ("paired_rar_screen_burgers_seed42.yaml", 250, [14, 10], "odd"),
            ("paired_rar_screen_allen_cahn_seed31415.yaml", 200, [12, 8], "even"),
        )
        for filename, total, replacements, parity in cases:
            with self.subTest(config=filename):
                config = load_yaml(config_dir / filename)
                rar = config["enhancement"]["rar"]
                self.assertEqual(rar["max_points"], total)
                self.assertEqual(config["screen"]["replacement_points"], replacements)
                self.assertTrue(all(value % 2 == 0 for value in replacements))
                self.assertTrue(rar["mirror_candidate_pool"])
                self.assertTrue(rar["protect_max_gradient_pair"])
                self.assertEqual(config["symmetry"]["parity"], parity)

    def test_full_burgers_paired_rar_keeps_formal_budget(self) -> None:
        config_dir = (
            REPO_ROOT
            / "code"
            / "enhance_sr_pinn_rk"
            / "configs"
            / "archive"
            / "original-direction-2026-10"
        )
        paired = load_yaml(config_dir / "burgers_q50_seed42_n250_unified_paired_rar.yaml")
        baseline = load_yaml(
            REPO_ROOT
            / "code"
            / "enhance_sr_pinn_rk"
            / "configs"
            / "burgers_q50_seed42_n250_unified_baseline.yaml"
        )
        self.assertEqual(paired["train"], baseline["train"])
        self.assertEqual(paired["model"], baseline["model"])
        self.assertEqual(paired["optimizer"], baseline["optimizer"])
        rar = paired["enhancement"]["rar"]
        self.assertTrue(rar["mirror_candidate_pool"])
        self.assertTrue(rar["mirror_pairs"])
        self.assertTrue(rar["protect_max_gradient_pair"])
        self.assertEqual(rar["add_points_by_trigger"], {"adam_step_300": 14})
        self.assertEqual(rar["add_points"], 10)
        self.assertEqual(rar["max_points"], 250)


class FormalGradientPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_dir = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "configs" / "formal_gradient"
        cls.seeds = (101, 1009, 5003, 12007, 65537)

    def test_formal_panel_has_paired_baseline_and_gradient_configs(self) -> None:
        baseline_template = load_yaml(
            REPO_ROOT
            / "code"
            / "enhance_sr_pinn_rk"
            / "configs"
            / "burgers_q50_seed42_n250_unified_baseline.yaml"
        )
        for seed in self.seeds:
            baseline = load_yaml(self.config_dir / f"burgers_q50_seed{seed}_n250_formal_baseline.yaml")
            gradient = load_yaml(self.config_dir / f"burgers_q50_seed{seed}_n250_formal_gradient.yaml")
            with self.subTest(seed=seed):
                self.assertEqual(baseline["experiment"]["seed"], seed)
                self.assertEqual(baseline["model"]["seed"], seed)
                self.assertEqual(gradient["experiment"]["seed"], seed)
                self.assertEqual(gradient["model"]["seed"], seed)
                self.assertEqual(baseline["train"], baseline_template["train"])
                self.assertEqual(baseline["model"], {**baseline_template["model"], "seed": seed})
                self.assertEqual(baseline["optimizer"], baseline_template["optimizer"])
                self.assertFalse(baseline["enhancement"]["gradient"]["enabled"])
                self.assertFalse(baseline["enhancement"]["rar"]["enabled"])
                self.assertTrue(gradient["enhancement"]["gradient"]["enabled"])
                self.assertEqual(gradient["enhancement"]["gradient"]["enabled_intervals"], [3])
                self.assertFalse(gradient["enhancement"]["rar"]["enabled"])

                baseline_without_identity = deepcopy(baseline)
                gradient_without_identity = deepcopy(gradient)
                baseline_without_identity.pop("experiment")
                gradient_without_identity.pop("experiment")
                baseline_without_identity["model"].pop("seed")
                gradient_without_identity["model"].pop("seed")
                self.assertEqual(
                    baseline_without_identity["train"], gradient_without_identity["train"]
                )
                self.assertEqual(
                    baseline_without_identity["model"], gradient_without_identity["model"]
                )
                self.assertEqual(
                    baseline_without_identity["optimizer"], gradient_without_identity["optimizer"]
                )


class FormalRarPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.formal_gradient_dir = (
            REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "configs" / "formal_gradient"
        )
        cls.config_dir = (
            REPO_ROOT
            / "code"
            / "enhance_sr_pinn_rk"
            / "configs"
            / "archive"
            / "original-direction-2026-10"
            / "formal_rar"
        )
        cls.seeds = (101, 1009, 5003, 12007, 65537)

    def test_formal_random_and_residual_replace_configs(self) -> None:
        for seed in self.seeds:
            baseline = load_yaml(
                self.formal_gradient_dir / f"burgers_q50_seed{seed}_n250_formal_baseline.yaml"
            )
            random = load_yaml(
                self.config_dir / f"burgers_q50_seed{seed}_n250_formal_random_replace.yaml"
            )
            residual = load_yaml(
                self.config_dir / f"burgers_q50_seed{seed}_n250_formal_residual_replace.yaml"
            )
            with self.subTest(seed=seed):
                for config in (random, residual):
                    self.assertEqual(config["experiment"]["seed"], seed)
                    self.assertEqual(config["model"], baseline["model"])
                    self.assertEqual(config["train"], baseline["train"])
                    self.assertEqual(config["optimizer"], baseline["optimizer"])
                    self.assertFalse(config["enhancement"]["gradient"]["enabled"])
                    rar = config["enhancement"]["rar"]
                    self.assertEqual(rar["strategy"], "replace")
                    self.assertEqual(rar["update_adam_steps"], [300, 600])
                    self.assertEqual(rar["add_points_by_trigger"], {"adam_step_300": 15})
                    self.assertEqual(rar["add_points"], 10)
                    self.assertEqual(rar["max_points"], 250)
                    self.assertTrue(rar["reset_each_interval"])

                self.assertEqual(random["enhancement"]["rar"]["selection"], "random")
                self.assertEqual(random["enhancement"]["rar"]["removal"], "random")
                self.assertEqual(residual["enhancement"]["rar"]["selection"], "residual")
                self.assertEqual(residual["enhancement"]["rar"]["removal"], "low_residual")

                random_rar = deepcopy(random["enhancement"]["rar"])
                residual_rar = deepcopy(residual["enhancement"]["rar"])
                random_rar.pop("selection")
                random_rar.pop("removal")
                residual_rar.pop("selection")
                residual_rar.pop("removal")
                self.assertEqual(random_rar, residual_rar)

if __name__ == "__main__":
    unittest.main()
