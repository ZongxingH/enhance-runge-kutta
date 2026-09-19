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

from src.experiments.run_enhanced_sr_train import select_diverse_candidates


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class Fixed250DesignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config_dir = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "configs"
        cls.baseline = load_yaml(REPO_ROOT / "code" / "sr_pinn_rk" / "configs" / "burgers_q50_seed42_n250.yaml")
        cls.configs = {
            "B": load_yaml(config_dir / "burgers_q50_seed42_n250_gradient_final.yaml"),
            "R": load_yaml(config_dir / "burgers_q50_seed42_n250_random_replace.yaml"),
            "C": load_yaml(config_dir / "burgers_q50_seed42_n250_rar_replace.yaml"),
            "C50": load_yaml(config_dir / "burgers_q50_seed42_n250_rar_replace50.yaml"),
            "C800": load_yaml(config_dir / "burgers_q50_seed42_n250_rar_replace_500_800.yaml"),
            "D": load_yaml(config_dir / "burgers_q50_seed42_n250_gfinal_rar_replace.yaml"),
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


if __name__ == "__main__":
    unittest.main()
