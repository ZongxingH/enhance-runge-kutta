"""n250 基线多 seed 副本的配置校验。

补 seed 的目的是量化基线的 seed 方差，因此除 seed 外不允许有任何差异，
否则 seed 效应会与配置差异混在一起，统计结论不成立。
"""

from __future__ import annotations

import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_CONFIG = REPO_ROOT / "code" / "sr_pinn_rk" / "configs" / "burgers_q50_seed42_n250.yaml"
NEW_SEEDS = (7, 2024, 3407, 10086)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def flatten(value: object, prefix: str = "") -> dict:
    flat: dict = {}
    if isinstance(value, dict):
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    else:
        flat[prefix] = value
    return flat


class N250SeedStudyDesignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = load_yaml(BASELINE_CONFIG)
        cls.variants = {
            seed: load_yaml(REPO_ROOT / "code" / "sr_pinn_rk" / "configs" / f"burgers_q50_seed{seed}_n250.yaml")
            for seed in NEW_SEEDS
        }

    def test_only_the_seed_and_identity_fields_change(self) -> None:
        """除 seed / name / output_dir 外，其余字段必须与 A250 逐字段一致。"""
        allowed = {"experiment.seed", "experiment.name", "experiment.output_dir", "model.seed"}
        base_flat = flatten(self.baseline)
        for seed, config in self.variants.items():
            with self.subTest(seed=seed):
                variant_flat = flatten(config)
                self.assertEqual(set(base_flat), set(variant_flat))
                for key in base_flat:
                    if key in allowed:
                        continue
                    self.assertEqual(
                        variant_flat[key],
                        base_flat[key],
                        f"{key} 与 A250 不一致（seed={seed}），会污染 seed 方差的度量",
                    )

    def test_seed_is_applied_consistently(self) -> None:
        """experiment.seed 与 model.seed 必须同步，否则网络初始化与点集抽样不配对。"""
        for seed, config in self.variants.items():
            with self.subTest(seed=seed):
                self.assertEqual(config["experiment"]["seed"], seed)
                self.assertEqual(config["model"]["seed"], seed)

    def test_budget_matches_the_reproduction_baseline(self) -> None:
        """必须保持 n250、q=50、8 区间与 A250 的优化预算。"""
        for seed, config in self.variants.items():
            with self.subTest(seed=seed):
                self.assertEqual(config["train"]["n_spatial_points"], 250)
                self.assertEqual(config["train"]["interval_count"], 8)
                self.assertEqual(config["train"]["start_time"], 0.1)
                self.assertEqual(config["model"]["rk_stages"], 50)
                self.assertEqual(config["model"]["out_dim"], 51)
                for phase in ("initial_interval", "later_intervals"):
                    self.assertEqual(
                        config["optimizer"][phase]["adam_epochs"],
                        self.baseline["optimizer"][phase]["adam_epochs"],
                    )
                    for key in ("enabled", "max_iter", "max_eval", "ftol", "gtol"):
                        self.assertEqual(
                            config["optimizer"][phase]["lbfgs"][key],
                            self.baseline["optimizer"][phase]["lbfgs"][key],
                        )

    def test_output_dirs_are_unique_and_unused(self) -> None:
        """不得覆盖 A250 或已完成的 n200 结果。"""
        seen: set[str] = set()
        for seed, config in self.variants.items():
            output_dir = config["experiment"]["output_dir"]
            with self.subTest(seed=seed):
                self.assertNotIn(output_dir, seen)
                seen.add(output_dir)
                self.assertFalse(
                    (REPO_ROOT / output_dir).exists(),
                    f"{output_dir} 已存在，不得覆盖",
                )

    def test_point_sets_are_independent_across_the_new_seeds(self) -> None:
        """新 seed 的训练点集应彼此不同，才能提供独立的方差估计。"""
        import numpy as np

        sets = {
            seed: np.sort(np.random.RandomState(seed).choice(256, 250, replace=False))
            for seed in NEW_SEEDS
        }
        for seed, points in sets.items():
            with self.subTest(seed=seed):
                self.assertEqual(points.shape[0], 250)
                for other_seed, other_points in sets.items():
                    if other_seed <= seed:
                        continue
                    overlap = len(set(points.tolist()) & set(other_points.tolist()))
                    # 250/256 抽样下任意两 seed 天然会高度重合，但不应完全相同
                    self.assertLess(overlap, 250, f"seed {seed} 与 {other_seed} 点集完全相同")


if __name__ == "__main__":
    unittest.main()
