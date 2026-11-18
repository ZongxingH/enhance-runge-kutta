"""Audit frozen interval rules and paired formal effects from saved results."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[4]
OUTPUTS = REPO / "code/enhance_sr_pinn_rk/outputs"
PAIRED = OUTPUTS / "validation/reproducibility/formal_summary/paired_results.csv"
DEST = OUTPUTS / "validation/reproducibility/paper_audit"
PANELS = {
    "development": (42, 3407, 10086, 7, 2024),
    "confirmation": (101, 1009, 5003, 12007, 65537),
}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval_rule_rows() -> list[dict]:
    rows = []
    for panel, seeds in PANELS.items():
        for seed in seeds:
            directory = (
                OUTPUTS / f"burgers_q50_seed{seed}_n250_unified_baseline"
                if panel == "development"
                else OUTPUTS / "formal_gradient" / f"burgers_q50_seed{seed}_n250_formal_baseline"
            )
            x = np.load(directory / "x_grid.npy").reshape(-1)
            prediction = np.load(directory / "prediction.npy")
            if prediction.shape[0] != 9 or prediction.shape[1] != x.size:
                raise ValueError(f"Unexpected baseline shape: {directory}")
            spacing = float(np.median(np.diff(x)))
            gradients = [
                float(np.max(np.abs(np.gradient(state, x, edge_order=2))))
                for state in prediction[:-1]
            ]
            dimensionless = [
                spacing * gradient / float(np.max(np.abs(state)))
                for gradient, state in zip(gradients, prediction[:-1])
            ]
            absolute_interval = next((index for index, value in enumerate(gradients) if value >= 50), None)
            dimensionless_interval = next((index for index, value in enumerate(dimensionless) if value >= 0.40), None)
            rows.append({
                "panel": panel,
                "seed": seed,
                "absolute_rule_interval": absolute_interval,
                "dimensionless_rule_interval": dimensionless_interval,
                "same_interval": absolute_interval == dimensionless_interval,
                "input_max_abs_ux_interval_2": gradients[2],
                "input_max_abs_ux_interval_3": gradients[3],
                "input_c_interval_2": dimensionless[2],
                "input_c_interval_3": dimensionless[3],
                "baseline_directory": str(directory.relative_to(REPO)),
            })
    return rows


def summarize(values: list[float], rng: np.random.Generator) -> dict:
    sample = np.asarray(values, dtype=np.float64)
    means = rng.choice(sample, size=(20000, sample.size), replace=True).mean(axis=1)
    improved = int(np.count_nonzero(sample > 0))
    nonzero = int(np.count_nonzero(sample))
    tail = min(improved, nonzero - improved)
    sign_p = min(1.0, 2.0 * sum(math.comb(nonzero, index) for index in range(tail + 1)) / 2**nonzero)
    return {
        "n": int(sample.size),
        "improved_count": improved,
        "mean_pct": float(sample.mean()),
        "median_pct": float(np.median(sample)),
        "min_pct": float(sample.min()),
        "max_pct": float(sample.max()),
        "mean_ci_95_low_pct": float(np.quantile(means, 0.025)),
        "mean_ci_95_high_pct": float(np.quantile(means, 0.975)),
        "two_sided_sign_p": sign_p,
    }


def formal_rows() -> tuple[list[dict], list[dict]]:
    with PAIRED.open(newline="", encoding="utf-8") as handle:
        paired = list(csv.DictReader(handle))
    groups = defaultdict(list)
    by_seed = {}
    for row in paired:
        key = (row["equation"], row["arm"])
        groups[key].append(row)
        seed_key = (row["equation"], int(row["seed"]), row["arm"])
        if seed_key in by_seed:
            raise ValueError(f"Duplicate formal row: {seed_key}")
        by_seed[seed_key] = row

    rng = np.random.default_rng(20261118)
    summaries = []
    for (equation, arm), rows in sorted(groups.items()):
        for measure in ("auc_improvement_pct", "endpoint_improvement_pct"):
            stats = summarize([float(row[measure]) for row in rows], rng)
            summaries.append({"equation": equation, "arm": arm, "measure": measure, **stats})

    key_comparisons = []
    for seed in PANELS["confirmation"]:
        key = by_seed[("Burgers 0.01/pi", seed, "key")]
        extra = by_seed[("Burgers 0.01/pi", seed, "extra_adam")]
        key_comparisons.append({
            "seed": seed,
            "key_auc": float(key["arm_auc"]),
            "extra_adam_auc": float(extra["arm_auc"]),
            "key_vs_extra_adam_auc_pct": 100 * (1 - float(key["arm_auc"]) / float(extra["arm_auc"])),
            "key_endpoint": float(key["arm_endpoint"]),
            "extra_adam_endpoint": float(extra["arm_endpoint"]),
            "key_vs_extra_adam_endpoint_pct": 100 * (1 - float(key["arm_endpoint"]) / float(extra["arm_endpoint"])),
            "key_hours": float(key["branch_hours"]),
            "extra_adam_hours": float(extra["branch_hours"]),
        })
    for measure in ("key_vs_extra_adam_auc_pct", "key_vs_extra_adam_endpoint_pct"):
        stats = summarize([row[measure] for row in key_comparisons], rng)
        summaries.append({"equation": "Burgers 0.01/pi", "arm": "key_vs_extra_adam", "measure": measure, **stats})
    return summaries, key_comparisons


def main() -> None:
    rules = interval_rule_rows()
    effects, comparisons = formal_rows()
    DEST.mkdir(parents=True, exist_ok=True)
    write_csv(DEST / "rule_comparison.csv", rules)
    write_csv(DEST / "formal_effect_summary.csv", effects)
    write_csv(DEST / "key_vs_extra_adam.csv", comparisons)
    report = {
        "absolute_and_dimensionless_rules_agree": all(row["same_interval"] for row in rules),
        "agreement_count": sum(row["same_interval"] for row in rules),
        "rule_case_count": len(rules),
        "formal_pair_count": sum(item["n"] for item in effects if item["measure"] == "auc_improvement_pct"),
        "bootstrap_resamples": 20000,
        "bootstrap_seed": 20261118,
        "formal_effect_source": str(PAIRED.relative_to(REPO)),
    }
    (DEST / "audit_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rules)} rule cases, {report['formal_pair_count']} formal pairs -> {DEST}")


if __name__ == "__main__":
    main()
