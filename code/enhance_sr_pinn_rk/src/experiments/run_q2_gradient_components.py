"""Run the frozen P1-3 gradient-component ablation on nominal Burgers."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
SEEDS = (101, 1009, 5003, 12007, 65537)
OUTPUT = ROOT / "code/enhance_sr_pinn_rk/outputs/formal_q2/gradient_components"
BRANCH = ROOT / "code/enhance_sr_pinn_rk/src/experiments/run_gradient_chain_validation.py"
BASE = ROOT / "code/enhance_sr_pinn_rk/outputs/formal_gradient"
TARGETS = {"stage_residuals": 51.0 / 50.0, "final_residual": 51.0}
TIME_BUDGET_SECONDS = 80 * 3600


def source(seed: int) -> Path:
    return BASE / f"burgers_q50_seed{seed}_n250_formal_baseline"


def old_result(seed: int, kind: str) -> Path:
    if kind == "all_residuals":
        return ROOT / f"code/enhance_sr_pinn_rk/outputs/validation/timing/seed{seed}/key/gradient_prevent/result.json"
    return ROOT / f"code/enhance_sr_pinn_rk/outputs/validation/time_matched/seed{seed}/adam8000/baseline/result.json"


def check_result(path: Path, seed: int, target: str) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    expected_arm = "baseline" if target == "a_time" else "gradient_prevent"
    expected_adam = 8000 if target == "a_time" else 1000
    expected_scale = TARGETS.get(target, 1.0)
    checks = (
        Path(result["source_dir"]).resolve() == source(seed).resolve(),
        result["arm"] == expected_arm,
        result["start_interval"] == 3,
        result["interval_count"] == 5,
        result["gradient_weight"] == 1.0e-3,
        result["gradient_epsilon"] == 1.0e-3,
        result["microbatch_size"] == 25,
        result["adam_epochs"] == 1000,
        result.get("start_interval_adam_epochs", expected_adam) == expected_adam,
        result["lbfgs_max_iter"] == 350,
        result["apply_to_lbfgs"] is False,
        result["checkpoint_match_max_abs"] <= 1.0e-6,
        len(result["intervals"]) == 5,
        result.get("gradient_target", "all_residuals") == ("all_residuals" if target == "a_time" else target),
        np.isclose(result.get("component_scale", 1.0), expected_scale),
    )
    if not all(checks):
        raise ValueError(f"Result differs from the frozen P1-3 protocol: {path}")
    return result


def validate_existing() -> None:
    for seed in SEEDS:
        if not (source(seed) / "checkpoints/completed.json").exists():
            raise FileNotFoundError(f"Nominal baseline is incomplete: {source(seed)}")
        for kind in ("all_residuals", "a_time"):
            check_result(old_result(seed, kind), seed, kind)


def calibrate() -> dict:
    import tensorflow as tf

    sys.path.insert(0, str(ROOT / "code/common_tf"))
    from src.data.problems import problem_from_config
    from src.experiments.run_enhanced_sr_train import (
        compute_finite_difference_residual_gradient_stack, make_batch,
    )
    from src.utils.io import load_yaml
    from run_gradient_chain_validation import build_model, teacher_values

    development = ROOT / "code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_baseline"
    config = load_yaml(development / "config.resolved.json")
    model = build_model(config, problem_from_config(config),
                        development / "checkpoints/interval_02_end.weights.h5")
    x = np.load(development / "x_grid.npy").reshape(-1)
    metadata = json.loads((development / "train_metadata.json").read_text(encoding="utf-8"))
    training_x = x[np.asarray(metadata["initial_training_indices"], dtype=np.int64)]
    values, _ = teacher_values(model, x)
    labels, derivatives = teacher_values(model, training_x)
    batch = make_batch(
        training_x[:25].reshape(-1, 1), labels[:25], 0.1,
        str(config["model"]["dtype"]), x_left_value=-1.0, x_right_value=1.0,
        x_label=x, current_label=values, current_x_derivative=derivatives[:25],
    )
    gradient = compute_finite_difference_residual_gradient_stack(model, batch, 1.0e-3).numpy()
    if gradient.shape != (25, 51) or not np.isfinite(gradient).all():
        raise ValueError("Development-checkpoint gradient stack is invalid")
    full = float(np.square(gradient).sum())
    stage = float(np.square(gradient[:, :-1]).sum())
    final = float(np.square(gradient[:, -1:]).sum())
    if not np.isclose(stage + final, full, rtol=1.0e-6, atol=1.0e-5):
        raise ValueError("Stage and endpoint gradient components do not reconstruct the full loss")
    calibration = {
        "development_seed": 42, "checkpoint_interval": 2, "sample_points": 25,
        "residual_components": 51, "stage_components": 50, "final_components": 1,
        "scales": {"all_residuals": 1.0, **TARGETS},
        "raw_gradient_sse": {"all_residuals": full, "stage_residuals": stage, "final_residual": final},
        "scaled_gradient_sse": {"all_residuals": full,
                                "stage_residuals": stage * TARGETS["stage_residuals"],
                                "final_residual": final * TARGETS["final_residual"]},
    }
    path = OUTPUT / "calibration.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        for key in ("development_seed", "checkpoint_interval", "sample_points", "residual_components", "stage_components", "final_components", "scales"):
            if previous[key] != calibration[key]:
                raise ValueError(f"Frozen calibration differs: {path}")
    else:
        path.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"Development loss-scale check: {path.relative_to(ROOT)}", flush=True)
    tf.keras.backend.clear_session()
    return calibration


def check_protocol() -> None:
    files = (Path(__file__).resolve(), BRANCH,
             ROOT / "code/common_tf/src/experiments/run_enhanced_sr_train.py",
             ROOT / "code/common_tf/src/data/problems.py")
    fingerprint = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    path = OUTPUT / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != fingerprint:
        raise ValueError(f"P1-3 code changed after the first run: {path}")
    if not path.exists():
        path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")


def run_branch(seed: int, target: str, scale: float) -> None:
    path = OUTPUT / f"seed{seed}" / target / "gradient_prevent" / "result.json"
    if path.exists():
        check_result(path, seed, target)
        print(f"seed {seed} {target}: complete, reused", flush=True)
        return
    command = [sys.executable, "-u", str(BRANCH), "--run-dir", str(source(seed)),
               "--arm", "gradient_prevent", "--start-interval", "3", "--interval-count", "5",
               "--gradient-weight", "0.001", "--gradient-epsilon", "0.001",
               "--microbatch-size", "25", "--gradient-target", target,
               "--component-scale", str(scale), "--output-dir", str(path.parent.parent)]
    print(f"seed {seed} {target}: running", flush=True)
    env = os.environ.copy()
    env.pop("SSLKEYLOGFILE", None)
    completed = subprocess.run(command, cwd=ROOT, env=env)
    if completed.returncode:
        raise RuntimeError(f"seed {seed} {target} failed with exit {completed.returncode}")
    check_result(path, seed, target)


def check_time_budget() -> None:
    completed = []
    for seed in SEEDS:
        for target in TARGETS:
            path = OUTPUT / f"seed{seed}" / target / "gradient_prevent/result.json"
            if path.exists():
                result = check_result(path, seed, target)
                completed.append({"seed": seed, "target": target, "elapsed_seconds": result["elapsed_seconds"]})
    elapsed = sum(item["elapsed_seconds"] for item in completed)
    if elapsed >= TIME_BUDGET_SECONDS:
        path = OUTPUT / "budget_stop.json"
        path.write_text(json.dumps({"budget_seconds": TIME_BUDGET_SECONDS,
                                    "completed_new_branches": completed}, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"P1-3 new-branch time budget reached ({elapsed / 3600:.1f} h); see {path}")


def summarize() -> None:
    rows = []
    for seed in SEEDS:
        baseline = source(seed)
        prediction = np.load(baseline / "prediction.npy")
        reference = np.load(baseline / "reference.npy")
        errors = np.linalg.norm(prediction[4:] - reference[4:], axis=1) / np.linalg.norm(reference[4:], axis=1)
        row = {"seed": seed, "baseline_endpoint_relative_l2": float(errors[-1]),
               "baseline_common_window_auc": float(np.trapz(errors, dx=0.1))}
        for kind in ("all_residuals", "stage_residuals", "final_residual", "a_time"):
            path = old_result(seed, kind) if kind in ("all_residuals", "a_time") else OUTPUT / f"seed{seed}" / kind / "gradient_prevent/result.json"
            result = check_result(path, seed, kind)
            branch_errors = np.asarray([record["metrics"]["all"] for record in result["intervals"]])
            row[kind] = {"endpoint_relative_l2": float(branch_errors[-1]),
                         "common_window_auc": float(np.trapz(branch_errors, dx=0.1)),
                         "elapsed_seconds": result["elapsed_seconds"],
                         "peak_memory_mb": result["peak_memory_mb"],
                         "source_result": str(path.relative_to(ROOT))}
        rows.append(row)
    path = OUTPUT / "summary.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"P1-3 complete: {path.relative_to(ROOT)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Validate existing runs and calibrate without training")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate_existing()
        calibrate()
        check_protocol()
        if args.check_only:
            print("P1-3 preflight passed; no training started", flush=True)
            return
        for seed in SEEDS:
            for target, scale in TARGETS.items():
                check_protocol()
                check_time_budget()
                run_branch(seed, target, scale)
        summarize()


if __name__ == "__main__":
    main()
