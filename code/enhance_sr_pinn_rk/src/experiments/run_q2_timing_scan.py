"""Run the frozen P1-4 single-interval timing scan on development seeds."""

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
import yaml


ROOT = Path(__file__).resolve().parents[4]
SEEDS = (42, 3407, 2024)
INTERVALS = tuple(range(8))
BASE = ROOT / "code/enhance_sr_pinn_rk/outputs"
SCAN = ROOT / "code/enhance_sr_pinn_rk/outputs/validation/q2_timing_scan"
BRANCH = ROOT / "code/enhance_sr_pinn_rk/src/experiments/run_gradient_chain_validation.py"
TRAIN = ROOT / "code/enhance_sr_pinn_rk/src/experiments/run_train.py"
SELECT = ROOT / "code/enhance_sr_pinn_rk/src/diagnostics/select_burgers_parameter_interval.py"


def baseline(seed: int) -> Path:
    return BASE / f"burgers_q50_seed{seed}_n250_unified_baseline"


def run(command: list[str]) -> None:
    env = os.environ.copy()
    env.pop("SSLKEYLOGFILE", None)
    result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode:
        raise RuntimeError(f"Command failed with exit {result.returncode}: {' '.join(command)}")


def check_protocol() -> None:
    files = (Path(__file__).resolve(), BRANCH, TRAIN, SELECT,
             ROOT / "code/common_tf/src/experiments/run_enhanced_sr_train.py",
             ROOT / "code/common_tf/src/data/problems.py")
    fingerprint = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    path = SCAN / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != fingerprint:
        raise ValueError(f"P1-4 protocol changed after the first run: {path}")
    if not path.exists():
        path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")


def prepare_interval_zero(seed: int) -> Path:
    source = baseline(seed)
    output = SCAN / f"seed{seed}" / "interval_00"
    config_path = SCAN / "configs" / f"seed{seed}_interval_00.yaml"
    config = json.loads((source / "config.resolved.json").read_text(encoding="utf-8"))
    config.pop("__config_path__", None)
    config["experiment"]["name"] = f"burgers_seed{seed}_timing_scan_interval0"
    config["experiment"]["output_dir"] = str(output.relative_to(ROOT))
    config["enhancement"] = {
        "gradient": {
            "enabled": True,
            "enabled_intervals": [0],
            "method": "finite_difference",
            "epsilon": 1.0e-3,
            "target": "all_residuals",
            "weighting": "none",
            "normalize": "none",
            "weight": 1.0e-3,
            "microbatch_size": 25,
            "apply_to_lbfgs": False,
            "component_scale": 1.0,
        },
        "rar": {"enabled": False},
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Frozen interval-0 config differs: {config_path}")
    else:
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def run_interval(seed: int, interval: int) -> None:
    source = baseline(seed)
    seed_dir = SCAN / f"seed{seed}"
    if interval == 0:
        output = seed_dir / "interval_00"
        if (output / "checkpoints/completed.json").exists():
            print(f"seed {seed} interval 0: reuse", flush=True)
            return
        config = prepare_interval_zero(seed)
        print(f"seed {seed} interval 0: running", flush=True)
        run([sys.executable, "-u", str(TRAIN), "--config", str(config)])
        return

    parent = seed_dir / f"interval_{interval:02d}"
    result = parent / "gradient_prevent" / "result.json"
    if result.exists():
        print(f"seed {seed} interval {interval}: reuse", flush=True)
        return
    print(f"seed {seed} interval {interval}: running", flush=True)
    run([
        sys.executable, "-u", str(BRANCH), "--run-dir", str(source),
        "--arm", "gradient_prevent", "--start-interval", str(interval),
        "--interval-count", str(8 - interval), "--gradient-weight", "0.001",
        "--gradient-epsilon", "0.001", "--microbatch-size", "25",
        "--gradient-target", "all_residuals", "--component-scale", "1.0",
        "--output-dir", str(parent),
    ])


def load_errors(seed: int, interval: int) -> np.ndarray:
    source = baseline(seed)
    base_metrics = json.loads((source / "eval_metrics.json").read_text(encoding="utf-8"))
    errors = np.asarray(base_metrics["step_relative_errors"], dtype=float)
    if interval == 0:
        metrics = json.loads((SCAN / f"seed{seed}/interval_00/eval_metrics.json").read_text(encoding="utf-8"))
        return np.asarray(metrics["step_relative_errors"], dtype=float)
    result = json.loads((SCAN / f"seed{seed}/interval_{interval:02d}/gradient_prevent/result.json").read_text(encoding="utf-8"))
    for record in result["intervals"]:
        errors[int(record["interval"]) + 1] = float(record["metrics"]["all"])
    return errors


def summarize() -> None:
    rows = []
    for seed in SEEDS:
        source = baseline(seed)
        decision = source / "critical_interval_indicator.json"
        if not decision.exists():
            run([sys.executable, str(SELECT), "--run-dir", str(source)])
        selected = json.loads(decision.read_text(encoding="utf-8"))["selected_interval"]
        candidates = {}
        for interval in INTERVALS:
            errors = load_errors(seed, interval)
            candidates[str(interval)] = {
                "endpoint_relative_l2": float(errors[-1]),
                "window_auc": float(np.trapz(errors[1:], dx=0.1)),
            }
        best_interval = min(INTERVALS, key=lambda i: candidates[str(i)]["endpoint_relative_l2"])
        best_auc_interval = min(INTERVALS, key=lambda i: candidates[str(i)]["window_auc"])
        rows.append({
            "seed": seed,
            "rule_selected_interval": selected,
            "rule_endpoint_relative_l2": None if selected is None else candidates[str(selected)]["endpoint_relative_l2"],
            "best_endpoint_interval": best_interval,
            "best_endpoint_relative_l2": candidates[str(best_interval)]["endpoint_relative_l2"],
            "endpoint_regret": None if selected is None else candidates[str(selected)]["endpoint_relative_l2"] - candidates[str(best_interval)]["endpoint_relative_l2"],
            "best_auc_interval": best_auc_interval,
            "best_window_auc": candidates[str(best_auc_interval)]["window_auc"],
            "rule_window_auc": None if selected is None else candidates[str(selected)]["window_auc"],
            "candidates": candidates,
        })
    (SCAN / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"P1-4 complete: {SCAN / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    SCAN.mkdir(parents=True, exist_ok=True)
    with (SCAN / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in SEEDS:
            if not (baseline(seed) / "checkpoints/completed.json").exists():
                raise FileNotFoundError(f"Baseline incomplete: {baseline(seed)}")
        check_protocol()
        if args.check_only:
            print("P1-4 preflight passed; no training started", flush=True)
            return
        for seed in SEEDS:
            for interval in INTERVALS:
                check_protocol()
                run_interval(seed, interval)
        summarize()


if __name__ == "__main__":
    main()
