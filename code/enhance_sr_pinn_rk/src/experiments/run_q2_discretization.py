"""Run the frozen P2-1 Burgers grid and time-step checks serially."""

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
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[4]
SEEDS = (101, 1009, 5003)
SETTINGS = ("grid512", "dt005")
OUTPUT = ROOT / "code/enhance_sr_pinn_rk/outputs/validation/q2_discretization"
CONFIGS = ROOT / "code/enhance_sr_pinn_rk/configs/formal_q2/discretization"
REFERENCES = ROOT / "code/common_tf/data/references"
GRID_REFERENCE = REFERENCES / "burgers_shock_grid512.mat"
TRAIN = ROOT / "code/enhance_sr_pinn_rk/src/experiments/run_train.py"
SELECT = ROOT / "code/enhance_sr_pinn_rk/src/diagnostics/select_burgers_parameter_interval.py"
BRANCH = ROOT / "code/enhance_sr_pinn_rk/src/experiments/run_gradient_chain_validation.py"


def save_config(path: Path, config: dict) -> None:
    if path.exists():
        if yaml.safe_load(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Frozen config differs: {path}")
    else:
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def prepare() -> None:
    audit = json.loads((OUTPUT / "grid_indicator_audit.json").read_text(encoding="utf-8"))
    if audit["threshold"] != 0.40 or any(
        row["grids"]["256"]["first_trigger"] != 3
        or row["grids"]["512"]["first_trigger"] != 4
        for row in audit["rows"]
    ):
        raise ValueError("Frozen grid audit is missing or inconsistent")
    meta = json.loads(GRID_REFERENCE.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["evaluation_points"] != 512 or max(
        meta["max_spatial_check_relative_l2"], meta["max_temporal_check_relative_l2"]
    ) >= 1.0e-5:
        raise ValueError("512-point reference failed the refinement gate")
    reference = loadmat(GRID_REFERENCE)
    x = np.asarray(reference["x"]).reshape(-1)
    if x.size != 512 or np.max(np.abs(np.asarray(reference["usol"])[:, 0] + np.sin(np.pi * x))) > 1.0e-10:
        raise ValueError("512-point reference has the wrong initial state")
    CONFIGS.mkdir(parents=True, exist_ok=True)
    for setting in SETTINGS:
        for seed in SEEDS:
            template = ROOT / f"code/enhance_sr_pinn_rk/configs/formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline.yaml"
            config = yaml.safe_load(template.read_text(encoding="utf-8"))
            config["experiment"]["name"] = f"burgers_q2_{setting}_seed{seed}_baseline"
            config["experiment"]["output_dir"] = str((OUTPUT / setting / f"seed{seed}" / "baseline").relative_to(ROOT))
            if setting == "grid512":
                config["train"]["reference"]["path"] = str(GRID_REFERENCE.relative_to(ROOT))
            else:
                config["train"]["delta_t"] = 0.05
                config["train"]["interval_count"] = 16
            save_config(CONFIGS / f"{setting}_seed{seed}_baseline.yaml", config)


def check_protocol() -> None:
    files = [Path(__file__).resolve(), TRAIN, SELECT, BRANCH, GRID_REFERENCE,
             OUTPUT / "grid_indicator_audit.json",
             ROOT / "code/common_tf/src/experiments/run_enhanced_sr_train.py",
             ROOT / "code/common_tf/src/data/problems.py"]
    files += list(CONFIGS.glob("*_baseline.yaml"))
    fingerprint = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
    path = OUTPUT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != fingerprint:
            raise ValueError(f"P2-1 protocol changed during the experiment: {path}")
    else:
        path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")


def execute(label: str, command: list[str]) -> None:
    check_protocol()
    print(f"===== {label} =====", flush=True)
    env = os.environ.copy()
    env.pop("SSLKEYLOGFILE", None)
    result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode:
        raise RuntimeError(f"{label} failed with exit {result.returncode}")


def branch_result(path: Path, baseline: Path, arm: str, selected: int, count: int) -> bool:
    if not path.exists():
        return False
    result = json.loads(path.read_text(encoding="utf-8"))
    if (
        Path(result["source_dir"]).resolve() != baseline.resolve()
        or result["arm"] != arm or result["start_interval"] != selected
        or result["interval_count"] != count or len(result["intervals"]) != count
        or result["gradient_weight"] != 1.0e-3 or result["gradient_epsilon"] != 1.0e-3
        or result["microbatch_size"] != 25 or result["apply_to_lbfgs"] is not False
        or result.get("gradient_target", "all_residuals") != "all_residuals"
        or result.get("component_scale", 1.0) != 1.0
        or result["start_interval_adam_epochs"] != (8000 if arm == "baseline" else 1000)
        or result["checkpoint_match_max_abs"] > 1.0e-6
    ):
        raise ValueError(f"Existing branch differs from the frozen protocol: {path}")
    return True


def run_first_interval(setting: str, seed: int, arm: str, seed_dir: Path) -> None:
    config = yaml.safe_load((CONFIGS / f"{setting}_seed{seed}_baseline.yaml").read_text(encoding="utf-8"))
    target = seed_dir / "branches" / arm
    config["experiment"]["name"] += f"_{arm}_interval0"
    config["experiment"]["output_dir"] = str(target.relative_to(ROOT))
    if arm == "gradient_prevent":
        config["enhancement"]["gradient"] = {
            "enabled": True, "enabled_intervals": [0], "method": "finite_difference",
            "epsilon": 1.0e-3, "target": "all_residuals", "weighting": "none",
            "normalize": "none", "weight": 1.0e-3, "microbatch_size": 25,
            "apply_to_lbfgs": False,
        }
    else:
        config["optimizer"]["initial_interval"]["adam_epochs"] = 8000
    path = CONFIGS / f"{setting}_seed{seed}_{arm}_interval0.yaml"
    save_config(path, config)
    if not (target / "checkpoints/completed.json").exists():
        execute(f"{setting} seed {seed} {arm} from interval 0", [sys.executable, "-u", str(TRAIN), "--config", str(path)])


def run_seed(setting: str, seed: int) -> dict:
    seed_dir = OUTPUT / setting / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    baseline = seed_dir / "baseline"
    config = CONFIGS / f"{setting}_seed{seed}_baseline.yaml"
    if not (baseline / "checkpoints/completed.json").exists():
        execute(f"{setting} seed {seed} baseline", [sys.executable, "-u", str(TRAIN), "--config", str(config)])
    if not (baseline / "checkpoints/completed.json").exists():
        raise RuntimeError(f"Baseline did not complete: {baseline}")
    execute(f"{setting} seed {seed} select", [sys.executable, str(SELECT), "--run-dir", str(baseline)])
    decision = json.loads((baseline / "critical_interval_indicator.json").read_text(encoding="utf-8"))
    selected = decision["selected_interval"]
    count = 8 if setting == "grid512" else 16
    if selected is not None:
        for arm in ("gradient_prevent", "baseline"):
            if selected == 0:
                run_first_interval(setting, seed, arm, seed_dir)
                continue
            result = seed_dir / "branches" / arm / "result.json"
            if branch_result(result, baseline, arm, selected, count - selected):
                print(f"{setting} seed {seed} {arm}: reuse", flush=True)
                continue
            extra = ["--start-interval-adam-epochs", "8000"] if arm == "baseline" else []
            execute(
                f"{setting} seed {seed} {arm}",
                [sys.executable, "-u", str(BRANCH), "--run-dir", str(baseline),
                 "--arm", arm, "--start-interval", str(selected),
                 "--interval-count", str(count - selected), "--gradient-weight", "0.001",
                 "--gradient-epsilon", "0.001", "--microbatch-size", "25",
                 "--output-dir", str(seed_dir / "branches"), *extra],
            )
            branch_result(result, baseline, arm, selected, count - selected)
    metrics = json.loads((baseline / "eval_metrics.json").read_text(encoding="utf-8"))
    row = {"setting": setting, "seed": seed, "selected_interval": selected,
           "indicators": decision["indicators"],
           "baseline_endpoint_relative_l2": metrics["endpoint_relative_l2_error"]}
    if selected is not None:
        step = 0.1 if setting == "grid512" else 0.05
        errors = np.asarray(metrics["step_relative_errors"])[selected + 1:]
        row["baseline_common_window_auc"] = float(np.trapz(errors, dx=step))
        for arm, name in (("gradient_prevent", "gradient"), ("baseline", "a_time")):
            if selected == 0:
                branch = json.loads((seed_dir / "branches" / arm / "eval_metrics.json").read_text(encoding="utf-8"))
                branch_errors = np.asarray(branch["step_relative_errors"])[1:]
                row[f"{name}_elapsed_seconds"] = branch["wall_clock_seconds"]
                row[f"{name}_peak_memory_mb"] = branch["peak_memory_mb"]
            else:
                branch = json.loads((seed_dir / "branches" / arm / "result.json").read_text(encoding="utf-8"))
                branch_errors = np.asarray([item["metrics"]["all"] for item in branch["intervals"]])
                row[f"{name}_elapsed_seconds"] = branch["elapsed_seconds"]
                row[f"{name}_peak_memory_mb"] = branch["peak_memory_mb"]
            row[f"{name}_endpoint_relative_l2"] = float(branch_errors[-1])
            row[f"{name}_common_window_auc"] = float(np.trapz(branch_errors, dx=step))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Verify frozen inputs without training")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prepare()
    with (OUTPUT / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_protocol()
        if args.check_only:
            print("P2-1 preflight passed; no training started", flush=True)
            return
        rows = []
        for setting in SETTINGS:
            for seed in SEEDS:
                rows.append(run_seed(setting, seed))
                (OUTPUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"P2-1 complete: {OUTPUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
