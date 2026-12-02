"""Run the frozen P1-2 Burgers initial-condition panel without supervision."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[4]
SEEDS = (101, 1009, 5003, 12007, 65537)
OUTPUT = ROOT / "code/enhance_sr_pinn_rk/outputs/formal_q2/initial_condition"
CONFIGS = ROOT / "code/enhance_sr_pinn_rk/configs/formal_q2/initial_condition"
REFERENCE = ROOT / "code/common_tf/data/references/burgers_initial_amplitude_0p8.mat"
TEMPLATE = ROOT / "code/enhance_sr_pinn_rk/configs/formal_gradient/burgers_q50_seed101_n250_formal_baseline.yaml"
TRAIN = ROOT / "code/enhance_sr_pinn_rk/src/experiments/run_train.py"
SELECT = ROOT / "code/enhance_sr_pinn_rk/src/diagnostics/select_burgers_parameter_interval.py"
BRANCH = ROOT / "code/enhance_sr_pinn_rk/src/experiments/run_gradient_chain_validation.py"
FROZEN_FILES = (
    Path(__file__).resolve(), TEMPLATE, REFERENCE, TRAIN, SELECT, BRANCH,
    ROOT / "code/common_tf/src/experiments/run_enhanced_sr_train.py",
    ROOT / "code/common_tf/src/data/problems.py",
)


def check_protocol() -> None:
    fingerprint = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in FROZEN_FILES
    }
    path = OUTPUT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != fingerprint:
            raise ValueError(f"Experiment code or reference changed during the frozen panel: {path}")
    else:
        path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")


def save_frozen_config(path: Path, config: dict) -> None:
    if path.exists():
        if yaml.safe_load(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Frozen config differs: {path}")
    else:
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def prepare() -> None:
    metadata = json.loads(REFERENCE.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["initial_condition"] != "-0.8*sin(pi*x)" or any(
        metadata[key] >= 1.0e-5
        for key in ("max_spatial_check_relative_l2", "max_temporal_check_relative_l2")
    ):
        raise ValueError("Unseen-initial-condition reference has not passed the frozen refinement gate")
    reference = loadmat(REFERENCE)
    x = np.asarray(reference["x"]).reshape(-1)
    if np.max(np.abs(np.asarray(reference["usol"])[:, 0] + 0.8 * np.sin(np.pi * x))) > 1.0e-10:
        raise ValueError("Reference initial condition does not match the frozen protocol")

    template = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
    CONFIGS.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        config = json.loads(json.dumps(template))
        config["experiment"] = {
            "name": f"burgers_ic_0p8_seed{seed}_baseline",
            "output_dir": str((OUTPUT / f"seed{seed}" / "baseline").relative_to(ROOT)),
            "seed": seed,
        }
        config["model"]["seed"] = seed
        config["equation"]["initial_amplitude"] = 0.8
        config["train"]["reference"]["path"] = str(REFERENCE.relative_to(ROOT))
        path = CONFIGS / f"seed{seed}_baseline.yaml"
        save_frozen_config(path, config)


def execute(label: str, command: list[str], log: Path) -> None:
    check_protocol()
    print(f"{label} -> {log.relative_to(ROOT)}", flush=True)
    env = os.environ.copy()
    env.pop("SSLKEYLOGFILE", None)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n$ {' '.join(command)}\n")
        stream.flush()
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
        returncode = process.wait()
    if returncode:
        raise RuntimeError(f"{label} failed (exit {returncode}); see {log}")


def valid_branch(path: Path, seed: int, selected: int, arm: str, count: int) -> bool:
    if not path.exists():
        return False
    result = json.loads(path.read_text(encoding="utf-8"))
    if (
        result["arm"] != arm
        or result["start_interval"] != selected
        or result["interval_count"] != count
        or result["gradient_weight"] != 1.0e-3
        or result["gradient_epsilon"] != 1.0e-3
        or result["microbatch_size"] != 25
        or result["start_interval_adam_epochs"] != (8000 if arm == "baseline" else 1000)
        or len(result["intervals"]) != count
        or Path(result["source_dir"]).resolve() != (OUTPUT / f"seed{seed}" / "baseline").resolve()
    ):
        raise ValueError(f"Existing branch differs from the frozen protocol: {path}")
    return True


def run_first_interval_branch(seed: int, arm: str, seed_dir: Path) -> None:
    """Interval zero has no preceding checkpoint, so replay its frozen seed."""
    config = yaml.safe_load((CONFIGS / f"seed{seed}_baseline.yaml").read_text(encoding="utf-8"))
    output = seed_dir / "branches" / arm
    config["experiment"]["name"] = f"burgers_ic_0p8_seed{seed}_{arm}_interval0"
    config["experiment"]["output_dir"] = str(output.relative_to(ROOT))
    if arm == "gradient_prevent":
        config["enhancement"]["gradient"] = {
            "enabled": True, "enabled_intervals": [0], "method": "finite_difference",
            "epsilon": 1.0e-3, "target": "all_residuals", "weighting": "none",
            "normalize": "none", "weight": 1.0e-3, "microbatch_size": 25,
            "apply_to_lbfgs": False,
        }
    else:
        config["optimizer"]["initial_interval"]["adam_epochs"] = 8000
    path = CONFIGS / f"seed{seed}_{arm}_interval0.yaml"
    save_frozen_config(path, config)
    if not (output / "checkpoints/completed.json").exists():
        execute(f"seed {seed}: {arm} from interval 0",
                [sys.executable, "-u", str(TRAIN), "--config", str(path)],
                seed_dir / f"{arm}.log")
    if not (output / "checkpoints/completed.json").exists():
        raise RuntimeError(f"Branch did not finish: {output}")


def run() -> None:
    prepare()
    with (OUTPUT / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_protocol()
        for seed in SEEDS:
            seed_dir = OUTPUT / f"seed{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            baseline = seed_dir / "baseline"
            config = CONFIGS / f"seed{seed}_baseline.yaml"
            if not (baseline / "checkpoints/completed.json").exists():
                execute(f"seed {seed}: baseline", [sys.executable, "-u", str(TRAIN), "--config", str(config)], seed_dir / "baseline.log")
            if not (baseline / "checkpoints/completed.json").exists():
                raise RuntimeError(f"Baseline did not finish: {baseline}")

            decision = baseline / "critical_interval_indicator.json"
            execute(f"seed {seed}: select interval", [sys.executable, str(SELECT), "--run-dir", str(baseline)], seed_dir / "selection.log")
            selected = json.loads(decision.read_text(encoding="utf-8"))["selected_interval"]
            if selected is None:
                print(f"seed {seed}: no trigger; retain baseline only", flush=True)
                continue
            if selected == 0:
                for arm in ("gradient_prevent", "baseline"):
                    run_first_interval_branch(seed, arm, seed_dir)
                print(f"seed {seed}: complete, selected interval 0", flush=True)
                continue
            count = 8 - selected
            branches = seed_dir / "branches"
            for arm, extra in (
                ("gradient_prevent", []),
                ("baseline", ["--start-interval-adam-epochs", "8000"]),
            ):
                result = branches / arm / "result.json"
                if valid_branch(result, seed, selected, arm, count):
                    print(f"seed {seed}: reuse {arm}", flush=True)
                    continue
                execute(
                    f"seed {seed}: {arm}",
                    [sys.executable, "-u", str(BRANCH), "--run-dir", str(baseline),
                     "--arm", arm, "--start-interval", str(selected), "--interval-count", str(count),
                     "--gradient-weight", "0.001", "--gradient-epsilon", "0.001",
                     "--microbatch-size", "25", "--output-dir", str(branches), *extra],
                    seed_dir / f"{arm}.log",
                )
                valid_branch(result, seed, selected, arm, count)
            print(f"seed {seed}: complete, selected interval {selected}", flush=True)

        summary = []
        for seed in SEEDS:
            seed_dir = OUTPUT / f"seed{seed}"
            baseline = seed_dir / "baseline"
            selected = json.loads((baseline / "critical_interval_indicator.json").read_text(encoding="utf-8"))["selected_interval"]
            metrics = json.loads((baseline / "eval_metrics.json").read_text(encoding="utf-8"))
            row = {"seed": seed, "selected_interval": selected,
                   "baseline_endpoint_relative_l2": metrics["endpoint_relative_l2_error"]}
            if selected is not None:
                for arm, name in (("gradient_prevent", "gradient"), ("baseline", "a_time")):
                    if selected == 0:
                        result = json.loads((seed_dir / "branches" / arm / "eval_metrics.json").read_text(encoding="utf-8"))
                        row[f"{name}_endpoint_relative_l2"] = result["endpoint_relative_l2_error"]
                    else:
                        result = json.loads((seed_dir / "branches" / arm / "result.json").read_text(encoding="utf-8"))
                        row[f"{name}_endpoint_relative_l2"] = result["intervals"][-1]["metrics"]["all"]
                        row[f"{name}_branch_elapsed_seconds"] = result["elapsed_seconds"]
            summary.append(row)
        (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"All five seeds complete. Summary: {OUTPUT / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detach", action="store_true", help="Start the whole panel in the background")
    parser.add_argument("--prepare-only", action="store_true", help="Validate reference and generate frozen configs")
    args = parser.parse_args()
    if args.prepare_only:
        prepare()
        print("Reference and five configs ready; no training started")
    elif args.detach:
        prepare()
        log = OUTPUT / "runner.log"
        env = os.environ.copy()
        env.pop("SSLKEYLOGFILE", None)
        command = [sys.executable, "-u", str(Path(__file__).resolve())]
        if shutil.which("caffeinate"):
            command = [shutil.which("caffeinate"), "-i", *command]
        with log.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        print(f"Started PID {process.pid}; progress log: {log}")
    else:
        run()


if __name__ == "__main__":
    main()
