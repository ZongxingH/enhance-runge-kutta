"""Run the December revision batches serially using the existing training CLIs."""

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"
DEST = OUTPUTS / "revision_20261221"
SEEDS = (101, 1009, 5003, 12007, 65537)


def jobs(batch):
    if batch in ("all", "B1"):
        for case, seeds in (("ic08", SEEDS), ("nu020", SEEDS[:3])):
            for seed in seeds:
                if case == "ic08":
                    run = OUTPUTS / "formal_q2/initial_condition" / f"seed{seed}/baseline"
                else:
                    run = OUTPUTS / "formal_viscosity" / f"burgers_nu_0p020_seed{seed}"
                out = DEST / "fixed3" / case / f"seed{seed}"
                yield f"B1 {case} seed={seed}", [
                    HERE / "run_gradient_chain_validation.py", "--run-dir", run,
                    "--arm", "baseline", "--start-interval", "3", "--interval-count", "5",
                    "--start-interval-adam-epochs", "8000", "--output-dir", out,
                ], out / "baseline"
    if batch in ("all", "B2"):
        for seed in SEEDS:
            run = OUTPUTS / "formal_gradient" / f"burgers_q50_seed{seed}_n250_formal_baseline"
            for interval in (2, 3, 4):
                out = DEST / "state_response"
                yield f"B2 seed={seed} interval={interval}", [
                    HERE / "compare_interval_initial_condition.py", "--run-dir", run,
                    "--interval", str(interval), "--initial-source", "exact",
                    "--model-init", "inherited", "--output-dir", out,
                ], out / run.name / f"interval_{interval:02d}" / "exact"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=("B1", "B2", "all"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tasks = list(jobs(args.batch))
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another revision batch is already running.")
        for index, (label, command, out) in enumerate(tasks, 1):
            print(f"[{index}/{len(tasks)}] {label}", flush=True)
            result = out / "result.json"
            if args.dry_run or not result.exists():
                if args.dry_run:
                    command.append("--dry-run")
                subprocess.run([sys.executable, "-u", *command], check=True,
                               cwd=HERE.parents[3], pass_fds=(lock.fileno(),))
                if args.dry_run:
                    continue
            else:
                print(f"Checking saved result {result}", flush=True)
            data = json.loads(result.read_text())
            if out.name == "baseline":
                valid = (data["start_interval_adam_epochs"] == 8000
                         and [r["interval"] for r in data["intervals"]] == list(range(3, 8))
                         and all((out / f"interval_{n:02d}_prediction.npy").is_file()
                                 for n in range(3, 8)))
            else:
                valid = (data["source"] == "exact" and data["model_initialization"] == "inherited"
                         and out.parent.name == f"interval_{data['interval']:02d}"
                         and (out / "prediction.npy").is_file())
            if not (valid and data["checkpoint_match_max_abs"] <= 1e-6
                    and data["adam_epochs"] == 1000 and data["lbfgs_max_iter"] == 350):
                sys.exit(f"Incomplete or mismatched result: {result}")
    print(f"{args.batch} {'preflight' if args.dry_run else 'training'} complete", flush=True)


if __name__ == "__main__":
    main()
