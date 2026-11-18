"""Verify and summarize the frozen dtPINN formal comparison."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "code/enhance_sr_pinn_rk/outputs"
FORMAL = ROOT / "modern_baseline/formal/dtpinn"
DEST = ROOT / "validation/reproducibility/dtpinn_formal_summary"
SEEDS = (101, 1009, 5003)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def errors(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if prediction.shape != reference.shape or not np.isfinite(prediction).all():
        raise ValueError("Prediction shape or finite check failed")
    return np.linalg.norm(prediction - reference, axis=1) / np.linalg.norm(reference, axis=1)


def main() -> None:
    rows = []
    paired = []
    curves = {}
    for equation in ("burgers", "allen_cahn"):
        for seed in SEEDS:
            source = (
                ROOT / f"formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline"
                if equation == "burgers"
                else ROOT / f"allen_cahn_q50_seed{seed}_n200_formal_baseline"
            )
            reference = np.load(source / "reference.npy")
            baseline_error = errors(np.load(source / "prediction.npy"), reference)
            times = np.asarray(read_json(source / "eval_metrics.json")["time_grid"])
            baseline_auc = float(np.trapz(baseline_error[1:], times[1:]))
            curves.setdefault(equation, {}).setdefault("SR-PINN-RK", []).append(baseline_error)
            results = {}
            for arm in ("decomposed", "standard"):
                directory = FORMAL / equation / f"seed{seed}" / arm
                result = read_json(directory / "result.json")
                expected_checkpoints = 8 if arm == "decomposed" else 1
                checkpoints = list((directory / "checkpoints").glob("interval_*.pt"))
                if not (
                    result.get("completed") is True
                    and result.get("end_condition_triggered") is True
                    and result.get("uses_future_reference_for_training") is False
                    and result.get("training_partitions") == expected_checkpoints
                    and result.get("arm") == arm
                    and result.get("seed") == seed
                    and result.get("equation") == equation
                    and len(checkpoints) == expected_checkpoints
                ):
                    raise ValueError(f"Incomplete formal result: {directory}")
                prediction = np.load(directory / "prediction.npy")
                current_error = errors(prediction, reference)
                auc = float(np.trapz(current_error[1:], times[1:]))
                if (
                    not np.allclose(current_error, result["step_relative_errors"], rtol=0, atol=1e-12)
                    or abs(auc - result["error_auc"]) > 1e-12
                ):
                    raise ValueError(f"Saved metrics disagree with prediction: {directory}")
                row = {
                    "equation": equation,
                    "seed": seed,
                    "arm": arm,
                    "endpoint_error": float(current_error[-1]),
                    "error_auc": auc,
                    "initial_error": float(current_error[0]),
                    "baseline_endpoint_error": float(baseline_error[-1]),
                    "baseline_error_auc": baseline_auc,
                    "endpoint_ratio_to_sr": float(current_error[-1] / baseline_error[-1]),
                    "auc_ratio_to_sr": float(auc / baseline_auc),
                    "elapsed_seconds": result["elapsed_seconds"],
                    "parameter_count": result["parameter_count"],
                    "lbfgs_closure_calls": sum(
                        part["lbfgs_closure_calls"] for part in result["optimizer_calls"]
                    ),
                    "peak_process_memory_mb": result["peak_process_memory_mb"],
                    "result_path": str((directory / "result.json").relative_to(REPO)),
                }
                rows.append(row)
                results[arm] = row
                curves[equation].setdefault(arm, []).append(current_error)
            decomposed, standard = results["decomposed"], results["standard"]
            paired.append({
                "equation": equation,
                "seed": seed,
                "decomposed_to_standard_endpoint_ratio": decomposed["endpoint_error"] / standard["endpoint_error"],
                "decomposed_to_standard_auc_ratio": decomposed["error_auc"] / standard["error_auc"],
                "decomposed_to_standard_time_ratio": decomposed["elapsed_seconds"] / standard["elapsed_seconds"],
            })

    DEST.mkdir(parents=True, exist_ok=True)
    for filename, values in (("results.csv", rows), ("paired.csv", paired)):
        with (DEST / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    colors = {"SR-PINN-RK": "#252b31", "decomposed": "#bd423c", "standard": "#286a9b"}
    for ax, (equation, methods) in zip(axes, curves.items()):
        for name, values in methods.items():
            ax.plot(times[1:], np.stack(values)[:, 1:].mean(axis=0), label=name,
                    color=colors[name], linewidth=2)
        ax.set(title=equation, xlabel="Time", ylabel="Mean relative L2 error")
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(DEST / "error_curves.png", dpi=180)
    plt.close(fig)
    print(f"verified {len(rows)} formal runs and {len(paired)} pairs -> {DEST}")


if __name__ == "__main__":
    main()
