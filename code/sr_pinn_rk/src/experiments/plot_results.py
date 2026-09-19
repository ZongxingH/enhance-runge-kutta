"""Plot SR-PINN-RK results with paper-aligned figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def load_required_array(output_dir: Path, name: str) -> np.ndarray:
    path = output_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    return np.load(path)


def load_required_json(output_dir: Path, name: str) -> dict | list:
    path = output_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_loss_curve(output_dir: Path, history: list[dict]) -> None:
    if not history:
        raise ValueError("Training history is empty.")
    trace_history = [item for item in history if item.get("record_type") != "summary"]
    if not trace_history:
        raise ValueError("Training history does not contain trace records.")
    epochs = np.array([int(item["optimizer_step"]) for item in trace_history], dtype=np.int64)
    losses = np.array([float(item["loss"]) for item in trace_history], dtype=np.float64)

    adam_starts = [
        item for item in trace_history if item.get("phase") == "adam" and int(item.get("step", 0)) == 1
    ]
    lbfgs_starts = []
    seen_intervals = set()
    for item in trace_history:
        if item.get("phase") == "lbfgsb" and int(item.get("interval", -1)) not in seen_intervals:
            lbfgs_starts.append(item)
            seen_intervals.add(int(item["interval"]))
    self_regressive = [item for item in adam_starts if int(item.get("interval", 0)) > 0]

    def points(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([int(item["optimizer_step"]) for item in records], dtype=np.int64),
            np.array([float(item["loss"]) for item in records], dtype=np.float64),
        )

    fig, axis = plt.subplots(figsize=(10.0, 5.2), constrained_layout=True)
    axis.plot(epochs, losses, linewidth=1.35, color="#1f4aa8", label="loss")

    self_epochs, self_losses = points(self_regressive)
    if self_epochs.size:
        axis.scatter(self_epochs, self_losses, s=52, marker="s", color="#d62728", label="self-regressive", zorder=5)

    adam_epochs, adam_losses = points(adam_starts)
    if adam_epochs.size:
        axis.scatter(adam_epochs, adam_losses, s=70, marker="*", color="#1a9850", label="Adam", zorder=6)

    lbfgs_epochs, lbfgs_losses = points(lbfgs_starts)
    if lbfgs_epochs.size:
        axis.scatter(lbfgs_epochs, lbfgs_losses, s=42, marker="o", color="#ff7f0e", label="L-BFGS-B", zorder=6)

    marked_losses = np.concatenate([arr for arr in (self_losses, adam_losses, lbfgs_losses) if arr.size])
    non_initial_markers = [
        float(item["loss"])
        for item in adam_starts + lbfgs_starts
        if int(item.get("interval", 0)) > 0
    ]
    marker_cap = max(non_initial_markers) * 1.15 if non_initial_markers else 0.0
    percentile_cap = float(np.percentile(losses, 98.0)) * 1.15
    y_upper = max(1.0, marker_cap, percentile_cap)
    if y_upper < float(np.max(losses)):
        axis.set_ylim(bottom=0.0, top=y_upper)

    axis.set_xlabel("epochs")
    axis.set_ylabel("loss")
    axis.grid(True, linewidth=0.5, alpha=0.25)
    axis.legend(loc="upper right", frameon=False)

    if epochs.size > 10:
        zoom_start = int(float(np.max(epochs)) * 0.55)
        zoom_mask = epochs >= zoom_start
        if np.count_nonzero(zoom_mask) > 2:
            inset = axis.inset_axes([0.47, 0.35, 0.48, 0.52])
            inset.plot(epochs[zoom_mask], losses[zoom_mask], linewidth=1.25, color="#1f4aa8")
            for records, marker, color, size in (
                (self_regressive, "s", "#d62728", 36),
                (adam_starts, "*", "#1a9850", 48),
                (lbfgs_starts, "o", "#ff7f0e", 30),
            ):
                px, py = points(records)
                mask = px >= zoom_start
                if np.any(mask):
                    inset.scatter(px[mask], py[mask], s=size, marker=marker, color=color, zorder=5)
            zoom_losses = losses[zoom_mask]
            zoom_marked = marked_losses[marked_losses <= max(float(np.max(zoom_losses)), 1.0)]
            zoom_upper = max(0.5, float(np.percentile(zoom_losses, 99.0)) * 1.15)
            if zoom_marked.size:
                zoom_upper = max(zoom_upper, float(np.max(zoom_marked)) * 1.15)
            inset.set_xlim(zoom_start, int(np.max(epochs)))
            inset.set_ylim(0.0, zoom_upper)
            inset.set_xlabel("epochs", fontsize=9)
            inset.set_ylabel("loss", fontsize=9)
            inset.tick_params(labelsize=8)
            inset.grid(True, linewidth=0.4, alpha=0.2)
            for spine in inset.spines.values():
                spine.set_edgecolor("#d62728")
                spine.set_linestyle((0, (4, 3)))
                spine.set_linewidth(1.4)

            rect_height = min(y_upper, zoom_upper)
            axis.add_patch(
                Rectangle(
                    (zoom_start, 0.0),
                    int(np.max(epochs)) - zoom_start,
                    rect_height,
                    fill=False,
                    edgecolor="#d62728",
                    linestyle=(0, (4, 3)),
                    linewidth=1.2,
                )
            )
    fig.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.0, 4.5), constrained_layout=True)
    axis.semilogy(epochs, np.maximum(losses, np.finfo(np.float64).tiny), linewidth=1.2, color="#1f4aa8")
    axis.set_xlabel("epochs")
    axis.set_ylabel("loss")
    axis.grid(True, which="both", linewidth=0.5, alpha=0.25)
    fig.savefig(output_dir / "loss_curve_log.png", dpi=200)
    plt.close(fig)


def plot_relative_error(output_dir: Path, metrics: dict) -> None:
    errors = np.asarray(metrics["step_relative_errors"], dtype=np.float64)
    autoregressive_counts = np.arange(errors.shape[0], dtype=np.int64)
    fig, axis = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    axis.plot(autoregressive_counts, errors, linewidth=1.8, color="#1f77b4")
    axis.set_xlabel("number of the self-regressive")
    axis.set_ylabel("relative error")
    axis.grid(True, linewidth=0.5, alpha=0.35)
    fig.savefig(output_dir / "relative_error_curve.png", dpi=200)
    plt.close(fig)


def plot_prediction_comparison(output_dir: Path, prediction: np.ndarray, reference: np.ndarray, metrics: dict) -> None:
    time_grid = np.asarray(metrics["time_grid"], dtype=np.float64)
    x_grid = load_required_array(output_dir, "x_grid.npy")
    selected_indices = list(range(1, prediction.shape[0]))
    columns = 3
    rows = int(np.ceil(len(selected_indices) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12.0, 3.2 * rows), constrained_layout=True)
    axes_array = np.atleast_1d(axes).reshape(rows, columns)
    for axis, index in zip(axes_array.ravel(), selected_indices):
        if index == 1:
            axis.plot(x_grid, reference[0], color="#2ca02c", linewidth=1.3, label="initial condition")
        axis.plot(x_grid, prediction[index - 1], color="#bcbd22", linewidth=1.1, label="self-regressive input")
        axis.plot(x_grid, reference[index], color="#1f77b4", linewidth=1.4, label="exact solution")
        axis.plot(x_grid, prediction[index], color="#d62728", linestyle="--", linewidth=1.4, label="predicted solution")
        axis.set_title(f"t = {time_grid[index]:.2f}")
        axis.set_xlabel("x")
        axis.set_ylabel("u(t, x)")
        axis.grid(True, linewidth=0.4, alpha=0.25)
    for axis in axes_array.ravel()[len(selected_indices) :]:
        axis.axis("off")
    handles, labels = axes_array.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.savefig(output_dir / "prediction_comparison.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    prediction = load_required_array(output_dir, "prediction.npy")
    reference = load_required_array(output_dir, "reference.npy")
    history = load_required_json(output_dir, "train_history.json")
    metrics = load_required_json(output_dir, "eval_metrics.json")
    if prediction.shape != reference.shape:
        raise ValueError(f"Shape mismatch: prediction {prediction.shape}, reference {reference.shape}")
    if not isinstance(history, list):
        raise ValueError("train_history.json must contain a list.")
    if not isinstance(metrics, dict):
        raise ValueError("eval_metrics.json must contain an object.")

    plot_loss_curve(output_dir, history)
    plot_relative_error(output_dir, metrics)
    plot_prediction_comparison(output_dir, prediction, reference, metrics)
    print({"figures": ["loss_curve.png", "loss_curve_log.png", "relative_error_curve.png", "prediction_comparison.png"]})


if __name__ == "__main__":
    main()
