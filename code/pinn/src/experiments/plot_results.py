"""Plot continuous-time PINN prediction results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def load_required_array(output_dir: Path, name: str) -> np.ndarray:
    path = output_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    return np.load(path)


def plot_heatmaps(output_dir: Path, prediction: np.ndarray, reference: np.ndarray) -> None:
    error = np.abs(prediction - reference)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for axis, values, title in zip(
        axes,
        (reference, prediction, error),
        ("Reference", "Prediction", "Absolute error"),
    ):
        image = axis.imshow(values, origin="lower", aspect="auto", cmap="viridis")
        axis.set_title(title)
        axis.set_xlabel("x index")
        axis.set_ylabel("t index")
        fig.colorbar(image, ax=axis, shrink=0.82)
    fig.savefig(output_dir / "prediction_heatmaps.png", dpi=200)
    plt.close(fig)


def plot_time_error(output_dir: Path, prediction: np.ndarray, reference: np.ndarray) -> None:
    numerator = np.linalg.norm(prediction - reference, axis=1)
    denominator = np.linalg.norm(reference, axis=1)
    errors = numerator / denominator
    fig, axis = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    axis.plot(np.arange(errors.shape[0]), errors, linewidth=1.8)
    axis.set_xlabel("time index")
    axis.set_ylabel("relative L2 error")
    axis.grid(True, linewidth=0.5, alpha=0.35)
    fig.savefig(output_dir / "time_relative_l2_error.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    prediction = load_required_array(output_dir, "prediction.npy")
    reference = load_required_array(output_dir, "reference.npy")
    if prediction.shape != reference.shape:
        raise ValueError(f"Shape mismatch: prediction {prediction.shape}, reference {reference.shape}")

    plot_heatmaps(output_dir, prediction, reference)
    plot_time_error(output_dir, prediction, reference)

    metrics_path = output_dir / "eval_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(metrics)
    print({"figures": ["prediction_heatmaps.png", "time_relative_l2_error.png"]})


if __name__ == "__main__":
    main()
