"""Evaluation metrics."""

from __future__ import annotations

import numpy as np


def relative_l2_error(prediction: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def max_absolute_error(prediction: np.ndarray, reference: np.ndarray) -> float:
    return float(np.max(np.abs(prediction - reference)))


def step_relative_errors(prediction: np.ndarray, reference: np.ndarray) -> list[float]:
    return [
        relative_l2_error(prediction[index : index + 1], reference[index : index + 1])
        for index in range(prediction.shape[0])
    ]

