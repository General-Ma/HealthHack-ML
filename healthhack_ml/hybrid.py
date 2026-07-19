"""Helpers for the validated LightGBM and TensorFlow probability ensemble."""

from __future__ import annotations

import numpy as np


def blend_probabilities(
    lightgbm_probabilities: np.ndarray,
    tensorflow_probabilities: np.ndarray,
    tensorflow_weight: float,
) -> np.ndarray:
    """Blend and renormalise matching four-class probability matrices."""

    if lightgbm_probabilities.shape != tensorflow_probabilities.shape:
        raise ValueError("Component probability matrices have different shapes.")
    if lightgbm_probabilities.ndim != 2 or lightgbm_probabilities.shape[1] != 4:
        raise ValueError("Expected probability matrices with shape (rows, 4).")
    if not 0 <= tensorflow_weight <= 1:
        raise ValueError("TensorFlow weight must be between zero and one.")
    probabilities = (
        (1 - tensorflow_weight) * lightgbm_probabilities
        + tensorflow_weight * tensorflow_probabilities
    )
    probabilities /= np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-12)
    return probabilities
