"""Aleatoric (data/observation noise) uncertainty estimation utilities."""

from __future__ import annotations

import numpy as np


def estimate_homoscedastic_aleatoric_std(
    y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """Estimate constant aleatoric noise std from held-out residuals."""
    residuals = np.asarray(y_true, dtype=np.float64).ravel() - np.asarray(
        y_pred, dtype=np.float64
    ).ravel()
    if len(residuals) == 0:
        raise ValueError("Cannot estimate aleatoric std from empty array.")
    return float(np.std(residuals))
