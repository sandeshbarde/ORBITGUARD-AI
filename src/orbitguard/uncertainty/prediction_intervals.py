"""Prediction interval utilities for continuous log-risk regression."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def gaussian_prediction_interval(
    mean: np.ndarray,
    total_std: np.ndarray,
    confidence: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric Gaussian prediction intervals [lower, upper]."""
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    z = float(norm.ppf(0.5 + confidence / 2.0))
    m = np.asarray(mean, dtype=np.float64)
    s = np.maximum(np.asarray(total_std, dtype=np.float64), 0.0)
    return m - z * s, m + z * s
