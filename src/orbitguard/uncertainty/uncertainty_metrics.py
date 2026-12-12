"""Uncertainty quality & interval coverage metrics for ORBITGUARD AI."""

from __future__ import annotations

import numpy as np


def interval_coverage(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    """Fraction of true targets falling inside [lower, upper]."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    return float(np.mean((y_t >= lo) & (y_t <= hi)))


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Average width (upper - lower) of prediction intervals."""
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    return float(np.mean(hi - lo))


def gaussian_nll(
    y_true: np.ndarray, mean: np.ndarray, total_std: np.ndarray
) -> float:
    """Mean Gaussian negative log-likelihood."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mean, dtype=np.float64).ravel()
    var = np.maximum(np.asarray(total_std, dtype=np.float64).ravel() ** 2, 1e-8)
    return float(np.mean(0.5 * (np.log(2.0 * np.pi * var) + ((y_t - m) ** 2) / var)))
