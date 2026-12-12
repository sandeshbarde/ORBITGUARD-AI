"""Calibration metrics and residual diagnostics for ORBITGUARD AI."""

from __future__ import annotations

import logging
from typing import Any, Dict, Sequence

import numpy as np
from scipy import stats

from orbitguard.evaluation.metrics import (
    compute_ece,
    compute_prediction_interval_metrics,
)

logger = logging.getLogger(__name__)


def compute_calibration_slope_intercept(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, float]:
    """Compute linear calibration slope and intercept (y_true = slope * y_pred + intercept).

    Ideal calibration corresponds to slope = 1.0 and intercept = 0.0.
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")
    if np.allclose(yp, yp[0]):
        logger.warning("Constant y_pred in slope/intercept calculation.")
        return {"slope": 0.0, "intercept": float(np.mean(yt))}
    res = stats.linregress(yp, yt)
    return {"slope": float(res.slope), "intercept": float(res.intercept)}


def compute_mace(
    nominal_coverages: Sequence[float],
    empirical_coverages: Sequence[float],
) -> float:
    """Compute Mean Absolute Calibration Error (MACE) across confidence levels."""
    nom = np.asarray(nominal_coverages, dtype=float).ravel()
    emp = np.asarray(empirical_coverages, dtype=float).ravel()
    if nom.size == 0 or nom.size != emp.size:
        raise ValueError("nominal_coverages and empirical_coverages must match in length.")
    return float(np.mean(np.abs(emp - nom)))


def compute_residual_diagnostics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, float]:
    """Compute summary diagnostics on prediction residuals (y_pred - y_true)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")
    res = yp - yt
    return {
        "mean": float(np.mean(res)),
        "std": float(np.std(res)),
        "median": float(np.median(res)),
        "q05": float(np.quantile(res, 0.05)),
        "q95": float(np.quantile(res, 0.95)),
        "skewness": float(stats.skew(res)) if res.size >= 3 else 0.0,
        "kurtosis": float(stats.kurtosis(res)) if res.size >= 4 else 0.0,
    }


def evaluate_calibration_suite(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    nominal_coverage: float = 0.90,
    y_true_binary: Sequence[int | float] | None = None,
    y_prob: Sequence[float] | None = None,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute full calibration metrics suite."""
    slope_int = compute_calibration_slope_intercept(y_true, y_pred)
    interval_metrics = compute_prediction_interval_metrics(
        y_true, lower, upper, nominal_coverage=nominal_coverage
    )
    residuals = compute_residual_diagnostics(y_true, y_pred)
    mace = abs(interval_metrics["coverage"] - nominal_coverage)

    result: Dict[str, Any] = {
        "slope": slope_int["slope"],
        "intercept": slope_int["intercept"],
        "mace": float(mace),
        "interval_coverage": interval_metrics["coverage"],
        "interval_mean_width": interval_metrics["mean_width"],
        "interval_coverage_gap": interval_metrics.get("coverage_gap", 0.0),
        "residual_diagnostics": residuals,
    }
    if y_true_binary is not None and y_prob is not None:
        result["ece"] = compute_ece(y_true_binary, y_prob, n_bins=n_bins)
    return result
