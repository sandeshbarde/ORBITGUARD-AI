"""Feature-level distribution drift analysis (PSI and Kolmogorov-Smirnov test)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and target arrays.

    Args:
        expected: Reference (in-distribution) 1D array.
        actual: Target (evaluation) 1D array.
        bins: Number of quantile bins.
        eps: Smoothing constant to avoid log(0).

    Returns:
        PSI scalar value (>= 0).
    """
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return float("nan")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    bin_edges = np.unique(np.quantile(exp, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)

    exp_pct = np.maximum(exp_counts / len(exp), eps)
    act_pct = np.maximum(act_counts / len(act), eps)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def compute_ks_test(expected: np.ndarray, actual: np.ndarray) -> Tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return float("nan"), float("nan")
    res = ks_2samp(exp, act)
    return float(res.statistic), float(res.pvalue)


def compute_feature_drift_report(
    reference_df: pd.DataFrame,
    target_df: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    psi_bins: int = 10,
    psi_warning: float = 0.10,
    psi_critical: float = 0.25,
    ks_alpha: float = 0.01,
) -> pd.DataFrame:
    """Compute PSI and KS drift metrics across shared numeric features."""
    if features is None:
        shared = [
            c
            for c in reference_df.columns
            if c in target_df.columns
            and pd.api.types.is_numeric_dtype(reference_df[c])
            and c not in {"risk", "max_risk_estimate", "max_risk_scaling", "event_id"}
        ]
    else:
        shared = [c for c in features if c in reference_df.columns and c in target_df.columns]

    rows: List[Dict[str, object]] = []
    for col in shared:
        exp = reference_df[col].to_numpy(dtype=np.float64)
        act = target_df[col].to_numpy(dtype=np.float64)
        psi = compute_psi(exp, act, bins=psi_bins)
        ks_stat, ks_p = compute_ks_test(exp, act)

        if np.isnan(psi):
            status = "NOT_EVALUATED"
        elif psi >= psi_critical:
            status = "CRITICAL_DRIFT"
        elif psi >= psi_warning or (np.isfinite(ks_p) and ks_p < ks_alpha):
            status = "WARNING_DRIFT"
        else:
            status = "STABLE"

        rows.append(
            {
                "feature": col,
                "psi": psi,
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_p,
                "drift_status": status,
            }
        )

    return pd.DataFrame(rows)
