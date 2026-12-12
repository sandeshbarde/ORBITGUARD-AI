"""Reliability curve and empirical coverage diagnostics for ORBITGUARD AI."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def compute_reliability_table(
    y_true_binary: Sequence[int | float],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute binned reliability diagram data for binary probability outputs."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    yt = np.asarray(y_true_binary, dtype=float).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true_binary and y_prob must be non-empty and equal length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi) if i == n_bins - 1 else (yp >= lo) & (yp < hi)
        count = int(np.sum(mask))
        rows.append(
            {
                "bin_index": i,
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "count": count,
                "mean_predicted_prob": float(np.mean(yp[mask])) if count > 0 else np.nan,
                "empirical_frequency": float(np.mean(yt[mask])) if count > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)
