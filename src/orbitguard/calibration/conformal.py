"""Split conformal prediction intervals for continuous log-risk regression."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


class SplitConformalRegressor:
    """Distribution-free split conformal prediction intervals.

    Uses absolute residuals |y_true - y_pred| (optionally normalized by
    predicted uncertainty `y_std`) on an event-separated calibration set to
    construct finite-sample valid prediction intervals.
    """

    def __init__(self, nominal_coverage: float = 0.90) -> None:
        if not (0.0 < nominal_coverage < 1.0):
            raise ValueError("nominal_coverage must be in (0, 1).")
        self.nominal_coverage = nominal_coverage
        self.quantile_: Optional[float] = None

    def fit(
        self,
        y_true: Sequence[float],
        y_pred: Sequence[float],
        y_std: Optional[Sequence[float]] = None,
    ) -> "SplitConformalRegressor":
        """Compute conformal nonconformity quantile on calibration residuals."""
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()
        if yt.size == 0 or yt.size != yp.size:
            raise ValueError("y_true and y_pred must be non-empty and equal length.")

        residuals = np.abs(yt - yp)
        if y_std is not None:
            std_arr = np.asarray(y_std, dtype=float).ravel()
            if std_arr.size != yt.size:
                raise ValueError("y_std must match y_true length.")
            std_arr = np.maximum(std_arr, 1e-6)
            scores = residuals / std_arr
        else:
            scores = residuals

        n = len(scores)
        q_level = min(1.0, np.ceil((n + 1) * self.nominal_coverage) / n)
        self.quantile_ = float(np.quantile(scores, q_level, method="higher"))
        return self

    def predict_interval(
        self,
        y_pred: Sequence[float],
        y_std: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) conformal prediction intervals."""
        if self.quantile_ is None:
            raise RuntimeError("SplitConformalRegressor must be fitted first.")
        yp = np.asarray(y_pred, dtype=float).ravel()
        if y_std is not None:
            std_arr = np.maximum(np.asarray(y_std, dtype=float).ravel(), 1e-6)
            half_width = self.quantile_ * std_arr
        else:
            half_width = np.full_like(yp, self.quantile_, dtype=float)
        return yp - half_width, yp + half_width
