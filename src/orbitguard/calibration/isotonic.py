"""Isotonic regression calibration for ORBITGUARD AI."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicRiskCalibrator:
    """Monotonic isotonic calibration for risk scores or probabilities."""

    def __init__(self, out_of_bounds: str = "clip") -> None:
        self._iso = IsotonicRegression(out_of_bounds=out_of_bounds)
        self._is_fitted = False

    def fit(self, y_pred: Sequence[float], y_true: Sequence[float]) -> "IsotonicRiskCalibrator":
        """Fit isotonic mapping from predicted values to true targets."""
        yp = np.asarray(y_pred, dtype=float).ravel()
        yt = np.asarray(y_true, dtype=float).ravel()
        if yp.size == 0 or yp.size != yt.size:
            raise ValueError("y_pred and y_true must be non-empty and equal length.")
        self._iso.fit(yp, yt)
        self._is_fitted = True
        return self

    def transform(self, y_pred: Sequence[float]) -> np.ndarray:
        """Apply fitted isotonic calibration."""
        if not self._is_fitted:
            raise RuntimeError("IsotonicRiskCalibrator must be fitted before transform().")
        yp = np.asarray(y_pred, dtype=float).ravel()
        return np.asarray(self._iso.predict(yp), dtype=float)
