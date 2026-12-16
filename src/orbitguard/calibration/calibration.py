"""Unified risk calibration interface for ORBITGUARD AI."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from orbitguard.calibration.conformal import SplitConformalRegressor
from orbitguard.calibration.isotonic import IsotonicRiskCalibrator


class RiskCalibrator:
    """Unified wrapper for isotonic and split-conformal risk calibration."""

    def __init__(self, method: str = "conformal", nominal_coverage: float = 0.90) -> None:
        if method not in {"conformal", "isotonic"}:
            raise ValueError("method must be 'conformal' or 'isotonic'.")
        self.method = method
        self.nominal_coverage = nominal_coverage
        self._conformal = SplitConformalRegressor(nominal_coverage=nominal_coverage)
        self._isotonic = IsotonicRiskCalibrator()

    def fit(
        self,
        y_true: Sequence[float],
        y_pred: Sequence[float],
        y_std: Optional[Sequence[float]] = None,
    ) -> "RiskCalibrator":
        """Fit the selected calibrator on event-separated calibration data."""
        if self.method == "conformal":
            self._conformal.fit(y_true, y_pred, y_std=y_std)
        else:
            self._isotonic.fit(y_pred, y_true)
        return self

    def calibrate_point(self, y_pred: Sequence[float]) -> np.ndarray:
        """Return calibrated point predictions (isotonic) or raw predictions (conformal)."""
        yp = np.asarray(y_pred, dtype=float).ravel()
        if self.method == "isotonic":
            return self._isotonic.transform(yp)
        return yp

    def transform(self, y_pred: Sequence[float]) -> np.ndarray:
        """Alias for pipeline and registry compatibility."""
        return self.calibrate_point(y_pred)

    def predict_interval(
        self,
        y_pred: Sequence[float],
        y_std: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) calibrated prediction intervals."""
        if self.method != "conformal":
            raise RuntimeError("predict_interval is only supported for method='conformal'.")
        return self._conformal.predict_interval(y_pred, y_std=y_std)
