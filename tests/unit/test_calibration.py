"""Unit tests for orbitguard.calibration.calibration."""

from __future__ import annotations

import numpy as np

from orbitguard.calibration.calibration import RiskCalibrator


def test_risk_calibrator_conformal_interval() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.normal(-5.0, 1.0, size=60)
    y_pred = y_true + rng.normal(0.0, 0.25, size=60)
    y_std = np.full(60, 0.25)

    cal = RiskCalibrator(method="conformal", nominal_coverage=0.90)
    cal.fit(y_true, y_pred, y_std=y_std)
    lower, upper = cal.predict_interval(y_pred[:10], y_std=y_std[:10])
    assert lower.shape == (10,)
    assert upper.shape == (10,)
    assert np.all(lower <= upper)


def test_risk_calibrator_isotonic_point() -> None:
    rng = np.random.default_rng(7)
    y_pred = np.linspace(-8.0, -2.0, 40)
    y_true = y_pred + rng.normal(0.0, 0.2, size=40)

    cal = RiskCalibrator(method="isotonic")
    cal.fit(y_true, y_pred)
    calibrated = cal.calibrate_point(y_pred)
    assert calibrated.shape == (40,)
    assert np.all(np.isfinite(calibrated))
