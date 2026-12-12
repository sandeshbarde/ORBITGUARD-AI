"""Unit tests for orbitguard.calibration (calibration, isotonic, reliability)."""

from __future__ import annotations

import numpy as np

from orbitguard.calibration.isotonic import IsotonicRiskCalibrator
from orbitguard.calibration.reliability import compute_reliability_table


def test_isotonic_risk_calibrator() -> None:
    """IsotonicRiskCalibrator fits and transforms continuous predictions."""
    rng = np.random.default_rng(42)
    y_pred = np.linspace(-7.0, -3.0, 50)
    y_true = y_pred + rng.normal(scale=0.1, size=50)

    cal = IsotonicRiskCalibrator()
    cal.fit(y_pred, y_true)
    out = cal.transform(y_pred)
    assert out.shape == (50,)


def test_compute_reliability_table() -> None:
    """compute_reliability_table returns binned reliability DataFrame."""
    y_pred = np.linspace(-7.0, -3.0, 40)
    y_true = y_pred + 0.05
    df = compute_reliability_table(y_true, y_pred, n_bins=5)
    assert not df.empty
