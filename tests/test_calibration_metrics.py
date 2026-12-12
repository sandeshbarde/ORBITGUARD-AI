"""Unit tests for orbitguard.calibration.calibration_metrics."""

from __future__ import annotations

import numpy as np

from orbitguard.calibration.calibration_metrics import evaluate_calibration_suite


def test_evaluate_calibration_suite() -> None:
    """evaluate_calibration_suite returns expected calibration metrics."""
    y_true = np.linspace(-7.0, -3.0, 30)
    y_pred = y_true + 0.05
    lower = y_pred - 0.5
    upper = y_pred + 0.5

    suite = evaluate_calibration_suite(y_true=y_true, y_pred=y_pred, lower=lower, upper=upper)
    assert isinstance(suite, dict)
    assert "interval_coverage" in suite
    assert np.isclose(suite["interval_coverage"], 1.0)
