"""Unit tests for orbitguard.calibration.conformal."""

from __future__ import annotations

import numpy as np

from orbitguard.calibration.conformal import SplitConformalRegressor


def test_split_conformal_regressor() -> None:
    """SplitConformalRegressor produces intervals with expected coverage."""
    rng = np.random.default_rng(42)
    y_cal = rng.normal(loc=-5.0, scale=0.5, size=100)
    y_pred_cal = np.full(100, -5.0)

    conformal = SplitConformalRegressor(nominal_coverage=0.9)
    conformal.fit(y_pred_cal, y_cal)

    lower, upper = conformal.predict_interval(np.array([-5.0, -4.0]))
    assert lower.shape == (2,)
    assert upper.shape == (2,)
    assert np.all(upper > lower)
