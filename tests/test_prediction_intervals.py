"""Unit tests for orbitguard.uncertainty.prediction_intervals."""

from __future__ import annotations

import numpy as np

from orbitguard.uncertainty.prediction_intervals import gaussian_prediction_interval
from orbitguard.uncertainty.uncertainty_metrics import interval_coverage, mean_interval_width


def test_gaussian_prediction_interval_and_metrics() -> None:
    """90% Gaussian prediction interval has positive width and valid coverage."""
    mean = np.array([0.0, 1.0, 2.0, 3.0])
    std = np.array([1.0, 1.0, 1.0, 1.0])
    lower, upper = gaussian_prediction_interval(mean, std, confidence=0.90)

    assert lower.shape == (4,)
    assert upper.shape == (4,)
    assert np.all(upper > lower)
    assert np.isclose(interval_coverage(mean, lower, upper), 1.0)
    assert mean_interval_width(lower, upper) > 3.0
