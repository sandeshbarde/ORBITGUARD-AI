"""Unit tests for orbitguard.uncertainty (epistemic, aleatoric, predictive_distribution, metrics)."""

from __future__ import annotations

import numpy as np

from orbitguard.uncertainty.aleatoric import estimate_homoscedastic_aleatoric_std
from orbitguard.uncertainty.epistemic import compute_ensemble_epistemic_std
from orbitguard.uncertainty.predictive_distribution import (
    PredictiveDistribution,
    empty_uncertainty_record,
)
from orbitguard.uncertainty.uncertainty_metrics import gaussian_nll


def test_epistemic_and_aleatoric_helpers() -> None:
    """Epistemic std from ensemble and homoscedastic aleatoric std work."""
    member_preds = np.array([[1.0, 2.0], [1.2, 2.4], [0.8, 1.6]])
    epi = compute_ensemble_epistemic_std(member_preds)
    assert epi.shape == (2,)
    assert np.all(epi > 0.0)

    ale = estimate_homoscedastic_aleatoric_std(np.array([0.1, -0.1, 0.2, -0.2]), np.zeros(4))
    assert ale > 0.0


def test_predictive_distribution_structured_records() -> None:
    """PredictiveDistribution.to_structured_records and empty_uncertainty_record match schema."""
    dist = PredictiveDistribution(
        mean=np.array([-5.5]),
        epistemic_std=np.array([0.1]),
        aleatoric_std=np.array([0.2]),
        total_std=np.array([np.sqrt(0.05)]),
    )
    records = dist.to_structured_records()
    assert len(records) == 1
    rec = records[0]
    assert "predicted_log_risk" in rec
    assert "prediction_interval_90" in rec
    assert "lower" in rec["prediction_interval_90"]

    empty = empty_uncertainty_record()
    assert empty["predicted_log_risk"] is None
    assert empty["uncertainty_status"] == "not_evaluated"


def test_gaussian_nll() -> None:
    """Gaussian NLL returns finite scalar."""
    nll = gaussian_nll(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([0.5, 0.5]))
    assert np.isfinite(nll)
