"""Unit tests for orbitguard.uncertainty.bayesian_regression."""

from __future__ import annotations

import numpy as np

from orbitguard.uncertainty.bayesian_regression import (
    BayesianRidgeUncertaintyRegressor,
    BootstrapEnsembleUncertaintyRegressor,
)


def _make_regression_data(n: int = 80, d: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = -6.0 + 0.8 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(scale=0.1, size=n)
    return X, y


def test_bayesian_ridge_uncertainty_regressor() -> None:
    """BayesianRidgeUncertaintyRegressor fits and returns predictive distribution."""
    X, y = _make_regression_data()
    model = BayesianRidgeUncertaintyRegressor()
    model.fit(X, y)
    dist = model.predict_decomposed(X[:10])
    assert dist.mean.shape == (10,)
    assert dist.epistemic_std.shape == (10,)
    assert dist.aleatoric_std.shape == (10,)
    assert dist.total_std.shape == (10,)
    assert np.all(dist.total_std >= 0.0)


def test_bootstrap_ensemble_uncertainty_regressor() -> None:
    """BootstrapEnsembleUncertaintyRegressor fits and returns predictive distribution."""
    X, y = _make_regression_data()
    model = BootstrapEnsembleUncertaintyRegressor()
    model.fit(X, y)
    dist = model.predict_decomposed(X[:10])
    assert dist.mean.shape == (10,)
    assert np.all(dist.epistemic_std >= 0.0)
