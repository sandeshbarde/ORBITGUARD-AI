"""Bayesian Uncertainty Estimation package for ORBITGUARD AI (Module 1)."""

from orbitguard.uncertainty.aleatoric import estimate_homoscedastic_aleatoric_std
from orbitguard.uncertainty.bayesian_regression import (
    BayesianRidgeConfig,
    BayesianRidgeUncertaintyRegressor,
    BootstrapEnsembleConfig,
    BootstrapEnsembleUncertaintyRegressor,
)
from orbitguard.uncertainty.epistemic import (
    compute_bayesian_epistemic_std,
    compute_ensemble_epistemic_std,
)
from orbitguard.uncertainty.prediction_intervals import gaussian_prediction_interval
from orbitguard.uncertainty.predictive_distribution import (
    PredictiveDistribution,
    empty_uncertainty_record,
)
from orbitguard.uncertainty.uncertainty_metrics import (
    gaussian_nll,
    interval_coverage,
    mean_interval_width,
)

__all__ = [
    "BayesianRidgeConfig",
    "BayesianRidgeUncertaintyRegressor",
    "BootstrapEnsembleConfig",
    "BootstrapEnsembleUncertaintyRegressor",
    "compute_bayesian_epistemic_std",
    "compute_ensemble_epistemic_std",
    "estimate_homoscedastic_aleatoric_std",
    "gaussian_prediction_interval",
    "PredictiveDistribution",
    "empty_uncertainty_record",
    "gaussian_nll",
    "interval_coverage",
    "mean_interval_width",
]
