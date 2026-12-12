"""Probabilistic & Bayesian-inspired models for ORBITGUARD AI.

Provides CPU-first, defensible probabilistic prediction with explicit
documentation of approximations:

1. ``DeepEnsembleClassifier`` (Bootstrap / Multi-Seed HistGradientBoosting Ensemble):
   Trains ``M`` independent probabilistic classifiers with different random seeds
   and bootstrap/subsampled data. Approximates a Bayesian posterior over functions
   (Lakshminarayanan et al., 2017) on tabular conjunction data without requiring
   GPU-heavy MCMC or variational neural networks.

2. ``BayesianLogisticApproximation``:
   L2-regularized Logistic Regression with Laplace-style diagonal Hessian
   approximation around the MAP estimate. Provides analytical posterior
   predictive variance in logit space and probit-approximated probabilities
   (MacKay, 1992).

Note: Uncalibrated raw probabilities from any model MUST NOT be claimed as
calibrated until evaluated on event-separated validation data via ``calibration.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import StandardScaler

from orbitguard.models.baseline import _validate_features


@dataclass
class EnsembleConfig:
    """Configuration for the CPU-friendly Bootstrap/Seed Ensemble."""

    n_members: int = 5
    max_iter: int = 120
    max_depth: int = 6
    learning_rate: float = 0.08
    subsample_fraction: float = 0.85
    base_seed: int = 42


class DeepEnsembleClassifier:
    """Multi-seed / bootstrap ensemble of HistGradientBoostingClassifiers.

    Approximation notes:
    - Each member is fitted on a stratified/random subsample of size
      ``subsample_fraction * N`` with a distinct random seed.
    - Predictive probability is the uniform mixture mean across ``M`` members:
      ``p(y=1|x) = (1/M) * sum_m p_m(y=1|x)``.
    - Member-level probabilities are exposed via ``predict_member_probas`` so
      ``uncertainty.py`` can decompose total predictive entropy into aleatoric
      (expected member entropy) and epistemic (Jensen-Shannon / mutual information)
      components.
    """

    name = "bayesian_ensemble"

    def __init__(
        self,
        config: EnsembleConfig | None = None,
        class_weight: str | None = "balanced",
        feature_names: list[str] | None = None,
    ) -> None:
        self.config = config or EnsembleConfig()
        self.class_weight = class_weight
        self.feature_names = feature_names
        self.members: list[HistGradientBoostingClassifier] = []
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DeepEnsembleClassifier":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        n_samples = len(X_arr)
        rng = np.random.default_rng(self.config.base_seed)

        self.members = []
        for idx in range(self.config.n_members):
            seed = self.config.base_seed + idx * 101
            if self.config.subsample_fraction < 1.0:
                sub_size = max(1, int(n_samples * self.config.subsample_fraction))
                indices = rng.choice(n_samples, size=sub_size, replace=False)
                X_sub, y_sub = X_arr[indices], y_arr[indices]
            else:
                X_sub, y_sub = X_arr, y_arr

            clf = HistGradientBoostingClassifier(
                max_iter=self.config.max_iter,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                class_weight=self.class_weight,
                random_state=seed,
            )
            clf.fit(X_sub, y_sub)
            self.members.append(clf)

        self.is_fitted = True
        return self

    def predict_member_probas(self, X: np.ndarray) -> np.ndarray:
        """Return member positive-class probabilities of shape (n_members, n_samples)."""
        if not self.is_fitted:
            raise RuntimeError("DeepEnsembleClassifier must be fitted before prediction.")
        X_arr = _validate_features(X, self.feature_names)
        member_probs = []
        for clf in self.members:
            proba = clf.predict_proba(X_arr)
            if proba.shape[1] == 1:
                cls = int(clf.classes_[0])
                p1 = np.full(len(X_arr), float(cls), dtype=np.float64)
            else:
                p1 = proba[:, 1]
            member_probs.append(p1)
        return np.vstack(member_probs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return mixture-averaged [P(y=0|x), P(y=1|x)] of shape (n_samples, 2)."""
        member_p1 = self.predict_member_probas(X)
        mean_p1 = np.mean(member_p1, axis=0)
        mean_p1 = np.clip(mean_p1, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - mean_p1, mean_p1])

    def predict_positive_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_positive_proba(X) >= threshold).astype(np.int64)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path, compress=3)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "DeepEnsembleClassifier":
        return joblib.load(Path(path))


class BayesianLogisticApproximation:
    """Laplace-approximated Bayesian Logistic Regression (diagonal Hessian).

    Approximation notes:
    - Fits an L2-regularized LogisticRegression (MAP estimate ``w_map``) on
      standardized features.
    - Approximates the posterior covariance ``Sigma`` as diagonal:
      ``diag(Sigma) = 1 / (prior_precision + sum_i p_i(1-p_i) x_{i,j}^2)``.
    - Predictive logit variance: ``sigma_a^2(x) = x^T Sigma x``.
    - Probit approximation for marginal predictive probability:
      ``p(y=1|x) = sigmoid(mu_a / sqrt(1 + (pi / 8) * sigma_a^2))``.
    """

    name = "bayesian_logistic_laplace"

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 500,
        random_state: int = 42,
        feature_names: list[str] | None = None,
    ) -> None:
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.feature_names = feature_names
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=C, max_iter=max_iter, random_state=random_state, solver="lbfgs"
        )
        self.diag_cov_: np.ndarray | None = None
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianLogisticApproximation":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        X_scaled = self.scaler.fit_transform(X_arr)
        self.clf.fit(X_scaled, y_arr)

        p_train = self.clf.predict_proba(X_scaled)[:, 1]
        weights = p_train * (1.0 - p_train)
        prior_precision = 1.0 / max(self.C, 1e-6)
        # Diagonal of Hessian: prior_precision + sum_i w_i * x_ij^2
        hessian_diag = prior_precision + np.sum((X_scaled**2) * weights[:, None], axis=0)
        self.diag_cov_ = 1.0 / np.maximum(hessian_diag, 1e-8)
        self.is_fitted = True
        return self

    def predict_logit_stats(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (logit_mean, logit_variance) for each sample."""
        if not self.is_fitted or self.diag_cov_ is None:
            raise RuntimeError("BayesianLogisticApproximation must be fitted first.")
        X_arr = _validate_features(X, self.feature_names)
        X_scaled = self.scaler.transform(X_arr)
        mu_a = self.clf.decision_function(X_scaled)
        var_a = np.sum((X_scaled**2) * self.diag_cov_[None, :], axis=1)
        return mu_a, var_a

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        mu_a, var_a = self.predict_logit_stats(X)
        kappa = 1.0 / np.sqrt(1.0 + (np.pi / 8.0) * var_a)
        p1 = expit(mu_a * kappa)
        p1 = np.clip(p1, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p1, p1])

    def predict_positive_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_positive_proba(X) >= threshold).astype(np.int64)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path, compress=3)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "BayesianLogisticApproximation":
        return joblib.load(Path(path))


class BayesianRidgeRiskRegressor:
    """BayesianRidge regression with analytical predictive std for continuous log-risk."""

    name = "bayesian_ridge_regressor"

    def __init__(
        self,
        max_iter: int = 300,
        feature_names: list[str] | None = None,
    ) -> None:
        self.feature_names = feature_names
        self.scaler = StandardScaler()
        self._estimator = BayesianRidge(max_iter=max_iter)
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianRidgeRiskRegressor":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        X_scaled = self.scaler.fit_transform(X_arr)
        self._estimator.fit(X_scaled, y_arr)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _ = self.predict_with_uncertainty(X)
        return mean

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (predictive_mean, predictive_std) from BayesianRidge."""
        if not self.is_fitted:
            raise RuntimeError("BayesianRidgeRiskRegressor must be fitted first.")
        X_arr = _validate_features(X, self.feature_names)
        X_scaled = self.scaler.transform(X_arr)
        mean, std = self._estimator.predict(X_scaled, return_std=True)
        return mean, std
