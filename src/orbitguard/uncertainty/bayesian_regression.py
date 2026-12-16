"""Bayesian & Bootstrap Uncertainty Regression models for ORBITGUARD AI.

Mathematical Assumptions & Limitations:
1. ``BayesianRidgeUncertaintyRegressor``:
   - Assumes Gaussian observation noise with constant (homoscedastic) variance
     ``sigma_noise^2 = 1 / alpha`` and isotropic Gaussian weight prior ``N(0, lambda^-1 I)``.
   - Total predictive variance at ``x`` is ``var_total(x) = sigma_noise^2 + x^T Sigma_w x``,
     where ``sigma_noise^2`` is the aleatoric component and ``x^T Sigma_w x`` is the
     epistemic (parameter) variance.
   - Limitation: Homoscedastic noise assumption cannot capture input-dependent
     aleatoric variance; nonlinearities are not modeled.

2. ``BootstrapEnsembleUncertaintyRegressor``:
   - Trains ``M`` HistGradientBoostingRegressors on random subsamples of the training
     data (with distinct seeds).
   - Ensemble variance across members ``Var_m(f_m(x))`` estimates **epistemic**
     (model) uncertainty.
   - Aleatoric variance is estimated from out-of-bag / validation residual variance
     (homoscedastic approximation) unless a heteroscedastic head is trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

from orbitguard.models.baseline import _validate_features


@dataclass
class BayesianRidgeConfig:
    max_iter: int = 300
    tol: float = 1e-3
    alpha_1: float = 1e-6
    alpha_2: float = 1e-6
    lambda_1: float = 1e-6
    lambda_2: float = 1e-6


class BayesianRidgeUncertaintyRegressor:
    """BayesianRidge with exact analytical decomposition of epistemic vs aleatoric variance."""

    name = "bayesian_ridge_uncertainty"

    def __init__(
        self,
        config: BayesianRidgeConfig | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        self.config = config or BayesianRidgeConfig()
        self.feature_names = feature_names
        self.scaler = StandardScaler()
        self._estimator = BayesianRidge(
            max_iter=self.config.max_iter,
            tol=self.config.tol,
            alpha_1=self.config.alpha_1,
            alpha_2=self.config.alpha_2,
            lambda_1=self.config.lambda_1,
            lambda_2=self.config.lambda_2,
        )
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianRidgeUncertaintyRegressor":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        X_scaled = self.scaler.fit_transform(X_arr)
        self._estimator.fit(X_scaled, y_arr)
        self.is_fitted = True
        return self

    def predict_decomposed(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean, epistemic_std, aleatoric_std, total_std)."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before prediction.")
        X_arr = _validate_features(X, self.feature_names)
        X_scaled = self.scaler.transform(X_arr)
        mean, total_std = self._estimator.predict(X_scaled, return_std=True)
        aleatoric_var = 1.0 / max(float(self._estimator.alpha_), 1e-12)
        total_var = np.maximum(total_std**2, aleatoric_var)
        epistemic_var = np.maximum(0.0, total_var - aleatoric_var)
        return (
            mean,
            np.sqrt(epistemic_var),
            np.full_like(mean, np.sqrt(aleatoric_var)),
            np.sqrt(total_var),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _, _, _ = self.predict_decomposed(X)
        return mean

    def predict_with_uncertainty(self, X: np.ndarray) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
        """Return the dictionary shape consumed by the model-serving pipeline."""
        mean, epistemic_std, aleatoric_std, total_std = self.predict_decomposed(X)
        z_90 = 1.645
        lower = mean - z_90 * (total_std if total_std is not None else epistemic_std)
        upper = mean + z_90 * (total_std if total_std is not None else epistemic_std)
        return {
            "predicted_log_risk": mean,
            "mean": mean,
            "epistemic_uncertainty": epistemic_std,
            "aleatoric_uncertainty": aleatoric_std,
            "total_uncertainty": total_std,
            "prediction_interval_90": {"lower": lower, "upper": upper},
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out, compress=3)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "BayesianRidgeUncertaintyRegressor":
        return joblib.load(Path(path))


@dataclass
class BootstrapEnsembleConfig:
    n_estimators: int = 10
    subsample_fraction: float = 0.85
    max_iter: int = 120
    max_depth: int = 6
    learning_rate: float = 0.08
    seed: int = 42


class BootstrapEnsembleUncertaintyRegressor:
    """CPU-friendly Bootstrap HistGradientBoosting ensemble for epistemic uncertainty."""

    name = "bootstrap_ensemble_uncertainty"

    def __init__(
        self,
        config: BootstrapEnsembleConfig | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        self.config = config or BootstrapEnsembleConfig()
        self.feature_names = feature_names
        self.members: list[HistGradientBoostingRegressor] = []
        self.residual_std_: float | None = None
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BootstrapEnsembleUncertaintyRegressor":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n = len(X_arr)
        rng = np.random.default_rng(self.config.seed)

        self.members = []
        for idx in range(self.config.n_estimators):
            sub_n = max(1, int(n * self.config.subsample_fraction))
            indices = rng.choice(n, size=sub_n, replace=False)
            reg = HistGradientBoostingRegressor(
                max_iter=self.config.max_iter,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                random_state=self.config.seed + idx * 37,
            )
            reg.fit(X_arr[indices], y_arr[indices])
            self.members.append(reg)

        # Estimate homoscedastic aleatoric residual std on training fit
        preds = np.mean(np.vstack([m.predict(X_arr) for m in self.members]), axis=0)
        self.residual_std_ = float(np.std(y_arr - preds))
        self.is_fitted = True
        return self

    def predict_decomposed(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Return (mean, epistemic_std, aleatoric_std, total_std)."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before prediction.")
        X_arr = _validate_features(X, self.feature_names)
        member_preds = np.vstack([m.predict(X_arr) for m in self.members])
        mean = np.mean(member_preds, axis=0)
        epistemic_std = np.std(member_preds, axis=0)

        if self.residual_std_ is not None:
            aleatoric_std = np.full_like(mean, self.residual_std_)
            total_std = np.sqrt(epistemic_std**2 + aleatoric_std**2)
        else:
            aleatoric_std = None
            total_std = None
        return mean, epistemic_std, aleatoric_std, total_std

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _, _, _ = self.predict_decomposed(X)
        return mean

    def predict_with_uncertainty(self, X: np.ndarray) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
        """Return the dictionary shape consumed by the model-serving pipeline."""
        mean, epistemic_std, aleatoric_std, total_std = self.predict_decomposed(X)
        z_90 = 1.645
        uncertainty = total_std if total_std is not None else epistemic_std
        return {
            "predicted_log_risk": mean,
            "mean": mean,
            "epistemic_uncertainty": epistemic_std,
            "aleatoric_uncertainty": aleatoric_std,
            "total_uncertainty": total_std,
            "prediction_interval_90": {
                "lower": mean - z_90 * uncertainty,
                "upper": mean + z_90 * uncertainty,
            },
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out, compress=3)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "BootstrapEnsembleUncertaintyRegressor":
        return joblib.load(Path(path))
