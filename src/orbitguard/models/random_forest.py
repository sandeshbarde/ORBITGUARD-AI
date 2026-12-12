"""CPU-friendly Random Forest regressor for continuous log-risk prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from orbitguard.models.baseline import _validate_features


@dataclass
class RandomForestRegressorConfig:
    """Bounded-memory Random Forest configuration for 8GB RAM."""

    n_estimators: int = 100
    max_depth: int = 12
    min_samples_leaf: int = 10
    n_jobs: int = -1
    random_state: int = 42


class RandomForestRiskRegressor:
    """RandomForestRegressor wrapper for continuous log-risk (`risk`) prediction."""

    name: str = "random_forest_regressor"

    def __init__(
        self,
        config: RandomForestRegressorConfig | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        self.config = config or RandomForestRegressorConfig()
        self.feature_names = feature_names
        self._estimator = RandomForestRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_leaf=self.config.min_samples_leaf,
            n_jobs=self.config.n_jobs,
            random_state=self.config.random_state,
        )
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRiskRegressor":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        self._estimator.fit(X_arr, y_arr)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before calling predict.")
        X_arr = _validate_features(X, self.feature_names)
        return self._estimator.predict(X_arr)

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_prediction, tree_std) across forest estimators."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before calling predict_with_uncertainty.")
        X_arr = _validate_features(X, self.feature_names)
        tree_preds = np.vstack([tree.predict(X_arr) for tree in self._estimator.estimators_])
        return np.mean(tree_preds, axis=0), np.std(tree_preds, axis=0)

    @property
    def feature_importances_(self) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted.")
        return self._estimator.feature_importances_
