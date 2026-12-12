"""CPU-friendly HistGradientBoosting regressor for continuous log-risk prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from orbitguard.models.baseline import _validate_features


@dataclass
class GradientBoostingRegressorConfig:
    """Memory-efficient HistGradientBoostingRegressor configuration."""

    max_iter: int = 150
    max_depth: int = 6
    learning_rate: float = 0.08
    max_leaf_nodes: int = 31
    random_state: int = 42


class GradientBoostingRiskRegressor:
    """HistGradientBoostingRegressor wrapper for continuous log-risk (`risk`) prediction."""

    name: str = "gradient_boosting_regressor"

    def __init__(
        self,
        config: GradientBoostingRegressorConfig | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        self.config = config or GradientBoostingRegressorConfig()
        self.feature_names = feature_names
        self._estimator = HistGradientBoostingRegressor(
            max_iter=self.config.max_iter,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            max_leaf_nodes=self.config.max_leaf_nodes,
            random_state=self.config.random_state,
        )
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRiskRegressor":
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
