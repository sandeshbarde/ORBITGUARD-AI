"""Baseline models for ORBITGUARD AI conjunction risk prediction.

Provides CPU-friendly, lightweight baseline models:
- DummyBaseline: Majority-class / prior-probability baseline.
- RandomForestBaseline: Shallow, bounded-memory Random Forest classifier.
- GradientBoostingBaseline: Histogram-based Gradient Boosting classifier (CPU-first).

All models strictly exclude ``risk`` from input features and expose a unified
``fit`` / ``predict_proba`` / ``predict`` / ``save`` / ``load`` interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier


FORBIDDEN_TARGET_COLUMNS = frozenset({"risk", "high_risk", "label", "target"})


def _validate_features(X: np.ndarray | Any, feature_names: list[str] | None = None) -> np.ndarray:
    """Validate feature matrix and ensure no target/leakage columns are present."""
    if feature_names is not None:
        leaked = [col for col in feature_names if col.lower() in FORBIDDEN_TARGET_COLUMNS]
        if leaked:
            raise ValueError(f"Forbidden target/leakage columns in features: {leaked}")
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape {arr.shape}")
    return arr


@dataclass
class BaselineModelConfig:
    """Configuration for baseline classifiers."""

    random_state: int = 42
    n_jobs: int = -1
    # Random Forest
    rf_n_estimators: int = 100
    rf_max_depth: int = 12
    rf_min_samples_leaf: int = 10
    # HistGradientBoosting (memory-efficient on 8GB RAM)
    hgb_max_iter: int = 150
    hgb_max_depth: int = 6
    hgb_learning_rate: float = 0.08
    hgb_max_leaf_nodes: int = 31


class BaseOrbitGuardModel:
    """Common interface for ORBITGUARD AI classifiers."""

    name: str = "base"

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self.feature_names = feature_names
        self._estimator: Any = None
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseOrbitGuardModel":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        self._estimator.fit(X_arr, y_arr)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before calling predict_proba.")
        X_arr = _validate_features(X, self.feature_names)
        proba = self._estimator.predict_proba(X_arr)
        if proba.shape[1] == 1:
            # Handle degenerate single-class training fold gracefully
            cls = int(self._estimator.classes_[0])
            out = np.zeros((len(X_arr), 2), dtype=np.float64)
            out[:, cls] = 1.0
            return out
        return proba

    def predict_positive_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(y=1 | x) as a 1D array."""
        return self.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_positive_proba(X) >= threshold).astype(np.int64)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path, compress=3)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "BaseOrbitGuardModel":
        return joblib.load(Path(path))


class DummyBaseline(BaseOrbitGuardModel):
    """Stratified/prior-probability dummy baseline."""

    name = "dummy_baseline"

    def __init__(
        self,
        strategy: str = "prior",
        random_state: int = 42,
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__(feature_names=feature_names)
        self._estimator = DummyClassifier(strategy=strategy, random_state=random_state)


class RandomForestBaseline(BaseOrbitGuardModel):
    """CPU-friendly Random Forest baseline with bounded depth for 8GB RAM."""

    name = "random_forest_baseline"

    def __init__(
        self,
        config: BaselineModelConfig | None = None,
        class_weight: str | dict[int, float] | None = "balanced_subsample",
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__(feature_names=feature_names)
        cfg = config or BaselineModelConfig()
        self.config = cfg
        self._estimator = RandomForestClassifier(
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            class_weight=class_weight,
            n_jobs=cfg.n_jobs,
            random_state=cfg.random_state,
        )


class GradientBoostingBaseline(BaseOrbitGuardModel):
    """Histogram-based Gradient Boosting baseline (fast, low-memory on CPU)."""

    name = "gradient_boosting_baseline"

    def __init__(
        self,
        config: BaselineModelConfig | None = None,
        class_weight: str | dict[int, float] | None = "balanced",
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__(feature_names=feature_names)
        cfg = config or BaselineModelConfig()
        self.config = cfg
        self._estimator = HistGradientBoostingClassifier(
            max_iter=cfg.hgb_max_iter,
            max_depth=cfg.hgb_max_depth,
            learning_rate=cfg.hgb_learning_rate,
            max_leaf_nodes=cfg.hgb_max_leaf_nodes,
            class_weight=class_weight,
            random_state=cfg.random_state,
        )


class DummyRiskRegressor:
    """Mean/median DummyRegressor baseline for continuous log-risk (`risk`) prediction."""

    name = "dummy_regressor"

    def __init__(
        self,
        strategy: str = "mean",
        feature_names: list[str] | None = None,
    ) -> None:
        self.feature_names = feature_names
        self._estimator = DummyRegressor(strategy=strategy)
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DummyRiskRegressor":
        X_arr = _validate_features(X, self.feature_names)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        self._estimator.fit(X_arr, y_arr)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("DummyRiskRegressor must be fitted before calling predict.")
        X_arr = _validate_features(X, self.feature_names)
        return self._estimator.predict(X_arr)
