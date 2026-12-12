"""Isolation Forest-based OOD detector for ORBITGUARD AI."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class IsolationForestOOD:
    """CPU-friendly Isolation Forest OOD detector with normalized [0, 1] scores."""

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.05,
        max_samples: int = 256,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.random_state = random_state

        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=1,
        )
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return True if detector has been fitted."""
        return self._is_fitted

    def fit(self, X: np.ndarray) -> "IsolationForestOOD":
        """Fit StandardScaler and IsolationForest on reference data."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least 2 samples.")
        X_scaled = self._scaler.fit_transform(arr)
        self._model.fit(X_scaled)
        self._is_fitted = True
        logger.info("Fitted IsolationForestOOD on %d samples.", arr.shape[0])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return normalized anomaly score in [0, 1] (higher = more anomalous)."""
        if not self._is_fitted:
            raise RuntimeError("IsolationForestOOD must be fitted before scoring.")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        X_scaled = self._scaler.transform(arr)
        # decision_function: >0 for inliers, <0 for outliers
        raw = self._model.decision_function(X_scaled)
        # Map [-0.5, 0.5] -> [1.0, 0.0] smoothly
        return np.clip(0.5 - raw, 0.0, 1.0)
