"""Unified Out-of-Distribution (OOD) detector for ORBITGUARD AI."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from orbitguard.ood.isolation_forest import IsolationForestOOD
from orbitguard.ood.mahalanobis import MahalanobisOOD

logger = logging.getLogger(__name__)


class OODStatus(str, Enum):
    """Standardized OOD status values."""

    IN_DISTRIBUTION = "IN_DISTRIBUTION"
    POSSIBLE_OOD = "POSSIBLE_OOD"
    HIGH_OOD = "HIGH_OOD"
    NOT_EVALUATED = "NOT_EVALUATED"


class UnifiedOODDetector:
    """Combines Mahalanobis distance, Isolation Forest, and feature z-scores.

    Note: OOD scores are NOT calibrated probabilities of prediction error.
    """

    def __init__(
        self,
        possible_ood_threshold: float = 0.50,
        high_ood_threshold: float = 0.80,
        zscore_feature_threshold: float = 3.0,
        mahalanobis: Optional[MahalanobisOOD] = None,
        isolation_forest: Optional[IsolationForestOOD] = None,
    ) -> None:
        self.possible_ood_threshold = possible_ood_threshold
        self.high_ood_threshold = high_ood_threshold
        self.zscore_feature_threshold = zscore_feature_threshold
        self.mahalanobis = mahalanobis or MahalanobisOOD()
        self.isolation_forest = isolation_forest or IsolationForestOOD()

        self._feature_names: List[str] = []
        self._ref_mean: Optional[np.ndarray] = None
        self._ref_std: Optional[np.ndarray] = None
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return True if detector has been fitted."""
        return self._is_fitted

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "UnifiedOODDetector":
        """Fit Mahalanobis, IsolationForest, and per-feature z-score stats."""
        if isinstance(X, pd.DataFrame):
            self._feature_names = list(X.columns)
            arr = X.to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            self._feature_names = (
                list(feature_names)
                if feature_names is not None
                else [f"f_{i}" for i in range(arr.shape[1])]
            )

        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("Reference data X must be 2D with at least 2 rows.")

        self._ref_mean = np.nanmean(arr, axis=0)
        self._ref_std = np.maximum(np.nanstd(arr, axis=0), 1e-9)

        self.mahalanobis.fit(arr)
        self.isolation_forest.fit(arr)
        self._is_fitted = True
        return self

    def evaluate_sample(self, x: np.ndarray | pd.Series | pd.DataFrame) -> Dict[str, Any]:
        """Evaluate a single CDM sample and return structured OOD dictionary."""
        if not self._is_fitted or self._ref_mean is None or self._ref_std is None:
            return {
                "ood_status": OODStatus.NOT_EVALUATED.value,
                "ood_score": None,
                "detected_features": [],
                "distribution_shift": "not_evaluated",
                "prediction_reliability": "unknown",
                "recommended_action": "Fit OOD detector on reference data before evaluation.",
            }

        if isinstance(x, pd.DataFrame):
            arr = x.iloc[[0]].to_numpy(dtype=np.float64)
        elif isinstance(x, pd.Series):
            arr = x.to_numpy(dtype=np.float64).reshape(1, -1)
        else:
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

        if not np.all(np.isfinite(arr)):
            return {
                "ood_status": OODStatus.NOT_EVALUATED.value,
                "ood_score": None,
                "detected_features": [],
                "distribution_shift": "non_finite_input",
                "prediction_reliability": "low",
                "recommended_action": "Input contains NaN/Inf; impute or inspect CDM before trusting prediction.",
            }

        m_score = float(self.mahalanobis.score(arr)[0])
        if_score = float(self.isolation_forest.score(arr)[0])
        ood_score = float(0.5 * (m_score + if_score))

        zscores = np.abs((arr[0] - self._ref_mean) / self._ref_std)
        detected_features = [
            name
            for name, z in zip(self._feature_names, zscores)
            if z >= self.zscore_feature_threshold
        ]

        if ood_score >= self.high_ood_threshold:
            status = OODStatus.HIGH_OOD.value
            reliability = "low"
            shift = "significant"
            action = "Flag for human review; do not rely on automated risk estimate."
        elif ood_score >= self.possible_ood_threshold:
            status = OODStatus.POSSIBLE_OOD.value
            reliability = "moderate"
            shift = "moderate"
            action = "Review flagged features and uncertainty intervals."
        else:
            status = OODStatus.IN_DISTRIBUTION.value
            reliability = "normal"
            shift = "none"
            action = "Proceed with standard uncertainty-aware review."

        return {
            "ood_status": status,
            "ood_score": round(ood_score, 4),
            "detected_features": detected_features,
            "distribution_shift": shift,
            "prediction_reliability": reliability,
            "recommended_action": action,
        }

    def evaluate_batch(self, X: np.ndarray | pd.DataFrame) -> List[Dict[str, Any]]:
        """Evaluate a batch of CDM samples."""
        n = len(X)
        if isinstance(X, pd.DataFrame):
            return [self.evaluate_sample(X.iloc[[i]]) for i in range(n)]
        arr = np.asarray(X, dtype=np.float64)
        return [self.evaluate_sample(arr[i]) for i in range(n)]
