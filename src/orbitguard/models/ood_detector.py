"""Out-of-distribution (OOD) detection and abstention support for ORBITGUARD AI.

Flags conjunctions that fall outside the training distribution using:
1. ``IsolationForest`` anomaly score on standardized features (CPU-friendly).
2. Feature-range / Mahalanobis-style z-score distance check.

Supports abstention when a sample is flagged as OOD so operators are warned
rather than given overconfident risk probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


@dataclass
class OODResult:
    """Per-sample OOD detection output."""

    is_ood: np.ndarray
    anomaly_score: np.ndarray
    max_z_score: np.ndarray


class OODDetector:
    """Lightweight CPU-first OOD detector combining IsolationForest and z-score bounds."""

    def __init__(
        self,
        contamination: float = 0.02,
        z_threshold: float = 6.0,
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self.z_threshold = z_threshold
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.iforest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray) -> "OODDetector":
        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler.fit_transform(X_arr)
        self.iforest.fit(X_scaled)
        self.is_fitted = True
        return self

    def score(self, X: np.ndarray) -> OODResult:
        """Return OOD flags, IsolationForest anomaly scores, and max |z-score|."""
        if not self.is_fitted:
            raise RuntimeError("OODDetector must be fitted before calling score.")
        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler.transform(X_arr)
        # IsolationForest: -1 for outliers, 1 for inliers; decision_function < 0 => outlier
        if_preds = self.iforest.predict(X_scaled)
        anomaly_scores = -self.iforest.decision_function(X_scaled)
        max_z = np.max(np.abs(X_scaled), axis=1)
        is_ood = (if_preds == -1) | (max_z > self.z_threshold)
        return OODResult(
            is_ood=is_ood,
            anomaly_score=anomaly_scores,
            max_z_score=max_z,
        )

    def detect(self, X: np.ndarray) -> list[dict[str, object]]:
        """Return per-sample OOD status dictionaries for API/pipeline consumers."""
        result = self.score(X)
        statuses = []
        for is_ood, anomaly_score, max_z in zip(
            result.is_ood,
            result.anomaly_score,
            result.max_z_score,
        ):
            statuses.append(
                {
                    "ood_status": "HIGH_OOD" if bool(is_ood) else "IN_DISTRIBUTION",
                    "is_ood": bool(is_ood),
                    "anomaly_score": float(anomaly_score),
                    "max_z_score": float(max_z),
                }
            )
        return statuses

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary OOD flags: 1 for OOD and 0 for in-distribution."""
        return self.score(X).is_ood.astype(np.int8)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path, compress=3)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "OODDetector":
        return joblib.load(Path(path))
