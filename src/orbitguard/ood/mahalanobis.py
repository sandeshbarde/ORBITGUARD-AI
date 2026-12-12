"""Mahalanobis distance-based OOD detector with covariance conditioning checks."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class MahalanobisOOD:
    """Mahalanobis distance OOD detector on standardized features.

    Fits a StandardScaler and regularized inverse covariance (precision) matrix
    on in-distribution reference data, with explicit covariance conditioning checks.
    """

    def __init__(
        self,
        regularization_eps: float = 1e-6,
        max_condition_number: float = 1e8,
        possible_ood_quantile: float = 0.95,
        high_ood_quantile: float = 0.99,
    ) -> None:
        self.regularization_eps = regularization_eps
        self.max_condition_number = max_condition_number
        self.possible_ood_quantile = possible_ood_quantile
        self.high_ood_quantile = high_ood_quantile

        self._scaler = StandardScaler()
        self._mean: Optional[np.ndarray] = None
        self._precision: Optional[np.ndarray] = None
        self._condition_number: Optional[float] = None
        self._ref_q_possible: float = 0.0
        self._ref_q_high: float = 1.0
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return True if detector has been fitted."""
        return self._is_fitted

    @property
    def condition_number(self) -> Optional[float]:
        """Return condition number of the regularized covariance matrix."""
        return self._condition_number

    def fit(self, X: np.ndarray) -> "MahalanobisOOD":
        """Fit scaler, mean, and regularized precision matrix on reference data."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least 2 samples.")

        X_scaled = self._scaler.fit_transform(arr)
        self._mean = np.mean(X_scaled, axis=0)
        cov = np.cov(X_scaled, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)

        n_features = cov.shape[0]
        cov_reg = cov + self.regularization_eps * np.eye(n_features, dtype=np.float64)
        cond = float(np.linalg.cond(cov_reg))
        if cond > self.max_condition_number:
            logger.warning(
                "Mahalanobis covariance condition number %.2e exceeds %.2e; "
                "increasing diagonal regularization.",
                cond,
                self.max_condition_number,
            )
            cov_reg = cov + (self.regularization_eps * 100.0) * np.eye(
                n_features, dtype=np.float64
            )
            cond = float(np.linalg.cond(cov_reg))

        self._condition_number = cond
        self._precision = np.linalg.pinv(cov_reg)
        self._is_fitted = True

        ref_dists = self.compute_distance(arr)
        self._ref_q_possible = float(np.quantile(ref_dists, self.possible_ood_quantile))
        self._ref_q_high = float(np.quantile(ref_dists, self.high_ood_quantile))
        logger.info(
            "Fitted MahalanobisOOD (features=%d, cond=%.2e, q95=%.3f, q99=%.3f).",
            n_features,
            cond,
            self._ref_q_possible,
            self._ref_q_high,
        )
        return self

    def compute_distance(self, X: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance for each row in X."""
        if not self._is_fitted or self._mean is None or self._precision is None:
            raise RuntimeError("MahalanobisOOD must be fitted before scoring.")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        X_scaled = self._scaler.transform(arr)
        diff = X_scaled - self._mean
        left = diff @ self._precision
        sq_dist = np.sum(left * diff, axis=1)
        return np.sqrt(np.maximum(sq_dist, 0.0))

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return normalized OOD score in [0, 1] based on reference quantiles."""
        dists = self.compute_distance(X)
        denom = max(self._ref_q_high, 1e-9)
        return np.clip(dists / denom, 0.0, 1.0)
