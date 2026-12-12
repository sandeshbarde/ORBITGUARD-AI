"""Probability calibration & reliability evaluation for ORBITGUARD AI.

Implements:
- ``expected_calibration_error`` (ECE) and ``maximum_calibration_error`` (MCE)
- ``reliability_diagram_data`` for plotting/reporting binned confidence vs accuracy
- ``ProbabilityCalibrator`` supporting Platt scaling (sigmoid), Isotonic regression,
  and Split Conformal Prediction sets/p-values on event-separated validation data.

Important: Never claim a model is calibrated until ECE and reliability
diagrams have been evaluated on held-out event-separated validation/test data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


CalibrationMethod = Literal["platt", "isotonic"]


@dataclass
class ReliabilityData:
    """Binned reliability diagram statistics."""

    bin_edges: np.ndarray
    bin_confidences: np.ndarray
    bin_accuracies: np.ndarray
    bin_counts: np.ndarray
    ece: float
    mce: float


def compute_reliability_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> ReliabilityData:
    """Compute ECE, MCE, and binned reliability curve data."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_confs = np.zeros(n_bins, dtype=np.float64)
    bin_accs = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    n_total = len(y_t)
    ece = 0.0
    mce = 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        count = int(np.sum(mask))
        bin_counts[i] = count
        if count > 0:
            conf = float(np.mean(y_p[mask]))
            acc = float(np.mean(y_t[mask]))
            bin_confs[i] = conf
            bin_accs[i] = acc
            gap = abs(acc - conf)
            ece += (count / max(n_total, 1)) * gap
            mce = max(mce, gap)

    return ReliabilityData(
        bin_edges=bin_edges,
        bin_confidences=bin_confs,
        bin_accuracies=bin_accs,
        bin_counts=bin_counts,
        ece=float(ece),
        mce=float(mce),
    )


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Return Expected Calibration Error (ECE)."""
    return compute_reliability_data(y_true, y_prob, n_bins=n_bins).ece


class ProbabilityCalibrator:
    """Post-hoc probability calibrator fitted on event-separated validation data."""

    def __init__(self, method: CalibrationMethod = "isotonic") -> None:
        if method not in ("platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method: CalibrationMethod = method
        self._calibrator: LogisticRegression | IsotonicRegression | None = None
        self.is_fitted: bool = False

    def fit(self, y_prob_val: np.ndarray, y_val: np.ndarray) -> "ProbabilityCalibrator":
        """Fit calibrator on validation probabilities and binary labels."""
        probs = np.clip(np.asarray(y_prob_val, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
        labels = np.asarray(y_val, dtype=np.int64).ravel()

        if self.method == "platt":
            logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
            lr.fit(logits, labels)
            self._calibrator = lr
        else:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(probs, labels)
            self._calibrator = iso

        self.is_fitted = True
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Transform raw positive-class probabilities into calibrated probabilities."""
        if not self.is_fitted or self._calibrator is None:
            raise RuntimeError("ProbabilityCalibrator must be fitted before transform.")
        probs = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
        if self.method == "platt":
            logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)
            return self._calibrator.predict_proba(logits)[:, 1]
        return self._calibrator.transform(probs)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path, compress=3)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "ProbabilityCalibrator":
        return joblib.load(Path(path))


class SplitConformalClassifier:
    """Distribution-free split conformal prediction for binary conjunction risk.

    Computes non-conformity scores ``s_i = 1 - p(y_i | x_i)`` on a held-out
    calibration split and produces prediction sets ``{0}``, ``{1}``, ``{0, 1}``,
    or ``empty`` with finite-sample coverage guarantee ``>= 1 - alpha`` under
    exchangeability.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.q_hat_: float | None = None

    def fit(self, y_prob_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformalClassifier":
        probs = np.clip(np.asarray(y_prob_cal, dtype=np.float64).ravel(), 0.0, 1.0)
        labels = np.asarray(y_cal, dtype=np.int64).ravel()
        p_true = np.where(labels == 1, probs, 1.0 - probs)
        scores = 1.0 - p_true
        n = len(scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(n, 1))
        self.q_hat_ = float(np.quantile(scores, q_level, method="higher"))
        return self

    def predict_sets(self, y_prob: np.ndarray) -> np.ndarray:
        """Return boolean array of shape (n_samples, 2) for class inclusion [in_0, in_1]."""
        if self.q_hat_ is None:
            raise RuntimeError("SplitConformalClassifier must be fitted first.")
        probs = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
        in_0 = (1.0 - (1.0 - probs)) <= self.q_hat_  # score for class 0 is probs
        in_1 = (1.0 - probs) <= self.q_hat_          # score for class 1 is 1 - probs
        return np.column_stack([in_0, in_1])
