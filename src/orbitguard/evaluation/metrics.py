"""Evaluation metrics for ORBITGUARD AI collision risk and uncertainty models.

This module implements regression, ranking, probabilistic calibration,
prediction-interval, out-of-distribution (OOD) detection, and decision-regret
metrics tailored to spacecraft conjunction assessment (e.g. ESA Collision
Avoidance Challenge).

Each metric includes documentation explaining why it is appropriate for
orbital collision-risk modeling:
- **MAE & RMSE**: Measure point-prediction accuracy on log10(Pc) or risk
  scores; MAE captures typical error without over-weighting rare extreme
  conjunctions, while RMSE penalizes large misses on high-risk events.
- **R^2**: Quantifies variance explained relative to a constant baseline.
- **Spearman Rank Correlation**: Evaluates monotonic ordering of conjunction
  events, which is critical when operators prioritize high-risk events in a
  triage queue regardless of monotonic scale distortions.
- **ECE, Brier Score, LogLoss**: Assess probabilistic calibration and
  sharpness for binary high-risk/actionable-event classification (e.g. Pc >= 1e-4).
- **Prediction Interval Coverage & Width**: Verify whether uncertainty
  intervals (e.g. 90% or 95% nominal coverage) actually contain true outcomes
  while remaining narrow enough to be operationally useful.
- **OOD AUROC**: Measures how well the OOD detector separates nominal
  conjunctions from anomalous/shifted regimes where predictions should be
  flagged or abstained.
- **Decision Regret**: Quantifies the expected cost penalty of acting on
  model-predicted collision probabilities versus an oracle knowing the true
  risk, directly linking model quality to maneuver decision-making.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MetricSummary:
    """Container for computed evaluation metrics and metadata."""

    regression: Dict[str, float]
    calibration: Dict[str, float]
    intervals: Dict[str, float]
    ood: Dict[str, float]
    decision: Dict[str, float]

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """Convert the metric summary to a nested dictionary."""
        return {
            "regression": dict(self.regression),
            "calibration": dict(self.calibration),
            "intervals": dict(self.intervals),
            "ood": dict(self.ood),
            "decision": dict(self.decision),
        }


def _validate_1d_arrays(*arrays: Sequence[float], names: Sequence[str]) -> list[np.ndarray]:
    """Validate that input sequences are 1D, non-empty, and of equal length."""
    converted = [np.asarray(arr, dtype=float).ravel() for arr in arrays]
    if any(arr.size == 0 for arr in converted):
        raise ValueError(f"Empty input array encountered among {list(names)}.")
    lengths = {arr.size for arr in converted}
    if len(lengths) != 1:
        raise ValueError(
            f"Mismatched array lengths for {list(names)}: {[arr.size for arr in converted]}."
        )
    return converted


def compute_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Mean Absolute Error (MAE).

    Appropriate for collision-risk regression because it measures typical
    prediction error in the target's native units (e.g. log10(Pc)) without
    disproportionate sensitivity to rare extreme outliers.
    """
    yt, yp = _validate_1d_arrays(y_true, y_pred, names=("y_true", "y_pred"))
    return float(mean_absolute_error(yt, yp))


def compute_rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Root Mean Squared Error (RMSE).

    Appropriate because large errors on high-risk conjunctions carry
    quadratic penalty, highlighting models that miss severe events.
    """
    yt, yp = _validate_1d_arrays(y_true, y_pred, names=("y_true", "y_pred"))
    return float(np.sqrt(mean_squared_error(yt, yp)))


def compute_r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Coefficient of Determination (R^2).

    Appropriate for summarizing how much variance in conjunction risk is
    explained beyond a constant mean predictor.
    """
    yt, yp = _validate_1d_arrays(y_true, y_pred, names=("y_true", "y_pred"))
    if np.allclose(yt, yt[0]):
        logger.warning("y_true has zero variance; returning 0.0 for R^2.")
        return 0.0
    return float(r2_score(yt, yp))


def compute_spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient.

    Appropriate because spacecraft operators triage conjunctions by relative
    risk ranking; Spearman measures monotonic ordering independientemente of
    nonlinear scaling.
    """
    yt, yp = _validate_1d_arrays(y_true, y_pred, names=("y_true", "y_pred"))
    if np.allclose(yt, yt[0]) or np.allclose(yp, yp[0]):
        logger.warning("Constant input in Spearman calculation; returning 0.0.")
        return 0.0
    corr, _ = stats.spearmanr(yt, yp)
    return float(0.0 if np.isnan(corr) else corr)


def compute_ece(
    y_true_binary: Sequence[int | float],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width probability bins.

    Appropriate because operators rely on predicted probabilities (e.g.
    P(high_risk)) to match empirical frequencies before committing to
    expensive collision-avoidance maneuvers.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    yt, yp = _validate_1d_arrays(y_true_binary, y_prob, names=("y_true_binary", "y_prob"))
    yp = np.clip(yp, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= low) & (yp <= high)
        else:
            mask = (yp >= low) & (yp < high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(yp[mask]))
            avg_acc = float(np.mean(yt[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier_score(
    y_true_binary: Sequence[int | float],
    y_prob: Sequence[float],
) -> float:
    """Compute Brier score for binary high-risk event probabilities.

    Appropriate as a proper scoring rule that jointly rewards calibration and
    sharpness of probabilistic risk forecasts.
    """
    yt, yp = _validate_1d_arrays(y_true_binary, y_prob, names=("y_true_binary", "y_prob"))
    yp = np.clip(yp, 0.0, 1.0)
    return float(brier_score_loss(yt, yp))


def compute_log_loss(
    y_true_binary: Sequence[int | float],
    y_prob: Sequence[float],
    eps: float = 1e-15,
) -> float:
    """Compute binary cross-entropy (LogLoss).

    Appropriate because it heavily penalizes confident-but-wrong risk
    predictions, which is vital in safety-critical conjunction screening.
    """
    yt, yp = _validate_1d_arrays(y_true_binary, y_prob, names=("y_true_binary", "y_prob"))
    yp = np.clip(yp, eps, 1.0 - eps)
    return float(log_loss(yt, yp, labels=[0, 1]))


def compute_prediction_interval_metrics(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    nominal_coverage: Optional[float] = None,
) -> Dict[str, float]:
    """Compute empirical prediction interval coverage, mean width, and coverage gap.

    Appropriate because uncertainty estimates are only trustworthy if empirical
    coverage matches the nominal level (e.g. 90%) without producing trivially
    wide intervals.
    """
    yt, lo, hi = _validate_1d_arrays(
        y_true, lower, upper, names=("y_true", "lower", "upper")
    )
    if np.any(lo > hi):
        raise ValueError("Lower bound exceeds upper bound in prediction intervals.")
    covered = (yt >= lo) & (yt <= hi)
    coverage = float(np.mean(covered))
    mean_width = float(np.mean(hi - lo))
    result: Dict[str, float] = {
        "coverage": coverage,
        "mean_width": mean_width,
    }
    if nominal_coverage is not None:
        result["coverage_gap"] = float(coverage - nominal_coverage)
    return result


def compute_ood_auroc(
    is_ood: Sequence[int | bool],
    ood_scores: Sequence[float],
) -> float:
    """Compute AUROC for out-of-distribution (OOD) detection.

    Appropriate because ORBITGUARD AI must flag anomalous or shifted
    conjunction regimes where model predictions are unreliable and should
    trigger operator caution or abstention.
    """
    labels, scores = _validate_1d_arrays(is_ood, ood_scores, names=("is_ood", "ood_scores"))
    unique = np.unique(labels)
    if unique.size < 2:
        logger.warning("OOD labels contain only one class; returning 0.5 for AUROC.")
        return 0.5
    return float(roc_auc_score(labels, scores))


def compute_decision_regret(
    pc_true: Sequence[float],
    pc_pred: Sequence[float],
    cost_collision: float = 1e6,
    cost_maneuver: float = 1e3,
    cost_mission: float = 5e2,
    pc_reduction_factor: float = 0.01,
) -> Dict[str, float]:
    """Compute expected decision regret for binary maneuver vs no-action decisions.

    Compares the realized cost J(a_pred) of choosing action a_pred based on
    `pc_pred` against the oracle action a_opt chosen with `pc_true`:
        J(no_action) = Cc * Pc
        J(maneuver)  = Cc * (Pc * pc_reduction_factor) + Cm + Cmission

    Appropriate because it directly translates prediction errors into
    operational mission/safety cost rather than treating all errors equally.
    """
    pt, pp = _validate_1d_arrays(pc_true, pc_pred, names=("pc_true", "pc_pred"))
    pt = np.clip(pt, 0.0, 1.0)
    pp = np.clip(pp, 0.0, 1.0)

    maneuver_fixed_cost = cost_maneuver + cost_mission

    # Predicted decision: maneuver if J_pred(maneuver) < J_pred(no_action)
    j_pred_no_action = cost_collision * pp
    j_pred_maneuver = cost_collision * (pp * pc_reduction_factor) + maneuver_fixed_cost
    pred_maneuver = j_pred_maneuver < j_pred_no_action

    # True costs of no_action vs maneuver
    j_true_no_action = cost_collision * pt
    j_true_maneuver = cost_collision * (pt * pc_reduction_factor) + maneuver_fixed_cost

    realized_cost = np.where(pred_maneuver, j_true_maneuver, j_true_no_action)
    oracle_cost = np.minimum(j_true_no_action, j_true_maneuver)
    regret = realized_cost - oracle_cost

    return {
        "mean_regret": float(np.mean(regret)),
        "max_regret": float(np.max(regret)),
        "total_regret": float(np.sum(regret)),
        "maneuver_rate": float(np.mean(pred_maneuver)),
    }


def compute_all_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    y_true_binary: Optional[Sequence[int | float]] = None,
    y_prob: Optional[Sequence[float]] = None,
    lower: Optional[Sequence[float]] = None,
    upper: Optional[Sequence[float]] = None,
    nominal_coverage: Optional[float] = 0.90,
    is_ood: Optional[Sequence[int | bool]] = None,
    ood_scores: Optional[Sequence[float]] = None,
    pc_true: Optional[Sequence[float]] = None,
    pc_pred: Optional[Sequence[float]] = None,
) -> MetricSummary:
    """Compute all applicable evaluation metrics in a single structured summary."""
    regression = {
        "mae": compute_mae(y_true, y_pred),
        "rmse": compute_rmse(y_true, y_pred),
        "r2": compute_r2(y_true, y_pred),
        "spearman": compute_spearman(y_true, y_pred),
    }

    calibration: Dict[str, float] = {}
    if y_true_binary is not None and y_prob is not None:
        calibration = {
            "ece": compute_ece(y_true_binary, y_prob),
            "brier": compute_brier_score(y_true_binary, y_prob),
            "log_loss": compute_log_loss(y_true_binary, y_prob),
        }

    intervals: Dict[str, float] = {}
    if lower is not None and upper is not None:
        intervals = compute_prediction_interval_metrics(
            y_true, lower, upper, nominal_coverage=nominal_coverage
        )

    ood: Dict[str, float] = {}
    if is_ood is not None and ood_scores is not None:
        ood = {"auroc": compute_ood_auroc(is_ood, ood_scores)}

    decision: Dict[str, float] = {}
    if pc_true is not None and pc_pred is not None:
        decision = compute_decision_regret(pc_true, pc_pred)

    return MetricSummary(
        regression=regression,
        calibration=calibration,
        intervals=intervals,
        ood=ood,
        decision=decision,
    )
