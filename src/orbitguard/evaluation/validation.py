"""Event-level validation, error analysis, and distribution-shift evaluation.

Conjunction Data Messages (CDMs) for the same conjunction event (`event_id`)
are strongly correlated over time. Splitting randomly across rows causes
severe data leakage. This module enforces event-level splitting on `event_id`
and provides error-analysis and distribution-shift evaluation utilities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from orbitguard.evaluation.metrics import (
    compute_mae,
    compute_r2,
    compute_rmse,
    compute_spearman,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EventSplit:
    """Indices for an event-level train/validation/test split."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: Optional[np.ndarray] = None


def event_level_split(
    df: pd.DataFrame,
    event_col: str = "event_id",
    val_size: float = 0.2,
    test_size: float = 0.0,
    random_state: int = 42,
) -> EventSplit:
    """Split a DataFrame by `event_id` so no event spans multiple splits.

    Parameters
    ----------
    df:
        Input DataFrame containing `event_col`.
    event_col:
        Column identifying conjunction events.
    val_size:
        Fraction of events allocated to validation.
    test_size:
        Optional fraction of events allocated to test.
    random_state:
        Random seed for reproducibility.
    """
    if event_col not in df.columns:
        raise KeyError(f"Column '{event_col}' not found in DataFrame.")
    if val_size <= 0.0 or val_size >= 1.0:
        raise ValueError("val_size must be in (0, 1).")
    if test_size < 0.0 or (val_size + test_size) >= 1.0:
        raise ValueError("test_size must be >= 0 and val_size + test_size < 1.")

    groups = df[event_col].to_numpy()
    indices = np.arange(len(df))

    if test_size > 0.0:
        gss_test = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_val_idx, test_idx = next(gss_test.split(indices, groups=groups))
        rel_val_size = val_size / (1.0 - test_size)
        gss_val = GroupShuffleSplit(
            n_splits=1, test_size=rel_val_size, random_state=random_state + 1
        )
        tr_sub, val_sub = next(
            gss_val.split(train_val_idx, groups=groups[train_val_idx])
        )
        train_idx = train_val_idx[tr_sub]
        val_idx = train_val_idx[val_sub]
        _assert_disjoint_events(groups, train_idx, val_idx, test_idx)
        return EventSplit(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)

    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(gss.split(indices, groups=groups))
    _assert_disjoint_events(groups, train_idx, val_idx)
    return EventSplit(train_idx=train_idx, val_idx=val_idx, test_idx=None)


def iter_event_kfold(
    df: pd.DataFrame,
    n_splits: int = 5,
    event_col: str = "event_id",
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) folds grouped by `event_id`."""
    if event_col not in df.columns:
        raise KeyError(f"Column '{event_col}' not found in DataFrame.")
    n_unique = df[event_col].nunique()
    if n_splits > n_unique:
        raise ValueError(
            f"n_splits ({n_splits}) cannot exceed unique events ({n_unique})."
        )
    gkf = GroupKFold(n_splits=n_splits)
    groups = df[event_col].to_numpy()
    for train_idx, val_idx in gkf.split(np.arange(len(df)), groups=groups):
        _assert_disjoint_events(groups, train_idx, val_idx)
        yield train_idx, val_idx


def _assert_disjoint_events(groups: np.ndarray, *splits: np.ndarray) -> None:
    """Verify zero event overlap across splits."""
    seen: set[Any] = set()
    for split in splits:
        split_events = set(groups[split].tolist())
        overlap = seen.intersection(split_events)
        if overlap:
            raise AssertionError(
                f"Event leakage detected across splits: {len(overlap)} shared events."
            )
        seen.update(split_events)


def analyze_errors(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    event_ids: Optional[Sequence[Any]] = None,
    regimes: Optional[Sequence[Any]] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Perform residual and worst-case error analysis.

    Returns overall error statistics, top-k worst absolute-error samples (with
    optional `event_id`), and per-regime error breakdown when `regimes` is given.
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")

    residuals = yp - yt
    abs_errors = np.abs(residuals)
    worst_order = np.argsort(-abs_errors)[: min(top_k, yt.size)]

    worst_cases: List[Dict[str, Any]] = []
    for idx in worst_order:
        entry: Dict[str, Any] = {
            "index": int(idx),
            "y_true": float(yt[idx]),
            "y_pred": float(yp[idx]),
            "abs_error": float(abs_errors[idx]),
            "residual": float(residuals[idx]),
        }
        if event_ids is not None:
            entry["event_id"] = event_ids[idx]
        worst_cases.append(entry)

    regime_breakdown: Dict[str, Dict[str, float]] = {}
    if regimes is not None:
        reg_arr = np.asarray(regimes)
        for reg in np.unique(reg_arr):
            mask = reg_arr == reg
            if np.sum(mask) > 0:
                regime_breakdown[str(reg)] = {
                    "count": int(np.sum(mask)),
                    "mae": compute_mae(yt[mask], yp[mask]),
                    "rmse": compute_rmse(yt[mask], yp[mask]),
                }

    return {
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals)),
        "mae": compute_mae(yt, yp),
        "rmse": compute_rmse(yt, yp),
        "r2": compute_r2(yt, yp),
        "spearman": compute_spearman(yt, yp),
        "worst_cases": worst_cases,
        "regime_breakdown": regime_breakdown,
    }


def evaluate_distribution_shift(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    is_shifted: Sequence[bool | int],
) -> Dict[str, Any]:
    """Compare model performance between in-distribution and shifted subsets."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    shifted_mask = np.asarray(is_shifted, dtype=bool).ravel()

    if not (yt.size == yp.size == shifted_mask.size) or yt.size == 0:
        raise ValueError("Inputs must be non-empty and of equal length.")

    in_mask = ~shifted_mask
    if not np.any(in_mask) or not np.any(shifted_mask):
        logger.warning("Distribution-shift evaluation requires both in-dist and shifted samples.")
        return {
            "in_distribution_count": int(np.sum(in_mask)),
            "shifted_count": int(np.sum(shifted_mask)),
            "mae_degradation": None,
            "rmse_degradation": None,
        }

    in_mae = compute_mae(yt[in_mask], yp[in_mask])
    sh_mae = compute_mae(yt[shifted_mask], yp[shifted_mask])
    in_rmse = compute_rmse(yt[in_mask], yp[in_mask])
    sh_rmse = compute_rmse(yt[shifted_mask], yp[shifted_mask])

    return {
        "in_distribution_count": int(np.sum(in_mask)),
        "shifted_count": int(np.sum(shifted_mask)),
        "in_distribution": {"mae": in_mae, "rmse": in_rmse},
        "shifted": {"mae": sh_mae, "rmse": sh_rmse},
        "mae_degradation": float(sh_mae - in_mae),
        "rmse_degradation": float(sh_rmse - in_rmse),
    }
