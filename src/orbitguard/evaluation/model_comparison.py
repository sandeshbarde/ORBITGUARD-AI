"""Model comparison and selection on event-separated validation data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from orbitguard.evaluation.metrics import (
    compute_mae,
    compute_r2,
    compute_rmse,
    compute_spearman,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelComparisonResult:
    """Result of comparing multiple regression models on validation data."""

    comparison_table: pd.DataFrame
    best_model_name: str
    selection_metric: str
    best_score: float


def compare_regression_models(
    y_true: Sequence[float],
    predictions_by_model: Dict[str, Sequence[float]],
    selection_metric: str = "rmse",
) -> ModelComparisonResult:
    """Compare Dummy, RandomForest, HistGradientBoosting, and Bayesian models.

    Parameters
    ----------
    y_true:
        Ground-truth continuous log-risk values on event-separated validation data.
    predictions_by_model:
        Mapping from model name to predicted values on the same validation set.
    selection_metric:
        Metric used to select the best model: 'rmse' (min), 'mae' (min),
        'r2' (max), or 'spearman' (max).
    """
    if not predictions_by_model:
        raise ValueError("predictions_by_model must not be empty.")

    valid_metrics = {"rmse", "mae", "r2", "spearman"}
    if selection_metric not in valid_metrics:
        raise ValueError(f"selection_metric must be one of {sorted(valid_metrics)}.")

    rows: List[Dict[str, Any]] = []
    for model_name, y_pred in predictions_by_model.items():
        rows.append(
            {
                "model_name": model_name,
                "mae": compute_mae(y_true, y_pred),
                "rmse": compute_rmse(y_true, y_pred),
                "r2": compute_r2(y_true, y_pred),
                "spearman": compute_spearman(y_true, y_pred),
            }
        )

    df = pd.DataFrame(rows)
    ascending = selection_metric in {"rmse", "mae"}
    df = df.sort_values(by=selection_metric, ascending=ascending).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    best_row = df.iloc[0]
    best_name = str(best_row["model_name"])
    best_score = float(best_row[selection_metric])
    logger.info(
        "Selected best model '%s' (%s=%.6f)", best_name, selection_metric, best_score
    )

    return ModelComparisonResult(
        comparison_table=df,
        best_model_name=best_name,
        selection_metric=selection_metric,
        best_score=best_score,
    )
