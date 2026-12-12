"""Statistical feature analysis, outlier detection, and schema comparison."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def analyze_feature_distributions(df: pd.DataFrame) -> pd.DataFrame:
    """Compute summary statistics and IQR outlier counts for numeric features.

    Args:
        df: Input CDM DataFrame.

    Returns:
        DataFrame indexed by feature name with count, missing_pct, mean, std,
        min, q25, median, q75, max, iqr, and iqr_outlier_count.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    rows: list[dict[str, Any]] = []
    n_total = len(df)

    for col in numeric_df.columns:
        series = numeric_df[col].replace([np.inf, -np.inf], np.nan)
        valid = series.dropna()
        missing_cnt = int(n_total - len(valid))
        missing_pct = float(missing_cnt / n_total * 100.0) if n_total > 0 else 0.0

        if len(valid) == 0:
            rows.append(
                {
                    "feature": str(col),
                    "count": 0,
                    "missing_count": missing_cnt,
                    "missing_pct": missing_pct,
                    "mean": np.nan,
                    "std": np.nan,
                    "min": np.nan,
                    "q25": np.nan,
                    "median": np.nan,
                    "q75": np.nan,
                    "max": np.nan,
                    "iqr": np.nan,
                    "iqr_outlier_count": 0,
                }
            )
            continue

        arr = valid.to_numpy(dtype=float)
        q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        iqr = float(q75 - q25)
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        outlier_cnt = int(np.sum((arr < lower) | (arr > upper)))

        rows.append(
            {
                "feature": str(col),
                "count": int(len(arr)),
                "missing_count": missing_cnt,
                "missing_pct": missing_pct,
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(np.min(arr)),
                "q25": float(q25),
                "median": float(median),
                "q75": float(q75),
                "max": float(np.max(arr)),
                "iqr": iqr,
                "iqr_outlier_count": outlier_cnt,
            }
        )

    summary_df = pd.DataFrame(rows)
    logger.info("Analyzed distributions for %d numeric features.", len(summary_df))
    return summary_df


def compare_train_test_schemas(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare column schemas and dtypes between train and test DataFrames.

    Args:
        train_df: Training DataFrame.
        test_df: Test DataFrame.

    Returns:
        Dictionary with common_columns, train_only_columns, test_only_columns,
        and dtype_mismatches.
    """
    train_cols = set(train_df.columns)
    test_cols = set(test_df.columns)

    common = sorted(train_cols & test_cols)
    train_only = sorted(train_cols - test_cols)
    test_only = sorted(test_cols - train_cols)

    dtype_mismatches: dict[str, dict[str, str]] = {}
    for col in common:
        t_dtype = str(train_df[col].dtype)
        e_dtype = str(test_df[col].dtype)
        if t_dtype != e_dtype:
            dtype_mismatches[col] = {"train": t_dtype, "test": e_dtype}

    return {
        "n_train_cols": len(train_cols),
        "n_test_cols": len(test_cols),
        "n_common_cols": len(common),
        "train_only_columns": train_only,
        "test_only_columns": test_only,
        "dtype_mismatches": dtype_mismatches,
    }
