"""Schema and data-integrity validation for ESA CDM datasets."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_CORE_COLUMNS: tuple[str, ...] = (
    "event_id",
    "time_to_tca",
    "risk",
    "miss_distance",
    "relative_speed",
)


@dataclass
class ValidationResult:
    """Structured result of CDM dataset validation."""

    is_valid: bool
    n_rows: int
    n_cols: int
    n_unique_events: int
    missing_required_columns: list[str] = field(default_factory=list)
    columns_with_nulls: dict[str, int] = field(default_factory=dict)
    columns_with_inf: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_cdm_dataframe(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = REQUIRED_CORE_COLUMNS,
) -> ValidationResult:
    """Validate an ESA CDM DataFrame for schema, nulls, infinities, and event grouping.

    Args:
        df: Input CDM DataFrame.
        required_columns: Tuple of column names that must be present.

    Returns:
        ValidationResult summarizing schema and integrity checks.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("DataFrame is empty.")
        return ValidationResult(
            is_valid=False,
            n_rows=0,
            n_cols=len(df.columns),
            n_unique_events=0,
            errors=errors,
        )

    missing_req = [col for col in required_columns if col not in df.columns]
    if missing_req:
        errors.append(f"Missing required columns: {missing_req}")

    n_unique_events = int(df["event_id"].nunique()) if "event_id" in df.columns else 0
    if "event_id" in df.columns and df["event_id"].isna().any():
        errors.append("Column 'event_id' contains null values.")

    # Null counts per column (only columns with > 0 nulls)
    null_counts = df.isna().sum()
    cols_with_nulls = {
        str(col): int(cnt) for col, cnt in null_counts.items() if cnt > 0
    }
    if cols_with_nulls:
        warnings.append(
            f"{len(cols_with_nulls)} columns contain missing values "
            "(must be handled explicitly, never silently replaced)."
        )

    # Infinity counts for numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    cols_with_inf: dict[str, int] = {}
    for col in numeric_df.columns:
        inf_cnt = int(np.isinf(numeric_df[col].to_numpy(dtype=float, copy=False)).sum())
        if inf_cnt > 0:
            cols_with_inf[str(col)] = inf_cnt
    if cols_with_inf:
        warnings.append(f"{len(cols_with_inf)} numeric columns contain +/-inf values.")

    is_valid = len(errors) == 0
    logger.info(
        "Validation complete: valid=%s, rows=%d, cols=%d, events=%d, null_cols=%d",
        is_valid,
        len(df),
        len(df.columns),
        n_unique_events,
        len(cols_with_nulls),
    )

    return ValidationResult(
        is_valid=is_valid,
        n_rows=len(df),
        n_cols=len(df.columns),
        n_unique_events=n_unique_events,
        missing_required_columns=missing_req,
        columns_with_nulls=cols_with_nulls,
        columns_with_inf=cols_with_inf,
        warnings=warnings,
        errors=errors,
    )
