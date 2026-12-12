"""Event-level splitting and leakage-free preprocessing for ESA CDM data."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

DEFAULT_FORBIDDEN_PREDICTORS: frozenset[str] = frozenset({"risk", "event_id"})


def get_predictor_columns(
    df: pd.DataFrame,
    forbidden: Iterable[str] = DEFAULT_FORBIDDEN_PREDICTORS,
    numeric_only: bool = True,
) -> list[str]:
    """Return valid predictor column names, explicitly excluding target/IDs.

    Args:
        df: Input DataFrame.
        forbidden: Column names that must never be used as predictors (e.g. 'risk').
        numeric_only: If True, restrict to numeric columns.

    Returns:
        Ordered list of predictor column names.
    """
    forbidden_set = set(forbidden)
    if numeric_only:
        candidates = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        candidates = df.columns.tolist()

    predictors = [c for c in candidates if c not in forbidden_set]
    if "risk" in predictors:
        raise RuntimeError("Leakage guard triggered: 'risk' must never be a predictor.")
    return predictors


def split_by_event_id(
    df: pd.DataFrame,
    id_column: str = "event_id",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/test sets grouped by `event_id` to prevent leakage.

    Args:
        df: Input CDM DataFrame.
        id_column: Grouping column name ('event_id').
        train_size: Fraction of events for training.
        val_size: Fraction of events for validation.
        test_size: Fraction of events for testing.
        random_state: Random seed for reproducible group splitting.

    Returns:
        Tuple of (train_df, val_df, test_df).

    Raises:
        ValueError: If split sizes do not sum to 1.0 or `id_column` is missing.
    """
    if id_column not in df.columns:
        raise ValueError(f"Grouping column '{id_column}' not found in DataFrame.")

    total = train_size + val_size + test_size
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Split sizes must sum to 1.0, got {total:.4f}.")

    gss_test = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_val_idx, test_idx = next(gss_test.split(df, groups=df[id_column]))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    relative_val_size = val_size / (train_size + val_size)
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=relative_val_size, random_state=random_state
    )
    train_idx, val_idx = next(
        gss_val.split(train_val_df, groups=train_val_df[id_column])
    )
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    logger.info(
        "Event-level split complete: train=%d rows (%d events), "
        "val=%d rows (%d events), test=%d rows (%d events)",
        len(train_df),
        train_df[id_column].nunique(),
        len(val_df),
        val_df[id_column].nunique(),
        len(test_df),
        test_df[id_column].nunique(),
    )
    return train_df, val_df, test_df


class CDMPipelinePreprocessor:
    """Leakage-free preprocessor with explicit missingness indicators.

    Fits imputation and scaling strictly on training data. Never silently
    replaces missing values without recording `<col>_isnan` indicator flags.
    """

    def __init__(
        self,
        feature_columns: list[str] | None = None,
        imputation_strategy: str = "median",
        add_missing_indicators: bool = True,
        scale_features: bool = True,
    ) -> None:
        self.feature_columns = feature_columns
        self.imputation_strategy = imputation_strategy
        self.add_missing_indicators = add_missing_indicators
        self.scale_features = scale_features

        self._imputer = SimpleImputer(
            strategy=imputation_strategy,
            add_indicator=add_missing_indicators,
        )
        self._scaler = StandardScaler() if scale_features else None
        self._fitted_columns: list[str] = []
        self._output_feature_names: list[str] = []
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> CDMPipelinePreprocessor:
        """Fit imputer and scaler on training DataFrame."""
        cols = (
            self.feature_columns
            if self.feature_columns is not None
            else get_predictor_columns(df)
        )
        if "risk" in cols or "event_id" in cols:
            raise ValueError("Forbidden columns ('risk' or 'event_id') in features.")

        self._fitted_columns = list(cols)
        X = df[self._fitted_columns].replace([np.inf, -np.inf], np.nan)
        X_imp = self._imputer.fit_transform(X)

        if self._scaler is not None:
            self._scaler.fit(X_imp)

        # Build output feature names
        out_names = list(self._fitted_columns)
        if self.add_missing_indicators and hasattr(self._imputer, "indicator_"):
            ind = self._imputer.indicator_
            if ind is not None and hasattr(ind, "features_"):
                for idx in ind.features_:
                    out_names.append(f"{self._fitted_columns[idx]}_isnan")
        self._output_feature_names = out_names
        self.is_fitted = True
        logger.info(
            "Fitted CDMPipelinePreprocessor on %d input features -> %d output features",
            len(self._fitted_columns),
            len(self._output_feature_names),
        )
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame using the fitted imputer and scaler."""
        if not self.is_fitted:
            raise RuntimeError("CDMPipelinePreprocessor must be fitted before transform.")

        X = df[self._fitted_columns].replace([np.inf, -np.inf], np.nan)
        X_imp = self._imputer.transform(X)
        if self._scaler is not None:
            return self._scaler.transform(X_imp)
        return X_imp

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on `df` and return transformed array."""
        return self.fit(df).transform(df)

    @property
    def output_feature_names(self) -> list[str]:
        """Return names of output features including missingness indicators."""
        return list(self._output_feature_names)
