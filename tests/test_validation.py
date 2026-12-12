"""Unit tests for orbitguard.data.validator and orbitguard.data.preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from orbitguard.data.preprocessing import get_predictor_columns, split_by_event_id
from orbitguard.data.validator import validate_cdm_dataframe


def _make_valid_cdm_df(n_events: int = 10, rows_per_event: int = 3) -> pd.DataFrame:
    rows = []
    for eid in range(n_events):
        for step in range(rows_per_event):
            rows.append(
                {
                    "event_id": eid,
                    "time_to_tca": float(rows_per_event - step),
                    "risk": -6.0 + 0.1 * eid,
                    "miss_distance": 500.0 + 10.0 * step,
                    "relative_speed": 14000.0 + 5.0 * eid,
                }
            )
    return pd.DataFrame(rows)


def test_validate_cdm_dataframe_valid() -> None:
    """Valid CDM DataFrame passes validation with expected counts."""
    df = _make_valid_cdm_df(n_events=5, rows_per_event=2)
    res = validate_cdm_dataframe(df)
    assert res.is_valid is True
    assert res.n_rows == 10
    assert res.n_unique_events == 5
    assert res.missing_required_columns == []
    assert res.errors == []


def test_validate_cdm_dataframe_empty() -> None:
    """Empty DataFrame fails validation."""
    df = pd.DataFrame(columns=["event_id", "time_to_tca", "risk", "miss_distance", "relative_speed"])
    res = validate_cdm_dataframe(df)
    assert res.is_valid is False
    assert res.n_rows == 0
    assert any("empty" in e.lower() for e in res.errors)


def test_validate_cdm_dataframe_missing_required_columns() -> None:
    """Missing required columns fails validation and lists missing columns."""
    df = pd.DataFrame({"event_id": [1, 2], "time_to_tca": [1.0, 2.0]})
    res = validate_cdm_dataframe(df)
    assert res.is_valid is False
    assert "risk" in res.missing_required_columns
    assert "miss_distance" in res.missing_required_columns


def test_validate_cdm_dataframe_null_and_inf_warnings() -> None:
    """Nulls and infinities are reported in ValidationResult."""
    df = _make_valid_cdm_df(n_events=3, rows_per_event=2)
    df.loc[0, "miss_distance"] = np.nan
    df.loc[1, "relative_speed"] = np.inf

    res = validate_cdm_dataframe(df)
    assert res.is_valid is True
    assert res.columns_with_nulls.get("miss_distance") == 1
    assert res.columns_with_inf.get("relative_speed") == 1


def test_get_predictor_columns_excludes_risk_and_event_id() -> None:
    """Predictor selection never includes 'risk' or 'event_id'."""
    df = _make_valid_cdm_df(n_events=3, rows_per_event=2)
    predictors = get_predictor_columns(df)
    assert "risk" not in predictors
    assert "event_id" not in predictors
    assert "miss_distance" in predictors
    assert "relative_speed" in predictors


def test_split_by_event_id_no_leakage() -> None:
    """Train, val, and test splits have disjoint event_id sets."""
    df = _make_valid_cdm_df(n_events=20, rows_per_event=3)
    train_df, val_df, test_df = split_by_event_id(
        df, train_size=0.6, val_size=0.2, test_size=0.2, random_state=42
    )

    train_events = set(train_df["event_id"].unique())
    val_events = set(val_df["event_id"].unique())
    test_events = set(test_df["event_id"].unique())

    assert train_events.isdisjoint(val_events)
    assert train_events.isdisjoint(test_events)
    assert val_events.isdisjoint(test_events)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_split_by_event_id_invalid_sizes_raises() -> None:
    """Split sizes not summing to 1.0 raise ValueError."""
    df = _make_valid_cdm_df(n_events=10, rows_per_event=2)
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_by_event_id(df, train_size=0.5, val_size=0.2, test_size=0.2)


def test_feature_analysis_and_schema_comparison() -> None:
    """analyze_feature_distributions and compare_train_test_schemas return expected structures."""
    from orbitguard.data.feature_analysis import (
        analyze_feature_distributions,
        compare_train_test_schemas,
    )

    train_df = _make_valid_cdm_df(n_events=5, rows_per_event=3)
    test_df = _make_valid_cdm_df(n_events=3, rows_per_event=2).drop(columns=["relative_speed"])

    dist_df = analyze_feature_distributions(train_df)
    assert not dist_df.empty
    assert len(dist_df) >= 3

    schema_diff = compare_train_test_schemas(train_df, test_df)
    assert isinstance(schema_diff, dict)
