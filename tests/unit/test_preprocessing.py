"""Unit tests for orbitguard.data.preprocessing."""

from __future__ import annotations

import pytest

from orbitguard.data.preprocessing import get_predictor_columns, split_by_event_id
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_get_predictor_columns_excludes_risk_and_event_id() -> None:
    df = make_synthetic_cdm_df(n_events=6, cdms_per_event=3)
    predictors = get_predictor_columns(df)
    assert "risk" not in predictors
    assert "event_id" not in predictors
    assert "miss_distance" in predictors


def test_split_by_event_id_disjoint_events() -> None:
    df = make_synthetic_cdm_df(n_events=20, cdms_per_event=3)
    train_df, val_df, test_df = split_by_event_id(df, train_size=0.70, val_size=0.15, test_size=0.15)

    train_events = set(train_df["event_id"].unique())
    val_events = set(val_df["event_id"].unique())
    test_events = set(test_df["event_id"].unique())

    assert train_events.isdisjoint(val_events)
    assert train_events.isdisjoint(test_events)
    assert val_events.isdisjoint(test_events)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_split_by_event_id_invalid_sizes() -> None:
    df = make_synthetic_cdm_df(n_events=10, cdms_per_event=2)
    with pytest.raises(ValueError):
        split_by_event_id(df, train_size=0.5, val_size=0.2, test_size=0.2)
