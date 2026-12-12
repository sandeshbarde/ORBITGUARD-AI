"""Validation tests for event-level leakage prevention."""

from __future__ import annotations

from orbitguard.data.preprocessing import get_predictor_columns, split_by_event_id
from orbitguard.features.engineering import FeatureEngineer
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_no_event_overlap_across_splits() -> None:
    df = make_synthetic_cdm_df(n_events=30, cdms_per_event=4)
    train_df, val_df, test_df = split_by_event_id(df)

    train_ids = set(train_df["event_id"].unique())
    val_ids = set(val_df["event_id"].unique())
    test_ids = set(test_df["event_id"].unique())

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_target_never_in_predictor_columns_after_feature_engineering() -> None:
    df = make_synthetic_cdm_df(n_events=10, cdms_per_event=3)
    fe = FeatureEngineer()
    transformed = fe.transform(df)
    predictors = get_predictor_columns(transformed)
    assert "risk" not in predictors
    assert "event_id" not in predictors
