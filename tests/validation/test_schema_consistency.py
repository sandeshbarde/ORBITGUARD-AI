"""Validation tests for ESA CDM schema consistency."""

from __future__ import annotations

from orbitguard.data.validator import REQUIRED_CORE_COLUMNS, validate_cdm_dataframe
from orbitguard.features.engineering import FeatureEngineer
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_synthetic_cdm_matches_required_core_schema() -> None:
    df = make_synthetic_cdm_df(n_events=5, cdms_per_event=2)
    for col in REQUIRED_CORE_COLUMNS:
        assert col in df.columns
    res = validate_cdm_dataframe(df)
    assert res.is_valid is True


def test_feature_engineering_preserves_row_count_and_core_columns() -> None:
    df = make_synthetic_cdm_df(n_events=5, cdms_per_event=3)
    fe = FeatureEngineer()
    transformed = fe.transform(df)
    assert len(transformed) == len(df)
    for col in REQUIRED_CORE_COLUMNS:
        assert col in transformed.columns
