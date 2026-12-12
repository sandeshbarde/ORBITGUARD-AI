"""Unit tests for orbitguard.features.engineering."""

from __future__ import annotations

import pandas as pd

from orbitguard.features.engineering import FeatureEngineer
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_feature_engineer_transform_adds_features() -> None:
    df = make_synthetic_cdm_df(n_events=5, cdms_per_event=3)
    fe = FeatureEngineer()
    transformed = fe.transform(df)
    assert isinstance(transformed, pd.DataFrame)
    assert len(transformed) == len(df)
    generated = fe.get_feature_names()
    assert len(generated) > 0
    for col in generated:
        assert col in transformed.columns


def test_feature_engineer_never_uses_risk_as_feature() -> None:
    df = make_synthetic_cdm_df(n_events=4, cdms_per_event=2)
    fe = FeatureEngineer()
    fe.transform(df)
    generated = fe.get_feature_names()
    assert "risk" not in generated
