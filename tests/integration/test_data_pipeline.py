"""Integration test for the data loading -> validation -> splitting -> feature engineering pipeline."""

from __future__ import annotations

from pathlib import Path

from orbitguard.data.loader import load_cdm_dataset
from orbitguard.data.preprocessing import get_predictor_columns, split_by_event_id
from orbitguard.data.validator import validate_cdm_dataframe
from orbitguard.features.engineering import FeatureEngineer
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_data_pipeline_end_to_end(tmp_path: Path) -> None:
    raw_df = make_synthetic_cdm_df(n_events=20, cdms_per_event=3)
    csv_path = tmp_path / "synthetic_cdm.csv"
    raw_df.to_csv(csv_path, index=False)

    loaded = load_cdm_dataset(csv_path)
    val_res = validate_cdm_dataframe(loaded)
    assert val_res.is_valid is True

    fe = FeatureEngineer()
    engineered = fe.transform(loaded)
    train_df, val_df, test_df = split_by_event_id(engineered)

    predictors = get_predictor_columns(train_df)
    assert "risk" not in predictors
    assert "event_id" not in predictors
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
