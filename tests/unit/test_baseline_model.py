"""Unit tests for orbitguard.models.baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orbitguard.data.preprocessing import get_predictor_columns
from orbitguard.models.baseline import (
    BaselineModelConfig,
    DummyBaseline,
    GradientBoostingBaseline,
    RandomForestBaseline,
    _validate_features,
)
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_validate_features_rejects_forbidden_columns() -> None:
    X = np.ones((5, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        _validate_features(X, feature_names=["miss_distance", "risk"])


def test_baseline_models_fit_predict_and_save_load(tmp_path: Path) -> None:
    df = make_synthetic_cdm_df(n_events=12, cdms_per_event=3)
    cols = get_predictor_columns(df)
    X = df[cols].fillna(0.0).to_numpy(dtype=np.float32)
    y = (df["risk"] > -5.0).astype(int).to_numpy()

    cfg = BaselineModelConfig(rf_n_estimators=10, hgb_max_iter=15)
    for model_cls in (DummyBaseline, RandomForestBaseline, GradientBoostingBaseline):
        model = model_cls(cfg) if model_cls is not DummyBaseline else model_cls()
        model.fit(X, y)
        proba = model.predict_proba(X)
        preds = model.predict(X)
        assert proba.shape == (len(X), 2)
        assert preds.shape == (len(X),)

        save_path = tmp_path / f"{model.name}.joblib"
        model.save(save_path)
        loaded = model_cls.load(save_path)
        assert np.allclose(loaded.predict_proba(X), proba)
