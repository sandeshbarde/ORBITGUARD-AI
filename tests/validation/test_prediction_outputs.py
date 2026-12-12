"""Validation tests for prediction output bounds and finiteness."""

from __future__ import annotations

import numpy as np

from orbitguard.data.preprocessing import get_predictor_columns
from orbitguard.models.baseline import BaselineModelConfig, RandomForestBaseline
from orbitguard.models.bayesian_model import DeepEnsembleClassifier, EnsembleConfig
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_prediction_outputs_are_finite_and_bounded() -> None:
    df = make_synthetic_cdm_df(n_events=15, cdms_per_event=3)
    cols = get_predictor_columns(df)
    X = df[cols].fillna(0.0).to_numpy(dtype=np.float32)
    y = (df["risk"] > -5.0).astype(int).to_numpy()

    rf = RandomForestBaseline(BaselineModelConfig(rf_n_estimators=10))
    rf.fit(X, y)
    rf_proba = rf.predict_proba(X)
    assert np.all(np.isfinite(rf_proba))
    assert np.all((rf_proba >= 0.0) & (rf_proba <= 1.0))
    assert np.allclose(rf_proba.sum(axis=1), 1.0, atol=1e-5)

    ens = DeepEnsembleClassifier(EnsembleConfig(n_members=3, max_iter=15))
    ens.fit(X, y)
    ens_proba = ens.predict_proba(X)
    assert np.all(np.isfinite(ens_proba))
    assert np.all((ens_proba >= 0.0) & (ens_proba <= 1.0))
    assert np.allclose(ens_proba.sum(axis=1), 1.0, atol=1e-5)
