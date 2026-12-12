"""Integration test for training baseline & Bayesian ensemble models on synthetic CDM data."""

from __future__ import annotations

import numpy as np

from orbitguard.data.preprocessing import get_predictor_columns, split_by_event_id
from orbitguard.models.baseline import BaselineModelConfig, RandomForestBaseline
from orbitguard.models.bayesian_model import DeepEnsembleClassifier, EnsembleConfig
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_training_pipeline_end_to_end() -> None:
    df = make_synthetic_cdm_df(n_events=20, cdms_per_event=3)
    train_df, val_df, _ = split_by_event_id(df)
    cols = get_predictor_columns(train_df)

    X_train = train_df[cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_train = (train_df["risk"] > -5.0).astype(int).to_numpy()
    X_val = val_df[cols].fillna(0.0).to_numpy(dtype=np.float32)

    rf = RandomForestBaseline(BaselineModelConfig(rf_n_estimators=10))
    rf.fit(X_train, y_train)
    rf_proba = rf.predict_proba(X_val)
    assert rf_proba.shape == (len(X_val), 2)

    ens = DeepEnsembleClassifier(EnsembleConfig(n_members=3, max_iter=15))
    ens.fit(X_train, y_train)
    ens_proba = ens.predict_proba(X_val)
    assert ens_proba.shape == (len(X_val), 2)
