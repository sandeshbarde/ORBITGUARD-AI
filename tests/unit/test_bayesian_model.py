"""Unit tests for orbitguard.models.bayesian_model."""

from __future__ import annotations

import numpy as np

from orbitguard.data.preprocessing import get_predictor_columns
from orbitguard.models.bayesian_model import (
    BayesianLogisticApproximation,
    DeepEnsembleClassifier,
    EnsembleConfig,
)
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_deep_ensemble_classifier_fit_and_predict() -> None:
    df = make_synthetic_cdm_df(n_events=12, cdms_per_event=3)
    cols = get_predictor_columns(df)
    X = df[cols].fillna(0.0).to_numpy(dtype=np.float32)
    y = (df["risk"] > -5.0).astype(int).to_numpy()

    cfg = EnsembleConfig(n_members=3, max_iter=15, max_depth=4)
    ens = DeepEnsembleClassifier(cfg)
    ens.fit(X, y)

    proba = ens.predict_proba(X)
    member_probas = ens.predict_member_probas(X)
    assert proba.shape == (len(X), 2)
    assert member_probas.shape == (3, len(X))
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_bayesian_logistic_approximation_fit_and_predict() -> None:
    df = make_synthetic_cdm_df(n_events=12, cdms_per_event=3)
    cols = get_predictor_columns(df)
    X = df[cols].fillna(0.0).to_numpy(dtype=np.float32)
    y = (df["risk"] > -5.0).astype(int).to_numpy()

    model = BayesianLogisticApproximation()
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
