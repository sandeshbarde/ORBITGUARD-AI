"""Unit tests for orbitguard.models (baseline, bayesian, uncertainty, calibration, OOD)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from orbitguard.models import (
    BaselineModelConfig,
    BayesianLogisticApproximation,
    DeepEnsembleClassifier,
    DummyBaseline,
    EnsembleConfig,
    GradientBoostingBaseline,
    OODDetector,
    ProbabilityCalibrator,
    RandomForestBaseline,
    SplitConformalClassifier,
    binary_entropy,
    compute_reliability_data,
    decompose_ensemble_uncertainty,
    estimate_uncertainty,
    expected_calibration_error,
)


def _make_synthetic_classification_data(n_samples: int = 120, n_features: int = 6, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    logits = 1.5 * X[:, 0] - 1.0 * X[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n_samples) < probs).astype(int)
    return X, y


def test_baseline_models_fit_and_predict() -> None:
    """DummyBaseline, RandomForestBaseline, and GradientBoostingBaseline fit and predict."""
    X, y = _make_synthetic_classification_data(n_samples=100, n_features=5)
    cfg = BaselineModelConfig(random_state=42, rf_n_estimators=10, rf_max_depth=3, hgb_max_iter=20)

    for cls in (DummyBaseline, RandomForestBaseline, GradientBoostingBaseline):
        model = DummyBaseline() if cls is DummyBaseline else cls(cfg)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (100, 2)
        assert np.all((proba >= 0.0) & (proba <= 1.0))
        assert np.allclose(proba.sum(axis=1), 1.0)


def test_baseline_accepts_dataframe_without_risk() -> None:
    """Passing a DataFrame without 'risk' fits cleanly."""
    X, y = _make_synthetic_classification_data(n_samples=40, n_features=3)
    df = pd.DataFrame(X, columns=["f1", "f2", "f3"])

    model = RandomForestBaseline(BaselineModelConfig(rf_n_estimators=5))
    model.fit(df, y)
    assert model.predict_proba(df).shape == (40, 2)


def test_bayesian_and_ensemble_models() -> None:
    """DeepEnsembleClassifier and BayesianLogisticApproximation produce valid probabilities."""
    X, y = _make_synthetic_classification_data(n_samples=100, n_features=4)

    ens = DeepEnsembleClassifier(EnsembleConfig(n_members=3, base_seed=42, max_iter=20))
    ens.fit(X, y)
    ens_proba = ens.predict_proba(X)
    assert ens_proba.shape == (100, 2)
    member_probs = ens.predict_member_probas(X)
    assert member_probs.shape == (3, 100)

    bayes = BayesianLogisticApproximation(random_state=42)
    bayes.fit(X, y)
    bayes_proba = bayes.predict_proba(X)
    assert bayes_proba.shape == (100, 2)
    assert np.all((bayes_proba >= 0.0) & (bayes_proba <= 1.0))


def test_uncertainty_decomposition() -> None:
    """Ensemble uncertainty decomposes into total >= aleatoric and epistemic >= 0."""
    member_probs = np.array(
        [
            [0.2, 0.8, 0.5],
            [0.3, 0.7, 0.9],
            [0.1, 0.9, 0.2],
        ]
    )
    unc = decompose_ensemble_uncertainty(member_probs)
    assert unc.total_entropy.shape == (3,)
    assert unc.aleatoric_entropy.shape == (3,)
    assert unc.epistemic_mi.shape == (3,)
    assert np.all(unc.epistemic_mi >= -1e-12)
    assert np.all(unc.total_entropy >= unc.aleatoric_entropy - 1e-12)
    assert np.all(binary_entropy(np.array([0.5])) > 0.69)

    X, y = _make_synthetic_classification_data(n_samples=60, n_features=4)
    ens = DeepEnsembleClassifier(EnsembleConfig(n_members=3, base_seed=42, max_iter=15))
    ens.fit(X, y)
    est = estimate_uncertainty(ens, X[:10])
    assert est.mean_proba.shape == (10,)


def test_calibration_and_conformal() -> None:
    """ECE, reliability data, ProbabilityCalibrator, and SplitConformalClassifier work."""
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=100)
    y_prob = np.clip(y_true * 0.7 + rng.uniform(0.0, 0.3, size=100), 0.01, 0.99)

    ece = expected_calibration_error(y_true, y_prob, n_bins=5)
    assert 0.0 <= ece <= 1.0

    rel = compute_reliability_data(y_true, y_prob, n_bins=5)
    assert len(rel.bin_counts) == 5

    cal = ProbabilityCalibrator(method="platt")
    cal.fit(y_prob, y_true)
    cal_prob = cal.transform(y_prob)
    assert cal_prob.shape == (100,)
    assert np.all((cal_prob >= 0.0) & (cal_prob <= 1.0))

    conformal = SplitConformalClassifier(alpha=0.1)
    conformal.fit(y_prob[:50], y_true[:50])
    pred_sets = conformal.predict_sets(y_prob[50:])
    assert pred_sets.shape == (50, 2)


def test_ood_detector_flags_outliers() -> None:
    """OODDetector flags extreme out-of-distribution samples."""
    rng = np.random.default_rng(42)
    X_in = rng.normal(loc=0.0, scale=1.0, size=(100, 4))
    X_out = np.full((5, 4), 25.0)

    detector = OODDetector(contamination=0.05, z_threshold=4.0, random_state=42)
    detector.fit(X_in)

    res_in = detector.score(X_in[:10])
    res_out = detector.score(X_out)
    assert res_in.is_ood.shape == (10,)
    assert np.all(res_out.is_ood)


def test_risk_regressors_registry_and_predictor(tmp_path) -> None:
    """Continuous log-risk regressors, ModelRegistry, and CDMPredictor work end-to-end."""
    from orbitguard.models import (
        BayesianRidgeRiskRegressor,
        CDMPredictor,
        DummyRiskRegressor,
        GradientBoostingRiskRegressor,
        ModelRegistry,
        RandomForestRiskRegressor,
    )

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=["f1", "f2", "f3", "f4"])
    y = -6.0 + 0.5 * X["f1"].to_numpy() - 0.3 * X["f2"].to_numpy()

    for reg in (
        DummyRiskRegressor(),
        RandomForestRiskRegressor(),
        GradientBoostingRiskRegressor(),
        BayesianRidgeRiskRegressor(),
    ):
        reg.fit(X, y)
        preds = reg.predict(X)
        assert preds.shape == (60,)

    rf = RandomForestRiskRegressor()
    rf.fit(X, y)
    predictor = CDMPredictor(model=rf, feature_columns=list(X.columns), model_name="rf_test")
    res = predictor.predict(X.iloc[[0]])
    assert "predicted_log_risk" in res
    assert "uncertainty" in res
    assert res["model_name"] == "rf_test"
