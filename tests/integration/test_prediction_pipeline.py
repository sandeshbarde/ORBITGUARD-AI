"""Integration test for prediction + calibration + OOD detection pipeline."""

from __future__ import annotations

import numpy as np

from orbitguard.calibration.calibration import RiskCalibrator
from orbitguard.data.preprocessing import get_predictor_columns, split_by_event_id
from orbitguard.models.bayesian_model import DeepEnsembleClassifier, EnsembleConfig
from orbitguard.ood.detector import UnifiedOODDetector
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_prediction_pipeline_with_calibration_and_ood() -> None:
    df = make_synthetic_cdm_df(n_events=24, cdms_per_event=3)
    train_df, val_df, test_df = split_by_event_id(df)
    cols = get_predictor_columns(train_df)

    X_train = train_df[cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_train = (train_df["risk"] > -5.0).astype(int).to_numpy()
    X_val = val_df[cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_val = val_df["risk"].to_numpy(dtype=float)
    X_test = test_df[cols].fillna(0.0).to_numpy(dtype=np.float32)

    ens = DeepEnsembleClassifier(EnsembleConfig(n_members=3, max_iter=15))
    ens.fit(X_train, y_train)

    val_prob = ens.predict_proba(X_val)[:, 1]
    cal = RiskCalibrator(method="isotonic")
    cal.fit(y_val, val_prob)

    test_prob = ens.predict_proba(X_test)[:, 1]
    calibrated_test = cal.calibrate_point(test_prob)
    assert calibrated_test.shape == (len(X_test),)

    ood = UnifiedOODDetector()
    ood.fit(X_train, feature_names=cols)
    ood_res = ood.evaluate_sample(X_test[0])
    assert "ood_status" in ood_res
