"""Tests for prediction service integration and graceful error handling."""

from pathlib import Path
import pandas as pd

from dashboard.services.prediction_service import (
    run_cdm_prediction,
    run_uncertainty_pipeline,
)


def test_run_cdm_prediction_missing_model(tmp_path: Path):
    cdm_input = pd.DataFrame(
        {
            "event_id": [101],
            "time_to_tca": [1.5],
            "miss_distance": [1200.0],
            "relative_speed": [14000.0],
        }
    )
    result = run_cdm_prediction(
        cdm_input=cdm_input,
        model_name="nonexistent_model",
        registry_dir=tmp_path,
    )
    assert isinstance(result, dict)
    assert result.get("error") is not None


def test_run_uncertainty_pipeline_handles_none_gracefully():
    X = pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 0.8]})
    result = run_uncertainty_pipeline(
        X=X,
        model=None,
        uncertainty_estimator=None,
        calibrator=None,
        ood_detector=None,
    )
    assert isinstance(result, dict)
