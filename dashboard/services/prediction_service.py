"""Prediction, uncertainty, and reliability service for ORBITGUARD AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dashboard.config import get_models_dir
from orbitguard.models.predictor import CDMPredictor
from orbitguard.reliability_pipeline import (
    assess_prediction_reliability,
    summarize_reliability_batch,
)
from orbitguard.uncertainty_pipeline import UncertaintyAwarePipeline


def run_cdm_prediction(
    cdm_input: pd.DataFrame | dict[str, Any],
    model_name: str | None = None,
    registry_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run CDM prediction using a registered model, handling missing models gracefully."""
    if not model_name:
        return {
            "status": "unavailable",
            "error": "No model selected or registered.",
            "predictions": [],
        }

    target_dir = Path(registry_dir) if registry_dir else get_models_dir()
    try:
        predictor = CDMPredictor.from_registry(model_name=model_name, registry_dir=target_dir)
        preds = predictor.predict(cdm_input)
        return {
            "status": "ok",
            "error": None,
            "model_name": model_name,
            "predictions": preds,
        }
    except FileNotFoundError as exc:
        return {
            "status": "unavailable",
            "error": str(exc),
            "predictions": [],
        }
    except Exception as exc:
        return {
            "status": "error",
            "error": f"Prediction failed for model '{model_name}': {exc}",
            "predictions": [],
        }


def run_uncertainty_pipeline(
    X: np.ndarray | pd.DataFrame,
    model: Any | None = None,
    uncertainty_estimator: Any | None = None,
    calibrator: Any | None = None,
    ood_detector: Any | None = None,
    max_epistemic_std: float = 1.0,
) -> dict[str, Any]:
    """Run integrated UncertaintyAwarePipeline + reliability gating on feature matrix `X`."""
    pipeline = UncertaintyAwarePipeline(
        model=model,
        uncertainty_estimator=uncertainty_estimator,
        calibrator=calibrator,
        ood_detector=ood_detector,
    )
    raw_records = pipeline.predict(X)
    assessed = [
        assess_prediction_reliability(rec, max_epistemic_std=max_epistemic_std)
        for rec in raw_records
    ]
    summary = summarize_reliability_batch(assessed)
    return {
        "records": assessed,
        "summary": summary,
    }
