"""CDM Predictor for ORBITGUARD AI.

Accepts valid CDM input (DataFrame or dict) and returns structured predictions
with uncertainty, model name, data quality status, and OOD status.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orbitguard.models.model_registry import ModelRegistry


class CDMPredictor:
    """End-to-end predictor wrapping a registered regression model and OOD detector."""

    def __init__(
        self,
        model: Any,
        feature_names: list[str],
        model_name: str = "unknown",
        ood_detector: Any | None = None,
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        self.model_name = model_name
        self.ood_detector = ood_detector

    @classmethod
    def from_registry(
        cls,
        model_name: str,
        registry_dir: str | Path = "models",
    ) -> "CDMPredictor":
        registry = ModelRegistry(registry_dir=registry_dir)
        model, metadata, ood_detector = registry.load_model(model_name)
        feature_names = metadata.get("feature_names") or getattr(model, "feature_names", None)
        if not feature_names:
            raise ValueError(f"Feature names missing for registered model '{model_name}'.")
        return cls(
            model=model,
            feature_names=list(feature_names),
            model_name=model_name,
            ood_detector=ood_detector,
        )

    def predict(self, cdm_input: pd.DataFrame | dict[str, Any]) -> list[dict[str, Any]]:
        """Predict continuous log-risk (`risk`) for one or more CDM rows."""
        df = pd.DataFrame([cdm_input]) if isinstance(cdm_input, dict) else cdm_input.copy()

        missing_cols = [c for c in self.feature_names if c not in df.columns]
        data_quality_status = "ok"
        if missing_cols:
            data_quality_status = f"missing_columns:{len(missing_cols)}"
            for col in missing_cols:
                df[col] = 0.0

        X_df = df[self.feature_names]
        has_nans = bool(X_df.isna().any().any())
        if has_nans and data_quality_status == "ok":
            data_quality_status = "imputed_nans"
        X = X_df.fillna(0.0).to_numpy(dtype=np.float32)

        if hasattr(self.model, "predict_with_uncertainty"):
            preds, uncert = self.model.predict_with_uncertainty(X)
        else:
            preds = self.model.predict(X)
            uncert = np.full(len(X), np.nan, dtype=np.float64)

        if self.ood_detector is not None:
            ood_res = self.ood_detector.score(X)
            ood_flags = ood_res.is_ood
        else:
            ood_flags = np.zeros(len(X), dtype=bool)

        results: list[dict[str, Any]] = []
        for i in range(len(X)):
            u_val = float(uncert[i]) if not np.isnan(uncert[i]) else None
            results.append(
                {
                    "predicted_log_risk": float(preds[i]),
                    "uncertainty": u_val,
                    "model_name": self.model_name,
                    "data_quality_status": data_quality_status,
                    "ood_status": "ood" if bool(ood_flags[i]) else "in_distribution",
                }
            )
        return results
