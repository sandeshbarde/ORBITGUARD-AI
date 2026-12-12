"""Predictive distribution & structured output formatting for ORBITGUARD AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from orbitguard.uncertainty.prediction_intervals import gaussian_prediction_interval


@dataclass
class PredictiveDistribution:
    """Container for Gaussian-approximated predictive distribution."""

    mean: np.ndarray
    epistemic_std: np.ndarray | None
    aleatoric_std: np.ndarray | None
    total_std: np.ndarray | None
    uncertainty_status: str = "evaluated"

    def to_structured_records(self, confidence: float = 0.90) -> list[dict[str, Any]]:
        """Format per-sample predictions into the required structured dict."""
        n = len(self.mean)
        if self.total_std is not None:
            lower, upper = gaussian_prediction_interval(
                self.mean, self.total_std, confidence=confidence
            )
        else:
            lower = np.full(n, np.nan)
            upper = np.full(n, np.nan)

        records: list[dict[str, Any]] = []
        for i in range(n):
            ep_val = (
                float(self.epistemic_std[i])
                if self.epistemic_std is not None and not np.isnan(self.epistemic_std[i])
                else None
            )
            al_val = (
                float(self.aleatoric_std[i])
                if self.aleatoric_std is not None and not np.isnan(self.aleatoric_std[i])
                else None
            )
            tot_val = (
                float(self.total_std[i])
                if self.total_std is not None and not np.isnan(self.total_std[i])
                else None
            )
            lo_val = float(lower[i]) if not np.isnan(lower[i]) else None
            hi_val = float(upper[i]) if not np.isnan(upper[i]) else None
            records.append(
                {
                    "predicted_log_risk": float(self.mean[i]),
                    "epistemic_uncertainty": ep_val,
                    "aleatoric_uncertainty": al_val,
                    "total_predictive_uncertainty": tot_val,
                    "prediction_interval_90": {"lower": lo_val, "upper": hi_val},
                    "uncertainty_status": self.uncertainty_status,
                }
            )
        return records


def empty_uncertainty_record() -> dict[str, Any]:
    """Return the canonical unevaluated uncertainty record (nulls, never invented)."""
    return {
        "predicted_log_risk": None,
        "epistemic_uncertainty": None,
        "aleatoric_uncertainty": None,
        "total_predictive_uncertainty": None,
        "prediction_interval_90": {"lower": None, "upper": None},
        "uncertainty_status": "not_evaluated",
    }
