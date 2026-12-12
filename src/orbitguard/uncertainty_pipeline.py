"""Integrated uncertainty-aware prediction pipeline for ORBITGUARD AI."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _default_cdm_output() -> dict[str, Any]:
    """Return the safe default per-CDM output when components are not evaluated."""
    return {
        "predicted_log_risk": None,
        "epistemic_uncertainty": None,
        "aleatoric_uncertainty": None,
        "prediction_interval": None,
        "calibration_status": "not_evaluated",
        "ood_status": "not_evaluated",
        "reliability_status": "unknown",
        "requires_human_review": True,
    }


class UncertaintyAwarePipeline:
    """Integrates ML prediction, Bayesian uncertainty, calibration, and OOD detection.

    If OOD is detected, the prediction is flagged (`requires_human_review=True`)
    rather than pretending reliability. OOD scores are never presented as
    calibrated probabilities of error.
    """

    def __init__(
        self,
        model: Any | None = None,
        uncertainty_estimator: Any | None = None,
        calibrator: Any | None = None,
        ood_detector: Any | None = None,
    ) -> None:
        self.model = model
        self.uncertainty_estimator = uncertainty_estimator
        self.calibrator = calibrator
        self.ood_detector = ood_detector

    def predict(self, X: np.ndarray | pd.DataFrame) -> list[dict[str, Any]]:
        """Run integrated uncertainty-aware prediction for each CDM row in `X`.

        Args:
            X: Feature matrix (n_samples, n_features) without `risk` or `event_id`.

        Returns:
            List of per-CDM dictionaries with prediction, uncertainty,
            calibration_status, ood_status, reliability_status, and requires_human_review.
        """
        n_samples = len(X)
        if n_samples == 0:
            return []

        results: list[dict[str, Any]] = [_default_cdm_output() for _ in range(n_samples)]

        # 1. Point prediction
        preds: np.ndarray | None = None
        if self.model is not None:
            try:
                preds = np.asarray(self.model.predict(X), dtype=float)
                for i in range(n_samples):
                    results[i]["predicted_log_risk"] = float(preds[i])
            except Exception as exc:
                logger.warning("Point prediction failed: %s", exc)

        # 2. Bayesian uncertainty estimation
        if self.uncertainty_estimator is not None:
            try:
                if hasattr(self.uncertainty_estimator, "predict_with_uncertainty"):
                    unc = self.uncertainty_estimator.predict_with_uncertainty(X)
                    if isinstance(unc, dict):
                        mean_p = unc.get("predicted_log_risk", unc.get("mean"))
                        epi = unc.get("epistemic_uncertainty")
                        ale = unc.get("aleatoric_uncertainty")
                        pi = unc.get("prediction_interval_90")
                        for i in range(n_samples):
                            if results[i]["predicted_log_risk"] is None and mean_p is not None:
                                results[i]["predicted_log_risk"] = float(mean_p[i])
                            if epi is not None:
                                results[i]["epistemic_uncertainty"] = float(epi[i])
                            if ale is not None:
                                results[i]["aleatoric_uncertainty"] = float(ale[i])
                            if pi is not None and isinstance(pi, dict):
                                lower = pi.get("lower")
                                upper = pi.get("upper")
                                if lower is not None and upper is not None:
                                    results[i]["prediction_interval"] = {
                                        "lower": float(lower[i]),
                                        "upper": float(upper[i]),
                                    }
            except Exception as exc:
                logger.warning("Uncertainty estimation failed: %s", exc)

        # 3. Calibration
        if self.calibrator is not None and preds is not None:
            try:
                if hasattr(self.calibrator, "predict_interval"):
                    lo, hi = self.calibrator.predict_interval(preds)
                    for i in range(n_samples):
                        results[i]["prediction_interval"] = {
                            "lower": float(lo[i]),
                            "upper": float(hi[i]),
                        }
                        results[i]["calibration_status"] = "calibrated"
                elif hasattr(self.calibrator, "transform"):
                    _ = self.calibrator.transform(preds)
                    for i in range(n_samples):
                        results[i]["calibration_status"] = "calibrated"
            except Exception as exc:
                logger.warning("Calibration step failed: %s", exc)

        # 4. Out-of-distribution detection
        if self.ood_detector is not None:
            try:
                ood_out = (
                    self.ood_detector.detect(X)
                    if hasattr(self.ood_detector, "detect")
                    else self.ood_detector.predict(X)
                )
                if isinstance(ood_out, list):
                    for i in range(min(n_samples, len(ood_out))):
                        item = ood_out[i]
                        status = (
                            item.get("ood_status", "NOT_EVALUATED")
                            if isinstance(item, dict)
                            else str(item)
                        )
                        results[i]["ood_status"] = status
                elif isinstance(ood_out, dict) and "ood_status" in ood_out:
                    statuses = ood_out["ood_status"]
                    for i in range(min(n_samples, len(statuses))):
                        results[i]["ood_status"] = str(statuses[i])
            except Exception as exc:
                logger.warning("OOD detection failed: %s", exc)

        # 5. Reliability & human review gating
        for i in range(n_samples):
            ood = results[i]["ood_status"]
            cal = results[i]["calibration_status"]
            has_pred = results[i]["predicted_log_risk"] is not None

            if ood in {"HIGH_OOD", "POSSIBLE_OOD"}:
                results[i]["reliability_status"] = "unreliable_ood"
                results[i]["requires_human_review"] = True
            elif has_pred and cal == "calibrated" and ood == "IN_DISTRIBUTION":
                results[i]["reliability_status"] = "reliable"
                results[i]["requires_human_review"] = False
            elif has_pred:
                results[i]["reliability_status"] = "provisional"
                results[i]["requires_human_review"] = True
            else:
                results[i]["reliability_status"] = "unknown"
                results[i]["requires_human_review"] = True

        return results
