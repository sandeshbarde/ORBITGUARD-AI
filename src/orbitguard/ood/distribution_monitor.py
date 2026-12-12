"""Distribution shift monitor combining feature drift and summary diagnostics."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

import pandas as pd

from orbitguard.ood.feature_drift import compute_feature_drift_report

logger = logging.getLogger(__name__)


class DistributionMonitor:
    """Monitors distribution shift between reference and incoming CDM batches."""

    def __init__(
        self,
        psi_bins: int = 10,
        psi_warning: float = 0.10,
        psi_critical: float = 0.25,
        ks_alpha: float = 0.01,
    ) -> None:
        self.psi_bins = psi_bins
        self.psi_warning = psi_warning
        self.psi_critical = psi_critical
        self.ks_alpha = ks_alpha

    def evaluate_shift(
        self,
        reference_df: pd.DataFrame,
        target_df: pd.DataFrame,
        features: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate dataset-level distribution shift and return summary dict."""
        drift_df = compute_feature_drift_report(
            reference_df=reference_df,
            target_df=target_df,
            features=features,
            psi_bins=self.psi_bins,
            psi_warning=self.psi_warning,
            psi_critical=self.psi_critical,
            ks_alpha=self.ks_alpha,
        )
        if drift_df.empty:
            return {
                "status": "NOT_EVALUATED",
                "n_features_checked": 0,
                "n_critical_drift": 0,
                "n_warning_drift": 0,
                "drifted_features": [],
                "drift_table": drift_df,
            }

        n_crit = int((drift_df["drift_status"] == "CRITICAL_DRIFT").sum())
        n_warn = int((drift_df["drift_status"] == "WARNING_DRIFT").sum())
        drifted = drift_df.loc[
            drift_df["drift_status"].isin(["CRITICAL_DRIFT", "WARNING_DRIFT"]),
            "feature",
        ].tolist()

        if n_crit > 0:
            status = "HIGH_SHIFT"
        elif n_warn > 0:
            status = "MODERATE_SHIFT"
        else:
            status = "STABLE"

        return {
            "status": status,
            "n_features_checked": int(len(drift_df)),
            "n_critical_drift": n_crit,
            "n_warning_drift": n_warn,
            "drifted_features": drifted,
            "drift_table": drift_df,
        }
