"""Chronological event-level feature engineering for ESA CDM sequences.

Computes per-event trajectory and evolution features ordered chronologically
by decreasing `time_to_tca` within each `event_id`.

Design Principles:
    - Never uses `risk`, `max_risk_estimate`, `max_risk_scaling`, or `event_id`
      as predictor features.
    - Preserves original DataFrame index/row order after grouped computation.
    - Uses causal (past-only) operations (cumcount, diff, shift) so future
      CDMs in an event never leak into earlier CDMs.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_EPS = 1e-9


class EventFeatureEngineer:
    """Compute causal chronological features per `event_id`."""

    def __init__(self) -> None:
        self._generated_features: List[str] = []

    def get_feature_names(self) -> List[str]:
        """Return list of feature names generated in the last `transform` call."""
        return list(self._generated_features)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute chronological event-level features.

        Args:
            df: Input CDM DataFrame containing `event_id` and `time_to_tca`.

        Returns:
            Copy of `df` with chronological event-level features appended,
            preserving the original row order.

        Raises:
            ValueError: If `df` is empty or missing `event_id` / `time_to_tca`.
        """
        if df.empty:
            raise ValueError("Cannot compute event features on an empty DataFrame.")
        if "event_id" not in df.columns or "time_to_tca" not in df.columns:
            raise ValueError("DataFrame must contain 'event_id' and 'time_to_tca' columns.")

        orig_index = df.index
        # Sort chronologically: larger time_to_tca = earlier in the event
        work = df.sort_values(
            by=["event_id", "time_to_tca"],
            ascending=[True, False],
            kind="mergesort",
        ).copy()

        generated: List[str] = []
        grp = work.groupby("event_id", sort=False)

        # 1. Causal CDM sequence count (1-based)
        work["cdm_count_so_far"] = grp.cumcount() + 1
        generated.append("cdm_count_so_far")

        # 2. Elapsed time since first CDM in this event (days)
        first_tca = grp["time_to_tca"].transform("first")
        work["cdm_time_since_first_days"] = (
            first_tca.to_numpy(dtype=np.float64)
            - work["time_to_tca"].to_numpy(dtype=np.float64)
        )
        generated.append("cdm_time_since_first_days")

        # 3. Miss distance evolution (causal diff & pct change)
        if "miss_distance" in work.columns:
            work["miss_distance_delta_m"] = grp["miss_distance"].diff()
            prev_miss = grp["miss_distance"].shift(1)
            work["miss_distance_pct_change"] = (
                work["miss_distance_delta_m"] / (prev_miss + _EPS)
            )
            generated.extend(["miss_distance_delta_m", "miss_distance_pct_change"])

        # 4. Relative speed evolution
        if "relative_speed" in work.columns:
            work["relative_speed_delta_mps"] = grp["relative_speed"].diff()
            generated.append("relative_speed_delta_mps")

        # 5. Covariance / uncertainty evolution
        if "t_pos_sigma_norm_m" in work.columns:
            work["t_sigma_norm_delta_m"] = grp["t_pos_sigma_norm_m"].diff()
            generated.append("t_sigma_norm_delta_m")
        elif "t_sigma_r" in work.columns:
            work["t_sigma_r_delta_m"] = grp["t_sigma_r"].diff()
            generated.append("t_sigma_r_delta_m")

        if "c_pos_sigma_norm_m" in work.columns:
            work["c_sigma_norm_delta_m"] = grp["c_pos_sigma_norm_m"].diff()
            generated.append("c_sigma_norm_delta_m")
        elif "c_sigma_r" in work.columns:
            work["c_sigma_r_delta_m"] = grp["c_sigma_r"].diff()
            generated.append("c_sigma_r_delta_m")

        self._generated_features = generated
        logger.info("Computed %d chronological event-level features.", len(generated))

        # Restore original row order
        return work.loc[orig_index]


def compute_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Functional wrapper around `EventFeatureEngineer.transform`."""
    return EventFeatureEngineer().transform(df)
