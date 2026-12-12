"""Physics-informed feature engineering for ESA CDM datasets.

This module computes vectorized orbital geometry, covariance, and observation
quality features from ESA Conjunction Data Message (CDM) DataFrames.

Design Principles:
    - Never uses `risk`, `max_risk_estimate`, or `max_risk_scaling` as predictors.
    - Never fabricates missing data; missing inputs propagate as NaN.
    - CPU-first & memory-efficient (vectorized NumPy/Pandas operations).
    -Gracefully skips feature groups if required CDM columns are absent.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_EPS = 1e-9


def _has_columns(df: pd.DataFrame, cols: Sequence[str]) -> bool:
    """Return True if all specified columns exist in DataFrame."""
    return all(c in df.columns for c in cols)


class FeatureEngineer:
    """Vectorized physics-informed feature engineer for ESA CDM DataFrames.

    Attributes:
        include_geometry: Whether to compute RTN relative geometry features.
        include_covariance: Whether to compute covariance/uncertainty features.
        include_orbital: Whether to compute orbital element difference features.
        include_observation: Whether to compute OD observation quality features.
    """

    def __init__(
        self,
        include_geometry: bool = True,
        include_covariance: bool = True,
        include_orbital: bool = True,
        include_observation: bool = True,
    ) -> None:
        self.include_geometry = include_geometry
        self.include_covariance = include_covariance
        self.include_orbital = include_orbital
        self.include_observation = include_observation
        self._generated_features: List[str] = []

    def get_feature_names(self) -> List[str]:
        """Return list of feature names generated in the last `transform` call."""
        return list(self._generated_features)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered features and return a new DataFrame.

        Args:
            df: Input CDM DataFrame.

        Returns:
            Copy of `df` with engineered feature columns appended.

        Raises:
            ValueError: If `df` is empty.
        """
        if df.empty:
            raise ValueError("Cannot engineer features on an empty DataFrame.")

        out = df.copy()
        generated: List[str] = []

        if self.include_geometry:
            generated.extend(self._add_geometry_features(out))

        if self.include_covariance:
            generated.extend(self._add_covariance_features(out))

        if self.include_orbital:
            generated.extend(self._add_orbital_features(out))

        if self.include_observation:
            generated.extend(self._add_observation_features(out))

        self._generated_features = generated
        logger.info("Engineered %d physics/orbital features.", len(generated))
        return out

    def _add_geometry_features(self, df: pd.DataFrame) -> List[str]:
        """Add vectorized RTN relative geometry features."""
        added: List[str] = []
        pos_cols = ["relative_position_r", "relative_position_t", "relative_position_n"]
        vel_cols = ["relative_velocity_r", "relative_velocity_t", "relative_velocity_n"]

        if _has_columns(df, pos_cols):
            r_r = df["relative_position_r"].to_numpy(dtype=np.float64)
            r_t = df["relative_position_t"].to_numpy(dtype=np.float64)
            r_n = df["relative_position_n"].to_numpy(dtype=np.float64)

            r_norm = np.sqrt(r_r ** 2 + r_t ** 2 + r_n ** 2)
            df["calc_rel_pos_norm_m"] = r_norm
            df["calc_radial_transverse_ratio"] = np.abs(r_r) / (np.abs(r_t) + _EPS)
            added.extend(["calc_rel_pos_norm_m", "calc_radial_transverse_ratio"])
        else:
            r_norm = None
            logger.warning("Skipping relative position features; missing %s", pos_cols)

        if _has_columns(df, vel_cols):
            v_r = df["relative_velocity_r"].to_numpy(dtype=np.float64)
            v_t = df["relative_velocity_t"].to_numpy(dtype=np.float64)
            v_n = df["relative_velocity_n"].to_numpy(dtype=np.float64)

            v_sq = v_r ** 2 + v_t ** 2 + v_n ** 2
            v_norm = np.sqrt(v_sq)
            df["calc_rel_vel_norm_mps"] = v_norm
            added.append("calc_rel_vel_norm_mps")
        else:
            v_sq = None
            v_norm = None
            logger.warning("Skipping relative velocity features; missing %s", vel_cols)

        if r_norm is not None and v_norm is not None and v_sq is not None:
            dot_rv = r_r * v_r + r_t * v_t + r_n * v_n
            safe_v_sq = np.where(v_sq > _EPS, v_sq, np.nan)
            dt_tca = -dot_rv / safe_v_sq
            df["calc_linear_tca_offset_s"] = dt_tca

            d_min = np.sqrt(
                (r_r + v_r * dt_tca) ** 2
                + (r_t + v_t * dt_tca) ** 2
                + (r_n + v_n * dt_tca) ** 2
            )
            df["calc_linear_miss_dist_m"] = d_min

            denom = r_norm * v_norm
            safe_denom = np.where(denom > _EPS, denom, np.nan)
            df["calc_approach_angle_cos"] = np.clip(dot_rv / safe_denom, -1.0, 1.0)
            added.extend(
                [
                    "calc_linear_tca_offset_s",
                    "calc_linear_miss_dist_m",
                    "calc_approach_angle_cos",
                ]
            )

        if _has_columns(df, ["miss_distance", "relative_speed"]):
            miss = df["miss_distance"].to_numpy(dtype=np.float64)
            spd = df["relative_speed"].to_numpy(dtype=np.float64)
            df["miss_to_speed_ratio_s"] = miss / (spd + _EPS)
            added.append("miss_to_speed_ratio_s")

        return added

    def _add_covariance_features(self, df: pd.DataFrame) -> List[str]:
        """Add vectorized covariance trace, sigma norm, and Mahalanobis-like ratios."""
        added: List[str] = []
        t_sig_cols = ["t_sigma_r", "t_sigma_t", "t_sigma_n"]
        c_sig_cols = ["c_sigma_r", "c_sigma_t", "c_sigma_n"]

        t_trace: Optional[np.ndarray] = None
        c_trace: Optional[np.ndarray] = None

        if _has_columns(df, t_sig_cols):
            t_trace = (
                df["t_sigma_r"].to_numpy(dtype=np.float64) ** 2
                + df["t_sigma_t"].to_numpy(dtype=np.float64) ** 2
                + df["t_sigma_n"].to_numpy(dtype=np.float64) ** 2
            )
            df["t_pos_cov_trace"] = t_trace
            df["t_pos_sigma_norm_m"] = np.sqrt(np.maximum(t_trace, 0.0))
            added.extend(["t_pos_cov_trace", "t_pos_sigma_norm_m"])

        if _has_columns(df, c_sig_cols):
            c_trace = (
                df["c_sigma_r"].to_numpy(dtype=np.float64) ** 2
                + df["c_sigma_t"].to_numpy(dtype=np.float64) ** 2
                + df["c_sigma_n"].to_numpy(dtype=np.float64) ** 2
            )
            df["c_pos_cov_trace"] = c_trace
            df["c_pos_sigma_norm_m"] = np.sqrt(np.maximum(c_trace, 0.0))
            added.extend(["c_pos_cov_trace", "c_pos_sigma_norm_m"])

        if t_trace is not None and c_trace is not None:
            # Note: Approximate combined position variance (assumes diagonal/frame-aligned).
            comb_sigma = np.sqrt(np.maximum(t_trace + c_trace, 0.0))
            df["approx_combined_pos_sigma_m"] = comb_sigma
            added.append("approx_combined_pos_sigma_m")

            if "miss_distance" in df.columns:
                miss = df["miss_distance"].to_numpy(dtype=np.float64)
                df["miss_to_approx_sigma_ratio"] = miss / (comb_sigma + _EPS)
                added.append("miss_to_approx_sigma_ratio")

        for col, out_col in (
            ("t_position_covariance_det", "t_log_pos_cov_det"),
            ("c_position_covariance_det", "c_log_pos_cov_det"),
        ):
            if col in df.columns:
                vals = df[col].to_numpy(dtype=np.float64)
                df[out_col] = np.log(np.maximum(vals, _EPS))
                added.append(out_col)

        return added

    def _add_orbital_features(self, df: pd.DataFrame) -> List[str]:
        """Add orbital element difference and altitude spread features."""
        added: List[str] = []

        if _has_columns(df, ["t_j2k_sma", "c_j2k_sma"]):
            df["delta_sma_km"] = np.abs(
                df["t_j2k_sma"].to_numpy(dtype=np.float64)
                - df["c_j2k_sma"].to_numpy(dtype=np.float64)
            )
            added.append("delta_sma_km")

        if _has_columns(df, ["t_j2k_ecc", "c_j2k_ecc"]):
            df["delta_ecc"] = np.abs(
                df["t_j2k_ecc"].to_numpy(dtype=np.float64)
                - df["c_j2k_ecc"].to_numpy(dtype=np.float64)
            )
            added.append("delta_ecc")

        if _has_columns(df, ["t_j2k_inc", "c_j2k_inc"]):
            df["delta_inc_deg"] = np.abs(
                df["t_j2k_inc"].to_numpy(dtype=np.float64)
                - df["c_j2k_inc"].to_numpy(dtype=np.float64)
            )
            added.append("delta_inc_deg")

        if _has_columns(df, ["t_h_apo", "t_h_per"]):
            df["t_apo_per_diff_km"] = (
                df["t_h_apo"].to_numpy(dtype=np.float64)
                - df["t_h_per"].to_numpy(dtype=np.float64)
            )
            added.append("t_apo_per_diff_km")

        if _has_columns(df, ["c_h_apo", "c_h_per"]):
            df["c_apo_per_diff_km"] = (
                df["c_h_apo"].to_numpy(dtype=np.float64)
                - df["c_h_per"].to_numpy(dtype=np.float64)
            )
            added.append("c_apo_per_diff_km")

        return added

    def _add_observation_features(self, df: pd.DataFrame) -> List[str]:
        """Add orbit determination observation usage ratio features."""
        added: List[str] = []
        for prefix in ("t", "c"):
            avail_col = f"{prefix}_obs_available"
            used_col = f"{prefix}_obs_used"
            if _has_columns(df, [avail_col, used_col]):
                avail = df[avail_col].to_numpy(dtype=np.float64)
                used = df[used_col].to_numpy(dtype=np.float64)
                df[f"{prefix}_obs_usage_ratio"] = used / (avail + _EPS)
                added.append(f"{prefix}_obs_usage_ratio")
        return added


def engineer_features(
    df: pd.DataFrame,
    include_geometry: bool = True,
    include_covariance: bool = True,
    include_orbital: bool = True,
    include_observation: bool = True,
) -> pd.DataFrame:
    """Functional wrapper around `FeatureEngineer.transform`."""
    fe = FeatureEngineer(
        include_geometry=include_geometry,
        include_covariance=include_covariance,
        include_orbital=include_orbital,
        include_observation=include_observation,
    )
    return fe.transform(df)
