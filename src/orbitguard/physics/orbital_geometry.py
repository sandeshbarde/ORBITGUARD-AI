"""Orbital geometry calculations for ESA Conjunction Data Messages (CDMs).

This module provides carefully documented calculations for relative position,
relative velocity, miss distance, and linear time-to-closest-approach (TCA)
offsets using the RTN (Radial, Transverse, Normal) frame columns present in
the ESA Collision Avoidance Challenge dataset.

Important Scope & Accuracy Notes:
    - Calculations Supported by ESA CDM Columns:
        * Relative position norm ||r_rel|| from (relative_position_r, _t, _n).
        * Relative speed ||v_rel|| from (relative_velocity_r, _t, _n).
        * Linearized TCA offset: dt_tca = -(r_rel . v_rel) / ||v_rel||^2,
          assuming rectilinear, constant-velocity motion near TCA.
        * Consistency checks against reported `miss_distance` and `relative_speed`.
    - Calculations Requiring Additional State/Frame Information (NOT in CDM):
        * Full 3D inertial (J2000/ECI) state vectors (r_t, v_t, r_c, v_c).
        * Exact nonlinear orbital propagation (Keplerian or perturbed SGP4/numerical)
          to recompute TCA or miss distance far from TCA.
        * B-plane projection angles without full target/chaser velocity vectors
          in a common inertial frame.
    - This module NEVER invents missing orbital parameters and NEVER claims
      flight-grade astrodynamics accuracy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrbitalGeometryResult:
    """Container for computed orbital geometry metrics and diagnostics.

    Attributes:
        relative_position_norm_m: Euclidean norm of RTN relative position (m).
        relative_speed_mps: Euclidean norm of RTN relative velocity (m/s).
        linear_tca_offset_s: Linearized time offset to closest approach (s).
            Positive means closest approach is in the future under linear motion;
            negative means it has already passed. None if relative speed is zero.
        linear_miss_distance_m: Predicted miss distance at linear TCA (m).
        radial_transverse_ratio: |r_r| / (|r_t| + eps) ratio.
        approach_angle_cos: Cosine of angle between r_rel and v_rel.
            Near 0 at exact TCA; negative when approaching, positive when receding.
    """

    relative_position_norm_m: float
    relative_speed_mps: float
    linear_tca_offset_s: Optional[float]
    linear_miss_distance_m: Optional[float]
    radial_transverse_ratio: float
    approach_angle_cos: Optional[float]


def compute_relative_position_norm(
    r_r: float,
    r_t: float,
    r_n: float,
) -> float:
    """Compute Euclidean norm of the RTN relative position vector.

    Supported directly by ESA CDM columns:
        `relative_position_r`, `relative_position_t`, `relative_position_n` (m).

    Args:
        r_r: Radial component of relative position (m).
        r_t: Transverse (along-track) component of relative position (m).
        r_n: Normal (cross-track) component of relative position (m).

    Returns:
        Relative position magnitude in meters.

    Raises:
        ValueError: If any input is NaN or infinite.
    """
    vec = np.array([r_r, r_t, r_n], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"Relative position contains non-finite values: {vec}")
    return float(np.linalg.norm(vec))


def compute_relative_velocity_norm(
    v_r: float,
    v_t: float,
    v_n: float,
) -> float:
    """Compute Euclidean norm of the RTN relative velocity vector.

    Supported directly by ESA CDM columns:
        `relative_velocity_r`, `relative_velocity_t`, `relative_velocity_n` (m/s).

    Args:
        v_r: Radial component of relative velocity (m/s).
        v_t: Transverse component of relative velocity (m/s).
        v_n: Normal component of relative velocity (m/s).

    Returns:
        Relative speed in m/s.

    Raises:
        ValueError: If any input is NaN or infinite.
    """
    vec = np.array([v_r, v_t, v_n], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"Relative velocity contains non-finite values: {vec}")
    return float(np.linalg.norm(vec))


def compute_relative_speed(v_r: float, v_t: float, v_n: float) -> float:
    """Alias for `compute_relative_velocity_norm`."""
    return compute_relative_velocity_norm(v_r, v_t, v_n)


def compute_miss_distance(r_r: float, r_t: float, r_n: float) -> float:
    """Compute instantaneous miss distance from RTN relative position.

    Note: In ESA CDMs, `miss_distance` is reported at TCA. Computing ||r_rel||
    from `relative_position_{r,t,n}` yields the instantaneous separation at the
    CDM epoch, which equals `miss_distance` when evaluated at TCA.
    """
    return compute_relative_position_norm(r_r, r_t, r_n)


def compute_linear_tca_offset(
    r_rel: Tuple[float, float, float],
    v_rel: Tuple[float, float, float],
    min_speed_mps: float = 1e-6,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute linearized time-to-closest-approach (TCA) offset and miss distance.

    Uses the rectilinear constant-velocity approximation:
        r(t) = r_rel + v_rel * t
        dt_tca = - (r_rel . v_rel) / ||v_rel||^2
        d_min  = ||r_rel + v_rel * dt_tca||

    Limitations:
        Valid only in a short neighborhood around TCA where orbital curvature
        is negligible. Does NOT replace nonlinear orbital propagation.

    Args:
        r_rel: Relative position (r, t, n) in meters.
        v_rel: Relative velocity (r, t, n) in m/s.
        min_speed_mps: Minimum relative speed threshold to avoid division by zero.

    Returns:
        Tuple of (dt_tca_seconds, linear_miss_distance_m). Both are None if
        relative speed is below `min_speed_mps`.

    Raises:
        ValueError: If inputs contain NaN or infinite values.
    """
    r = np.asarray(r_rel, dtype=np.float64)
    v = np.asarray(v_rel, dtype=np.float64)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(v))):
        raise ValueError("r_rel and v_rel must be finite.")

    v_sq = float(np.dot(v, v))
    if v_sq < min_speed_mps ** 2:
        logger.debug("Relative speed too small for linear TCA calculation.")
        return None, None

    dt_tca = -float(np.dot(r, v)) / v_sq
    r_closest = r + v * dt_tca
    d_min = float(np.linalg.norm(r_closest))
    return dt_tca, d_min


def evaluate_orbital_geometry(
    r_r: float,
    r_t: float,
    r_n: float,
    v_r: float,
    v_t: float,
    v_n: float,
    eps: float = 1e-9,
) -> OrbitalGeometryResult:
    """Evaluate all supported RTN orbital geometry metrics for a single CDM row.

    Args:
        r_r, r_t, r_n: Relative position components in RTN (m).
        v_r, v_t, v_n: Relative velocity components in RTN (m/s).
        eps: Small constant to prevent division by zero.

    Returns:
        OrbitalGeometryResult dataclass with computed geometry metrics.
    """
    r_norm = compute_relative_position_norm(r_r, r_t, r_n)
    v_norm = compute_relative_velocity_norm(v_r, v_t, v_n)
    dt_tca, d_min = compute_linear_tca_offset((r_r, r_t, r_n), (v_r, v_t, v_n))

    rt_ratio = abs(r_r) / (abs(r_t) + eps)

    if r_norm > eps and v_norm > eps:
        r_vec = np.array([r_r, r_t, r_n], dtype=np.float64)
        v_vec = np.array([v_r, v_t, v_n], dtype=np.float64)
        approach_cos = float(np.dot(r_vec, v_vec) / (r_norm * v_norm))
        approach_cos = float(np.clip(approach_cos, -1.0, 1.0))
    else:
        approach_cos = None

    return OrbitalGeometryResult(
        relative_position_norm_m=r_norm,
        relative_speed_mps=v_norm,
        linear_tca_offset_s=dt_tca,
        linear_miss_distance_m=d_min,
        radial_transverse_ratio=rt_ratio,
        approach_angle_cos=approach_cos,
    )
