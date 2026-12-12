"""Data inspection, validation, and synthetic fallback for 3D conjunction visualization.

Scientific integrity rules:
- Inspect available orbital state fields, reference frame, coordinate units, epoch,
  and position/velocity availability before rendering.
- Never fabricate real satellite positions or orbital elements; if actual orbital
  state info is unavailable in ESA CDM records, provide an explicitly labeled
  illustrative visualization using synthetic data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional
import numpy as np


class ReferenceFrame(str, Enum):
    """Supported orbital reference frames."""

    ECI = "ECI"
    GCRF = "GCRF"
    EME2000 = "EME2000"
    ITRF = "ITRF"
    RTN = "RTN"
    UNKNOWN = "UNKNOWN"


class DistanceUnit(str, Enum):
    """Supported distance units."""

    KM = "km"
    M = "m"


@dataclass(frozen=True)
class OrbitalState:
    """Validated 3D orbital state vector for a single space object."""

    name: str
    position_km: np.ndarray  # shape (3,)
    velocity_km_s: Optional[np.ndarray] = None  # shape (3,)
    epoch: Optional[str] = None
    frame: ReferenceFrame = ReferenceFrame.ECI
    covariance_km2: Optional[np.ndarray] = None  # shape (3, 3) position covariance
    is_synthetic: bool = False


@dataclass(frozen=True)
class DataAvailabilityReport:
    """Audit report of what orbital fields were found vs. missing."""

    has_target_position: bool
    has_target_velocity: bool
    has_chaser_position: bool
    has_chaser_velocity: bool
    has_target_covariance: bool
    has_chaser_covariance: bool
    has_tca: bool
    has_miss_distance: bool
    frame: ReferenceFrame
    units: DistanceUnit
    is_synthetic_fallback: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ConjunctionVisualizationData:
    """Complete, validated input bundle for 3D conjunction visualization."""

    target: OrbitalState
    chaser: OrbitalState
    tca_utc: Optional[str] = None
    miss_distance_km: Optional[float] = None
    relative_speed_km_s: Optional[float] = None
    collision_probability: Optional[float] = None
    is_synthetic: bool = False
    data_source: str = "esa_cdm"
    availability: Optional[DataAvailabilityReport] = None


def _to_vec3(val: Any) -> Optional[np.ndarray]:
    """Convert a 3-element sequence/array to float64 ndarray of shape (3,), or None."""
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            return None
        return arr
    except (TypeError, ValueError):
        return None


def _to_cov3x3(val: Any) -> Optional[np.ndarray]:
    """Convert a 3x3 matrix (or 3-element diag) to (3,3) ndarray."""
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
            return 0.5 * (arr + arr.T)
        if arr.size == 3 and np.all(np.isfinite(arr)):
            return np.diag(arr.reshape(3))
        return None
    except (TypeError, ValueError):
        return None


def _parse_frame(raw: Any) -> ReferenceFrame:
    if isinstance(raw, ReferenceFrame):
        return raw
    if not raw:
        return ReferenceFrame.UNKNOWN
    s = str(raw).strip().upper()
    for member in ReferenceFrame:
        if member.value == s:
            return member
    return ReferenceFrame.UNKNOWN


def _parse_unit(raw: Any) -> DistanceUnit:
    if isinstance(raw, DistanceUnit):
        return raw
    if not raw:
        return DistanceUnit.KM
    s = str(raw).strip().lower()
    if s in ("m", "meter", "meters", "metre", "metres"):
        return DistanceUnit.M
    return DistanceUnit.KM


def create_synthetic_conjunction_data(
    miss_distance_km: float = 1.25,
    altitude_km: float = 550.0,
    tca_utc: str = "2026-01-01T12:00:00Z",
    collision_probability: Optional[float] = None,
    reason: str = "Orbital state vectors unavailable in CDM record",
) -> ConjunctionVisualizationData:
    """Create an explicitly labeled synthetic illustrative conjunction scenario.

    Used ONLY when real 3D orbital state vectors are unavailable in ESA CDM records.
    """
    r_earth = 6378.137
    r_mag = r_earth + float(altitude_km)
    mu_earth = 398600.4418
    v_circ = np.sqrt(mu_earth / r_mag)

    r_target = np.array([r_mag, 0.0, 0.0], dtype=np.float64)
    v_target = np.array([0.0, v_circ, 0.5], dtype=np.float64)
    v_target = v_target / np.linalg.norm(v_target) * v_circ

    r_chaser = np.array([r_mag, 0.0, float(miss_distance_km)], dtype=np.float64)
    v_chaser = np.array([0.0, -0.35 * v_circ, 0.9367 * v_circ], dtype=np.float64)
    v_chaser = v_chaser / np.linalg.norm(v_chaser) * v_circ

    cov_target = np.diag([0.04, 0.25, 0.02])
    cov_chaser = np.diag([0.09, 0.36, 0.05])

    rel_speed = float(np.linalg.norm(v_target - v_chaser))
    report = DataAvailabilityReport(
        has_target_position=False,
        has_target_velocity=False,
        has_chaser_position=False,
        has_chaser_velocity=False,
        has_target_covariance=False,
        has_chaser_covariance=False,
        has_tca=bool(tca_utc),
        has_miss_distance=True,
        frame=ReferenceFrame.ECI,
        units=DistanceUnit.KM,
        is_synthetic_fallback=True,
        warnings=(f"SYNTHETIC ILLUSTRATIVE DATA: {reason}",),
    )

    return ConjunctionVisualizationData(
        target=OrbitalState(
            name="Satellite A (Target - Synthetic)",
            position_km=r_target,
            velocity_km_s=v_target,
            epoch=tca_utc,
            frame=ReferenceFrame.ECI,
            covariance_km2=cov_target,
            is_synthetic=True,
        ),
        chaser=OrbitalState(
            name="Satellite B (Chaser - Synthetic)",
            position_km=r_chaser,
            velocity_km_s=v_chaser,
            epoch=tca_utc,
            frame=ReferenceFrame.ECI,
            covariance_km2=cov_chaser,
            is_synthetic=True,
        ),
        tca_utc=tca_utc,
        miss_distance_km=float(miss_distance_km),
        relative_speed_km_s=rel_speed,
        collision_probability=collision_probability,
        is_synthetic=True,
        data_source="synthetic_illustrative",
        availability=report,
    )


def inspect_and_build_conjunction_data(
    record: Optional[Mapping[str, Any]] = None,
) -> ConjunctionVisualizationData:
    """Inspect a CDM/conjunction dictionary and build validated visualization data.

    If 3D position vectors for target and chaser are missing, falls back to
    `create_synthetic_conjunction_data` with explicit synthetic labeling.
    """
    if not record:
        return create_synthetic_conjunction_data(reason="Empty or None CDM record provided")

    frame = _parse_frame(record.get("reference_frame") or record.get("frame"))
    units = _parse_unit(record.get("units") or record.get("distance_unit"))
    scale = 1e-3 if units == DistanceUnit.M else 1.0

    r_t = _to_vec3(record.get("target_position") or record.get("r_target"))
    v_t = _to_vec3(record.get("target_velocity") or record.get("v_target"))
    r_c = _to_vec3(record.get("chaser_position") or record.get("r_chaser"))
    v_c = _to_vec3(record.get("chaser_velocity") or record.get("v_chaser"))

    cov_t = _to_cov3x3(record.get("target_covariance") or record.get("cov_target"))
    cov_c = _to_cov3x3(record.get("chaser_covariance") or record.get("cov_chaser"))

    tca = record.get("tca") or record.get("tca_utc") or record.get("epoch")
    miss_dist = record.get("miss_distance_km")
    if miss_dist is None and record.get("miss_distance_m") is not None:
        miss_dist = float(record["miss_distance_m"]) * 1e-3
    elif miss_dist is not None:
        miss_dist = float(miss_dist)

    pc = record.get("collision_probability") or record.get("pc")
    pc = float(pc) if pc is not None else None

    if r_t is None or r_c is None:
        return create_synthetic_conjunction_data(
            miss_distance_km=miss_dist if miss_dist is not None else 1.25,
            tca_utc=str(tca) if tca else "2026-01-01T12:00:00Z",
            collision_probability=pc,
            reason="3D position state vectors not present in CDM record",
        )

    r_t_km = r_t * scale
    r_c_km = r_c * scale
    v_t_kms = v_t * scale if v_t is not None else None
    v_c_kms = v_c * scale if v_c is not None else None
    cov_t_km2 = cov_t * (scale**2) if cov_t is not None else None
    cov_c_km2 = cov_c * (scale**2) if cov_c is not None else None

    if miss_dist is None:
        miss_dist = float(np.linalg.norm(r_t_km - r_c_km))

    rel_speed = record.get("relative_speed_km_s")
    if rel_speed is None and v_t_kms is not None and v_c_kms is not None:
        rel_speed = float(np.linalg.norm(v_t_kms - v_c_kms))
    elif rel_speed is not None:
        rel_speed = float(rel_speed)

    warnings: list[str] = []
    if v_t_kms is None or v_c_kms is None:
        warnings.append("Velocity vector(s) missing; full orbit propagation disabled.")
    if frame == ReferenceFrame.UNKNOWN:
        warnings.append("Reference frame unspecified; assuming ECI for rendering.")
        frame = ReferenceFrame.ECI

    report = DataAvailabilityReport(
        has_target_position=True,
        has_target_velocity=v_t_kms is not None,
        has_chaser_position=True,
        has_chaser_velocity=v_c_kms is not None,
        has_target_covariance=cov_t_km2 is not None,
        has_chaser_covariance=cov_c_km2 is not None,
        has_tca=tca is not None,
        has_miss_distance=True,
        frame=frame,
        units=units,
        is_synthetic_fallback=False,
        warnings=tuple(warnings),
    )

    return ConjunctionVisualizationData(
        target=OrbitalState(
            name=str(record.get("target_name", "Satellite A (Target)")),
            position_km=r_t_km,
            velocity_km_s=v_t_kms,
            epoch=str(tca) if tca else None,
            frame=frame,
            covariance_km2=cov_t_km2,
            is_synthetic=False,
        ),
        chaser=OrbitalState(
            name=str(record.get("chaser_name", "Satellite B (Chaser)")),
            position_km=r_c_km,
            velocity_km_s=v_c_kms,
            epoch=str(tca) if tca else None,
            frame=frame,
            covariance_km2=cov_c_km2,
            is_synthetic=False,
        ),
        tca_utc=str(tca) if tca else None,
        miss_distance_km=miss_dist,
        relative_speed_km_s=rel_speed,
        collision_probability=pc,
        is_synthetic=False,
        data_source=str(record.get("data_source", "esa_cdm")),
        availability=report,
    )
