"""Coordinate and orbital element transformations with optional Astropy support."""

from __future__ import annotations

from typing import Tuple
import numpy as np

try:
    import astropy.units as u  # type: ignore  # noqa: F401
    HAS_ASTROPY = True
except ImportError:
    HAS_ASTROPY = False

MU_EARTH_KM3_S2 = 398600.4418


def meters_to_km(vec: np.ndarray) -> np.ndarray:
    """Convert a position or velocity vector from meters to kilometers."""
    return np.asarray(vec, dtype=np.float64) * 1e-3


def km_to_meters(vec: np.ndarray) -> np.ndarray:
    """Convert a position or velocity vector from kilometers to meters."""
    return np.asarray(vec, dtype=np.float64) * 1e3


def rtn_to_eci_rotation(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Compute 3x3 rotation matrix transforming RTN (Radial, Transverse, Normal) to ECI."""
    r = np.asarray(r_eci, dtype=np.float64)
    v = np.asarray(v_eci, dtype=np.float64)
    r_norm = np.linalg.norm(r)
    if r_norm == 0.0:
        raise ValueError("Position vector must be non-zero for RTN frame.")
    r_hat = r / r_norm

    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    if h_norm == 0.0:
        raise ValueError("Angular momentum vector must be non-zero for RTN frame.")
    n_hat = h / h_norm
    t_hat = np.cross(n_hat, r_hat)

    return np.column_stack((r_hat, t_hat, n_hat))


def keplerian_to_eci(
    semi_major_axis_km: float,
    eccentricity: float,
    inclination_deg: float,
    raan_deg: float,
    arg_periapsis_deg: float,
    true_anomaly_deg: float,
    mu_km3_s2: float = MU_EARTH_KM3_S2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert classical Keplerian elements to ECI position (km) and velocity (km/s)."""
    a = float(semi_major_axis_km)
    e = float(eccentricity)
    inc = np.deg2rad(inclination_deg)
    raan = np.deg2rad(raan_deg)
    argp = np.deg2rad(arg_periapsis_deg)
    nu = np.deg2rad(true_anomaly_deg)

    p = a * (1.0 - e**2)
    r_mag = p / (1.0 + e * np.cos(nu))

    r_pqw = np.array([r_mag * np.cos(nu), r_mag * np.sin(nu), 0.0], dtype=np.float64)
    v_factor = np.sqrt(mu_km3_s2 / p)
    v_pqw = np.array(
        [-v_factor * np.sin(nu), v_factor * (e + np.cos(nu)), 0.0], dtype=np.float64
    )

    c_o, s_o = np.cos(raan), np.sin(raan)
    c_w, s_w = np.cos(argp), np.sin(argp)
    c_i, s_i = np.cos(inc), np.sin(inc)

    rot = np.array(
        [
            [c_o * c_w - s_o * s_w * c_i, -c_o * s_w - s_o * c_w * c_i, s_o * s_i],
            [s_o * c_w + c_o * s_w * c_i, -s_o * s_w + c_o * c_w * c_i, -c_o * s_i],
            [s_w * s_i, c_w * s_i, c_i],
        ],
        dtype=np.float64,
    )
    return rot @ r_pqw, rot @ v_pqw
