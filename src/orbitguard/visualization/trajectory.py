"""Two-body orbital trajectory propagation using SciPy RK45."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

MU_EARTH_KM3_S2 = 398600.4418


@dataclass(frozen=True)
class PropagatedTrajectory:
    """Time-sampled 3D orbital trajectory."""

    times_s: np.ndarray  # shape (N,)
    positions_km: np.ndarray  # shape (N, 3)
    velocities_km_s: np.ndarray  # shape (N, 3)


def estimate_orbital_period_s(
    position_km: np.ndarray,
    velocity_km_s: np.ndarray,
    mu_km3_s2: float = MU_EARTH_KM3_S2,
) -> float:
    """Estimate Keplerian orbital period in seconds from state vector."""
    r = float(np.linalg.norm(position_km))
    v2 = float(np.dot(velocity_km_s, velocity_km_s))
    inv_a = 2.0 / r - v2 / mu_km3_s2
    if inv_a <= 0.0:
        # Parabolic/hyperbolic fallback: 90 minutes window
        return 5400.0
    a = 1.0 / inv_a
    return float(2.0 * np.pi * np.sqrt((a**3) / mu_km3_s2))


def _two_body_rhs(_t: float, state: np.ndarray, mu: float) -> np.ndarray:
    r = state[:3]
    v = state[3:]
    r_norm = np.linalg.norm(r)
    acc = -mu * r / (r_norm**3)
    return np.concatenate((v, acc))


def propagate_two_body(
    position_km: np.ndarray,
    velocity_km_s: np.ndarray,
    duration_s: float | None = None,
    num_points: int = 200,
    mu_km3_s2: float = MU_EARTH_KM3_S2,
    centered: bool = True,
) -> PropagatedTrajectory:
    """Propagate a two-body orbit from (r0, v0) using SciPy RK45.

    If `centered=True`, propagates [-duration_s/2, +duration_s/2] around epoch t=0.
    """
    r0 = np.asarray(position_km, dtype=np.float64).reshape(3)
    v0 = np.asarray(velocity_km_s, dtype=np.float64).reshape(3)
    y0 = np.concatenate((r0, v0))

    if duration_s is None:
        duration_s = estimate_orbital_period_s(r0, v0, mu_km3_s2=mu_km3_s2)

    half_n = max(10, num_points // 2)
    if centered:
        t_back = np.linspace(0.0, -duration_s / 2.0, half_n)
        t_fwd = np.linspace(0.0, duration_s / 2.0, half_n)

        sol_back = solve_ivp(
            _two_body_rhs,
            (0.0, -duration_s / 2.0),
            y0,
            t_eval=t_back,
            args=(mu_km3_s2,),
            rtol=1e-7,
            atol=1e-9,
        )
        sol_fwd = solve_ivp(
            _two_body_rhs,
            (0.0, duration_s / 2.0),
            y0,
            t_eval=t_fwd,
            args=(mu_km3_s2,),
            rtol=1e-7,
            atol=1e-9,
        )

        times = np.concatenate((sol_back.t[::-1][:-1], sol_fwd.t))
        states = np.hstack((sol_back.y[:, ::-1][:, :-1], sol_fwd.y))
    else:
        t_eval = np.linspace(0.0, duration_s, num_points)
        sol = solve_ivp(
            _two_body_rhs,
            (0.0, duration_s),
            y0,
            t_eval=t_eval,
            args=(mu_km3_s2,),
            rtol=1e-7,
            atol=1e-9,
        )
        times = sol.t
        states = sol.y

    return PropagatedTrajectory(
        times_s=times,
        positions_km=states[:3, :].T,
        velocities_km_s=states[3:, :].T,
    )
