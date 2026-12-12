"""Tests for 3D orbit trajectory propagation and rendering."""

import numpy as np
import plotly.graph_objects as go

from orbitguard.visualization.coordinate_transforms import (
    keplerian_to_eci,
    km_to_meters,
    meters_to_km,
    rtn_to_eci_rotation,
)
from orbitguard.visualization.orbit_renderer import create_orbit_trace
from orbitguard.visualization.trajectory import (
    estimate_orbital_period_s,
    propagate_two_body,
)


def test_keplerian_to_eci_circular_equatorial():
    r_km, v_km_s = keplerian_to_eci(
        semi_major_axis_km=7000.0,
        eccentricity=0.0,
        inclination_deg=0.0,
        raan_deg=0.0,
        arg_periapsis_deg=0.0,
        true_anomaly_deg=0.0,
    )
    assert np.allclose(r_km, [7000.0, 0.0, 0.0], atol=1e-6)
    assert np.isclose(v_km_s[0], 0.0, atol=1e-6)
    assert v_km_s[1] > 0.0
    assert np.isclose(v_km_s[2], 0.0, atol=1e-6)


def test_unit_conversions_and_rtn_rotation():
    vec_km = np.array([7000.0, 0.0, 0.0])
    vec_m = km_to_meters(vec_km)
    assert np.allclose(vec_m, [7_000_000.0, 0.0, 0.0])
    assert np.allclose(meters_to_km(vec_m), vec_km)

    r = np.array([7000.0, 0.0, 0.0])
    v = np.array([0.0, 7.5, 0.0])
    rot = rtn_to_eci_rotation(r, v)
    assert rot.shape == (3, 3)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)


def test_propagate_two_body_and_orbit_trace():
    r0 = np.array([6928.0, 0.0, 0.0])
    v0 = np.array([0.0, 7.58, 0.0])
    period = estimate_orbital_period_s(r0, v0)
    assert period > 4000.0

    traj = propagate_two_body(r0, v0, num_points=50, centered=True)
    assert traj.positions_km.shape == traj.velocities_km_s.shape
    assert traj.positions_km.shape[1] == 3
    assert len(traj.times_s) == traj.positions_km.shape[0]

    trace = create_orbit_trace(traj, name="Target", color="#38bdf8")
    assert isinstance(trace, go.Scatter3d)
    assert trace.name == "Target Orbit"
    assert len(trace.x) == traj.positions_km.shape[0]
