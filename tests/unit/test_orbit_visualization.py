"""Unit tests for orbitguard.visualization.orbit_renderer."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from orbitguard.visualization.orbit_renderer import create_orbit_trace
from orbitguard.visualization.trajectory import PropagatedTrajectory


def test_create_orbit_trace_returns_scatter3d() -> None:
    positions = np.array(
        [
            [7000.0, 0.0, 0.0],
            [0.0, 7000.0, 100.0],
            [-7000.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    traj = PropagatedTrajectory(
        positions_km=positions,
        velocities_km_s=np.zeros((3, 3), dtype=float),
        times_s=np.array([0.0, 100.0, 200.0]),
    )
    trace = create_orbit_trace(traj, name="Target")
    assert isinstance(trace, go.Scatter3d)
    assert len(trace.x) == 3
    assert trace.name == "Target Orbit"
