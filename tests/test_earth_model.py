"""Tests for 3D spherical Earth model, equatorial plane, and coordinate axes."""

import numpy as np
import plotly.graph_objects as go

from orbitguard.visualization.earth_model import (
    EARTH_RADIUS_KM,
    create_coordinate_axes_traces,
    create_earth_surface_trace,
    create_equatorial_plane_trace,
)


def test_earth_surface_trace_geometry():
    trace = create_earth_surface_trace(radius_km=EARTH_RADIUS_KM, resolution=24, opacity=0.8)
    assert isinstance(trace, go.Surface)
    assert trace.opacity == 0.8
    assert trace.name == "Earth (WGS84)"
    x = np.asarray(trace.x)
    y = np.asarray(trace.y)
    z = np.asarray(trace.z)
    assert x.shape == y.shape == z.shape
    assert x.shape[1] == 24
    radii = np.sqrt(x**2 + y**2 + z**2)
    assert np.allclose(radii, EARTH_RADIUS_KM, atol=1e-6)


def test_equatorial_plane_trace():
    radius = 9000.0
    trace = create_equatorial_plane_trace(max_radius_km=radius, num_points=60)
    assert isinstance(trace, go.Scatter3d)
    x = np.asarray(trace.x)
    y = np.asarray(trace.y)
    z = np.asarray(trace.z)
    assert len(x) == 60
    assert np.allclose(z, 0.0)
    assert np.allclose(np.sqrt(x**2 + y**2), radius, atol=1e-6)


def test_coordinate_axes_traces():
    traces = create_coordinate_axes_traces(axis_length_km=8000.0, frame_label="GCRF")
    assert len(traces) == 3
    for trace, axis in zip(traces, ["X", "Y", "Z"]):
        assert isinstance(trace, go.Scatter3d)
        assert trace.name == f"GCRF {axis}-axis"
        assert trace.showlegend is False
