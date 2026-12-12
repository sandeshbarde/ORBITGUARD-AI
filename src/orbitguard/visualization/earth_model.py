"""3D spherical Earth model, equatorial reference plane, and coordinate axes."""

from __future__ import annotations

from typing import List
import numpy as np
import plotly.graph_objects as go

EARTH_RADIUS_KM = 6378.137


def create_earth_surface_trace(
    radius_km: float = EARTH_RADIUS_KM,
    resolution: int = 36,
    opacity: float = 0.92,
) -> go.Surface:
    """Create a lightweight 3D spherical Earth surface trace in kilometers."""
    u = np.linspace(0.0, 2.0 * np.pi, resolution)
    v = np.linspace(0.0, np.pi, max(16, resolution // 2))
    uu, vv = np.meshgrid(u, v)

    x = radius_km * np.cos(uu) * np.sin(vv)
    y = radius_km * np.sin(uu) * np.sin(vv)
    z = radius_km * np.cos(vv)

    # Subtle latitude-based shading for aerospace aesthetic
    surface_color = np.abs(np.cos(vv))

    return go.Surface(
        x=x,
        y=y,
        z=z,
        surfacecolor=surface_color,
        colorscale=[
            [0.0, "#0b2545"],
            [0.45, "#134074"],
            [0.8, "#1e6091"],
            [1.0, "#4ea8de"],
        ],
        showscale=False,
        opacity=opacity,
        name="Earth (WGS84)",
        hoverinfo="name",
        lighting=dict(ambient=0.65, diffuse=0.75, specular=0.25, roughness=0.6),
    )


def create_equatorial_plane_trace(
    max_radius_km: float = 8500.0,
    num_points: int = 72,
) -> go.Scatter3d:
    """Create a subtle equatorial reference ring (Z = 0) in ECI/ECEF."""
    theta = np.linspace(0.0, 2.0 * np.pi, num_points)
    x = max_radius_km * np.cos(theta)
    y = max_radius_km * np.sin(theta)
    z = np.zeros_like(theta)

    return go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines",
        line=dict(color="rgba(148, 163, 184, 0.35)", width=2, dash="dot"),
        name="Equatorial Plane (Z=0)",
        hoverinfo="name",
    )


def create_coordinate_axes_traces(
    axis_length_km: float = 8500.0,
    frame_label: str = "ECI",
) -> List[go.Scatter3d]:
    """Create X, Y, Z coordinate axis traces for the active reference frame."""
    axes = [
        ("X", [0.0, axis_length_km], [0.0, 0.0], [0.0, 0.0], "#ef4444"),
        ("Y", [0.0, 0.0], [0.0, axis_length_km], [0.0, 0.0], "#22c55e"),
        ("Z", [0.0, 0.0], [0.0, 0.0], [0.0, axis_length_km], "#3b82f6"),
    ]
    traces: List[go.Scatter3d] = []
    for axis_name, xs, ys, zs, color in axes:
        traces.append(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines+text",
                line=dict(color=color, width=3),
                text=["", f"{frame_label} {axis_name}"],
                textposition="top center",
                textfont=dict(size=10, color=color),
                name=f"{frame_label} {axis_name}-axis",
                hoverinfo="name",
                showlegend=False,
            )
        )
    return traces
