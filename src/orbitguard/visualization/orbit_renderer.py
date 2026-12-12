"""Plotly 3D orbit trajectory rendering."""

from __future__ import annotations

import plotly.graph_objects as go
from .trajectory import PropagatedTrajectory


def create_orbit_trace(
    trajectory: PropagatedTrajectory,
    name: str,
    color: str = "#38bdf8",
    dash: str = "solid",
    width: int = 3,
    opacity: float = 0.85,
) -> go.Scatter3d:
    """Render a 3D orbital trajectory as a Plotly Scatter3d line trace."""
    pos = trajectory.positions_km
    return go.Scatter3d(
        x=pos[:, 0],
        y=pos[:, 1],
        z=pos[:, 2],
        mode="lines",
        line=dict(color=color, width=width, dash=dash),
        opacity=opacity,
        name=f"{name} Orbit",
        hovertemplate=(
            f"<b>{name} Orbit</b><br>"
            "X: %{x:.2f} km<br>Y: %{y:.2f} km<br>Z: %{z:.2f} km"
            "<extra></extra>"
        ),
    )
