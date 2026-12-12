"""Plotly 3D satellite marker and velocity vector rendering."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from .visualization_data import OrbitalState


def create_satellite_marker_trace(
    state: OrbitalState,
    color: str = "#38bdf8",
    symbol: str = "circle",
    size: int = 7,
) -> go.Scatter3d:
    """Render a 3D marker for a satellite's position."""
    r = state.position_km
    speed_str = (
        f"{float(np.linalg.norm(state.velocity_km_s)):.3f} km/s"
        if state.velocity_km_s is not None
        else "N/A"
    )
    epoch_str = state.epoch or "N/A"
    hover = (
        f"<b>{state.name}</b><br>"
        f"Frame: {state.frame.value}<br>"
        f"Epoch: {epoch_str}<br>"
        f"Pos: ({r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}) km<br>"
        f"Speed: {speed_str}"
        "<extra></extra>"
    )
    return go.Scatter3d(
        x=[r[0]],
        y=[r[1]],
        z=[r[2]],
        mode="markers+text",
        marker=dict(size=size, color=color, symbol=symbol, line=dict(width=1, color="#ffffff")),
        text=[state.name],
        textposition="top center",
        textfont=dict(size=10, color=color),
        name=state.name,
        hovertemplate=hover,
    )


def create_velocity_vector_trace(
    state: OrbitalState,
    color: str = "#38bdf8",
    scale_s: float = 120.0,
) -> go.Scatter3d | None:
    """Render a 3D velocity vector line starting at the satellite position."""
    if state.velocity_km_s is None:
        return None
    r = state.position_km
    v_end = r + state.velocity_km_s * scale_s
    speed = float(np.linalg.norm(state.velocity_km_s))
    return go.Scatter3d(
        x=[r[0], v_end[0]],
        y=[r[1], v_end[1]],
        z=[r[2], v_end[2]],
        mode="lines",
        line=dict(color=color, width=4, dash="dash"),
        name=f"{state.name} Velocity ({speed:.2f} km/s)",
        hoverinfo="name",
    )
