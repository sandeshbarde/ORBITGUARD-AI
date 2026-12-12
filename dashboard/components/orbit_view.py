"""3D orbit trajectory and camera control components for ORBITGUARD AI."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st


def render_orbit_controls(
    key_prefix: str = "orbit",
    max_time_steps: int = 100,
) -> dict[str, Any]:
    """Render orbital path, uncertainty ellipsoid, time slider, and camera reset controls."""
    st.markdown("**Orbit & Uncertainty Controls**")
    show_orbits = st.checkbox(
        "Show Orbital Paths",
        value=True,
        key=f"{key_prefix}_show_orbits",
    )
    show_uncertainty = st.checkbox(
        "Show Uncertainty Ellipsoid",
        value=True,
        key=f"{key_prefix}_show_uncertainty",
    )
    time_index = st.slider(
        "Orbit Time Step",
        min_value=0,
        max_value=max(1, max_time_steps - 1),
        value=max(0, (max_time_steps - 1) // 2),
        key=f"{key_prefix}_time_slider",
    )
    reset_camera = st.button(
        "🎯 Reset 3D Camera",
        key=f"{key_prefix}_reset_camera",
        use_container_width=True,
    )
    return {
        "show_orbits": show_orbits,
        "show_uncertainty": show_uncertainty,
        "time_index": time_index,
        "reset_camera": reset_camera,
    }


def apply_camera_reset(fig: go.Figure) -> go.Figure:
    """Reset the 3D Plotly scene camera to the default aerospace perspective."""
    fig.update_layout(
        scene_camera={
            "eye": {"x": 1.6, "y": 1.6, "z": 1.1},
            "center": {"x": 0.0, "y": 0.0, "z": 0.0},
            "up": {"x": 0.0, "y": 0.0, "z": 1.0},
        }
    )
    return fig
