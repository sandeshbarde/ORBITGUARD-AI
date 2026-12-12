"""3D Earth display control components for ORBITGUARD AI."""

from __future__ import annotations

import streamlit as st


def render_earth_controls(key_prefix: str = "earth") -> dict[str, bool]:
    """Render toggles for 3D Earth, equatorial plane, and coordinate axes."""
    st.markdown("**Earth & Reference Frame**")
    show_earth = st.checkbox(
        "Show 3D Earth",
        value=True,
        key=f"{key_prefix}_show_earth",
    )
    show_equatorial_plane = st.checkbox(
        "Show Equatorial Plane",
        value=True,
        key=f"{key_prefix}_show_eq_plane",
    )
    show_axes = st.checkbox(
        "Show Coordinate Axes (ECI/XYZ)",
        value=True,
        key=f"{key_prefix}_show_axes",
    )
    return {
        "show_earth": show_earth,
        "show_equatorial_plane": show_equatorial_plane,
        "show_axes": show_axes,
    }
