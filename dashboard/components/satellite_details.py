"""Satellite selection and state inspection components for ORBITGUARD AI."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.components.data_table import render_key_value_table


def render_satellite_selector(
    satellites: list[str] | None = None,
    key_prefix: str = "sat",
) -> str:
    """Render a satellite selector dropdown."""
    options = satellites or ["Satellite A (Target)", "Satellite B (Chaser)", "Both"]
    return st.selectbox(
        "Focus Satellite",
        options=options,
        index=0,
        key=f"{key_prefix}_selector",
    )


def render_satellite_details(
    satellite_data: dict[str, Any] | None,
    label: str = "Satellite Details",
) -> None:
    """Render satellite orbital state and metadata in a clean panel."""
    if not satellite_data:
        st.info(f"No state information available for {label}.")
        return
    render_key_value_table(satellite_data, title=label)
