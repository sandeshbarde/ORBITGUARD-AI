"""Conjunction event details component for ORBITGUARD AI."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.components.data_table import render_key_value_table


def render_conjunction_details(
    conjunction_data: dict[str, Any] | None,
    is_synthetic: bool = False,
) -> None:
    """Render conjunction geometry details (TCA, miss distance, relative velocity)."""
    if is_synthetic:
        st.warning(
            "Illustrative Visualization: Actual 3D orbital state vectors are unavailable "
            "in this record; synthetic geometry is shown for demonstration only."
        )
    if not conjunction_data:
        st.info("No conjunction geometry details available.")
        return
    render_key_value_table(conjunction_data, title="Conjunction Geometry")
