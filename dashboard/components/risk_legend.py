"""Risk and 3D marker legend component for ORBITGUARD AI."""

from __future__ import annotations

import streamlit as st


def render_risk_legend(include_3d_markers: bool = True) -> None:
    """Render a compact aerospace legend for risk levels and 3D markers."""
    st.markdown(
        """
        <div style="
            background-color: #111827;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 0.82rem;
            color: #CBD5E1;
        ">
            <div style="font-weight: 600; color: #F8FAFC; margin-bottom: 6px;">
                Risk &amp; Marker Legend
            </div>
            <div><span style="color: #10B981;">●</span> Low Risk Estimate (&lt; -6.0 log10)</div>
            <div><span style="color: #F59E0B;">●</span> Moderate Risk Estimate (-6.0 to -4.0 log10)</div>
            <div><span style="color: #EF4444;">●</span> High Risk Estimate (&ge; -4.0 log10)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if include_3d_markers:
        st.caption(
            "3D Markers: Cyan = Satellite A | Amber = Satellite B | "
            "Red = TCA / Closest Approach | Violet = Covariance Ellipsoid"
        )
