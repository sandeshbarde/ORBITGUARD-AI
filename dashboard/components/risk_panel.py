"""Collision risk display panel for ORBITGUARD AI."""

from __future__ import annotations

import streamlit as st


def classify_log_risk(log_risk: float) -> tuple[str, str]:
    """Classify predicted log10 collision risk into (label, hex_color)."""
    if log_risk >= -4.0:
        return "HIGH RISK ESTIMATE", "#EF4444"
    if log_risk >= -6.0:
        return "MODERATE RISK ESTIMATE", "#F59E0B"
    return "LOW RISK ESTIMATE", "#10B981"


def render_risk_panel(
    predicted_log_risk: float | None,
    event_id: str | None = None,
    model_name: str | None = None,
    note: str | None = None,
) -> None:
    """Render predicted log10 risk panel.

    Explicitly distinguishes model-estimated log10 risk from verified Pc.
    """
    if predicted_log_risk is None:
        st.info("No collision risk prediction available yet.")
        return

    label, color = classify_log_risk(predicted_log_risk)
    meta_parts = []
    if event_id is not None:
        meta_parts.append(f"Event: <b>{event_id}</b>")
    if model_name is not None:
        meta_parts.append(f"Model: <b>{model_name}</b>")
    meta_html = " &nbsp;|&nbsp; ".join(meta_parts)

    note_html = (
        f'<div style="color: #94A3B8; font-size: 0.8rem; margin-top: 8px;">{note}</div>'
        if note
        else '<div style="color: #94A3B8; font-size: 0.8rem; margin-top: 8px;">'
        "Model-estimated log10 risk (not a verified operational collision probability).</div>"
    )

    st.markdown(
        f"""
        <div style="
            background-color: #111827;
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-left: 4px solid {color};
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
        ">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94A3B8; font-size: 0.82rem; text-transform: uppercase;">
                    Predicted Log-Risk (log10)
                </span>
                <span style="color: {color}; font-size: 0.78rem; font-weight: 700;">
                    {label}
                </span>
            </div>
            <div style="color: #F8FAFC; font-size: 1.85rem; font-weight: 700; margin: 6px 0;">
                {predicted_log_risk:.4f}
            </div>
            <div style="color: #CBD5E1; font-size: 0.84rem;">{meta_html}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
