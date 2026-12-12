"""Metric card and status badge components for ORBITGUARD AI."""

from __future__ import annotations

from typing import Any

import streamlit as st

_STATUS_COLORS = {
    "ok": ("#10B981", "rgba(16, 185, 129, 0.14)"),
    "nominal": ("#10B981", "rgba(16, 185, 129, 0.14)"),
    "warning": ("#F59E0B", "rgba(245, 158, 11, 0.14)"),
    "caution": ("#F59E0B", "rgba(245, 158, 11, 0.14)"),
    "danger": ("#EF4444", "rgba(239, 68, 68, 0.14)"),
    "critical": ("#EF4444", "rgba(239, 68, 68, 0.14)"),
    "info": ("#38BDF8", "rgba(56, 189, 248, 0.14)"),
    "neutral": ("#94A3B8", "rgba(148, 163, 184, 0.12)"),
}


def render_status_badge(label: str, status: str = "neutral") -> str:
    """Return HTML for a compact status badge."""
    fg, bg = _STATUS_COLORS.get(status.lower(), _STATUS_COLORS["neutral"])
    return (
        f'<span style="background-color: {bg}; color: {fg}; '
        f"border: 1px solid {fg}; border-radius: 999px; "
        f'padding: 2px 9px; font-size: 0.75rem; font-weight: 600;">'
        f"{label}</span>"
    )


def render_metric_card(
    label: str,
    value: str | int | float,
    delta: str | None = None,
    status: str = "info",
    help_text: str | None = None,
) -> None:
    """Render a styled dark-navy metric card."""
    fg, _ = _STATUS_COLORS.get(status.lower(), _STATUS_COLORS["info"])
    delta_html = (
        f'<div style="color: #94A3B8; font-size: 0.78rem; margin-top: 4px;">{delta}</div>'
        if delta is not None
        else ""
    )
    title_attr = f' title="{help_text}"' if help_text else ""
    st.markdown(
        f"""
        <div{title_attr} style="
            background-color: #111827;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-top: 3px solid {fg};
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 8px;
        ">
            <div style="color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em;">
                {label}
            </div>
            <div style="color: #F8FAFC; font-size: 1.45rem; font-weight: 700; margin-top: 4px;">
                {value}
            </div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_row(
    metrics: list[dict[str, Any]],
    columns: int | None = None,
) -> None:
    """Render a row of metric cards.

    Each dict in `metrics` supports: label, value, delta (optional),
    status (optional), help_text (optional).
    """
    if not metrics:
        return
    num_cols = columns or len(metrics)
    cols = st.columns(num_cols)
    for idx, item in enumerate(metrics):
        with cols[idx % num_cols]:
            render_metric_card(
                label=str(item.get("label", "")),
                value=item.get("value", "N/A"),
                delta=item.get("delta"),
                status=str(item.get("status", "info")),
                help_text=item.get("help_text"),
            )
