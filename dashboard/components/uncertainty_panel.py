"""Uncertainty decomposition panel for ORBITGUARD AI."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import apply_aerospace_theme
from dashboard.components.metric_cards import render_metric_row


def create_uncertainty_breakdown_figure(
    epistemic: float,
    aleatoric: float,
    total: float,
) -> go.Figure:
    """Create a bar chart comparing epistemic, aleatoric, and total uncertainty."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Epistemic (Model)", "Aleatoric (Data)", "Total Uncertainty"],
                y=[epistemic, aleatoric, total],
                marker_color=["#38BDF8", "#22D3EE", "#A78BFA"],
            )
        ]
    )
    fig.update_yaxes(title_text="Uncertainty (std / scale)")
    return apply_aerospace_theme(fig, title="Uncertainty Decomposition", height=320)


def render_uncertainty_panel(
    epistemic: float | None,
    aleatoric: float | None,
    total: float | None,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    confidence_level: float = 0.95,
) -> None:
    """Render epistemic, aleatoric, total uncertainty and prediction interval."""
    if epistemic is None and aleatoric is None and total is None:
        st.info("Uncertainty decomposition is not available for the current prediction.")
        return

    metrics = [
        {
            "label": "Epistemic Uncertainty",
            "value": f"{epistemic:.4f}" if epistemic is not None else "N/A",
            "status": "info",
        },
        {
            "label": "Aleatoric Uncertainty",
            "value": f"{aleatoric:.4f}" if aleatoric is not None else "N/A",
            "status": "info",
        },
        {
            "label": "Total Uncertainty",
            "value": f"{total:.4f}" if total is not None else "N/A",
            "status": "warning" if (total is not None and total > 1.0) else "ok",
        },
    ]
    if lower_bound is not None and upper_bound is not None:
        metrics.append(
            {
                "label": f"{int(confidence_level * 100)}% Prediction Interval",
                "value": f"[{lower_bound:.3f}, {upper_bound:.3f}]",
                "status": "neutral",
            }
        )
    render_metric_row(metrics)
