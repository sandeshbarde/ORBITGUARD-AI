"""Reusable Plotly chart components with dark navy aerospace styling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_BG_PAPER = "#0B1120"
_BG_PLOT = "#0F172A"
_GRID_COLOR = "rgba(148, 163, 184, 0.14)"
_TEXT_COLOR = "#E2E8F0"
_PALETTE = ["#38BDF8", "#22D3EE", "#10B981", "#F59E0B", "#A78BFA", "#F472B6"]


def apply_aerospace_theme(
    fig: go.Figure,
    title: str | None = None,
    height: int = 420,
) -> go.Figure:
    """Apply consistent dark navy aerospace styling to a Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": _BG_PAPER,
        "plot_bgcolor": _BG_PLOT,
        "font": {"color": _TEXT_COLOR, "family": "Inter, Segoe UI, sans-serif"},
        "height": height,
        "margin": {"l": 48, "r": 24, "t": 48 if title else 24, "b": 44},
        "xaxis": {"gridcolor": _GRID_COLOR, "zerolinecolor": _GRID_COLOR},
        "yaxis": {"gridcolor": _GRID_COLOR, "zerolinecolor": _GRID_COLOR},
        "legend": {
            "bgcolor": "rgba(15, 23, 42, 0.75)",
            "bordercolor": "rgba(56, 189, 248, 0.2)",
            "borderwidth": 1,
        },
    }
    if title is not None:
        layout_kwargs["title"] = {"text": title, "font": {"size": 15, "color": "#F8FAFC"}}
    fig.update_layout(**layout_kwargs)
    return fig


def render_plotly_chart(
    fig: go.Figure,
    key: str | None = None,
    use_container_width: bool = True,
) -> None:
    """Render a Plotly figure in Streamlit."""
    st.plotly_chart(fig, width="stretch" if use_container_width else "content", key=key)


def create_histogram_figure(
    values: Sequence[float] | pd.Series,
    title: str,
    x_label: str,
    nbins: int = 30,
    color: str = "#38BDF8",
) -> go.Figure:
    """Create a styled histogram figure."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=list(values),
                nbinsx=nbins,
                marker_color=color,
                opacity=0.85,
            )
        ]
    )
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text="Count")
    return apply_aerospace_theme(fig, title=title)


def create_bar_figure(
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    x_label: str = "",
    y_label: str = "",
    color: str = "#38BDF8",
) -> go.Figure:
    """Create a styled bar chart figure."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(labels),
                y=list(values),
                marker_color=color,
                opacity=0.9,
            )
        ]
    )
    if x_label:
        fig.update_xaxes(title_text=x_label)
    if y_label:
        fig.update_yaxes(title_text=y_label)
    return apply_aerospace_theme(fig, title=title)


def create_scatter_figure(
    x: Sequence[float],
    y: Sequence[float],
    title: str,
    x_label: str,
    y_label: str,
    color: str = "#38BDF8",
    name: str = "Observations",
    add_diagonal: bool = False,
) -> go.Figure:
    """Create a styled scatter plot with optional y=x reference line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(x),
            y=list(y),
            mode="markers",
            name=name,
            marker={"color": color, "size": 6, "opacity": 0.78},
        )
    )
    if add_diagonal and len(x) > 0 and len(y) > 0:
        min_val = float(min(min(x), min(y)))
        max_val = float(max(max(x), max(y)))
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Ideal (y = x)",
                line={"color": "#94A3B8", "dash": "dash", "width": 1.5},
            )
        )
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text=y_label)
    return apply_aerospace_theme(fig, title=title)


def create_line_figure(
    x: Sequence[Any],
    series: dict[str, Sequence[float]],
    title: str,
    x_label: str,
    y_label: str,
) -> go.Figure:
    """Create a multi-series styled line chart."""
    fig = go.Figure()
    for idx, (name, y_vals) in enumerate(series.items()):
        fig.add_trace(
            go.Scatter(
                x=list(x),
                y=list(y_vals),
                mode="lines+markers",
                name=name,
                line={"color": _PALETTE[idx % len(_PALETTE)], "width": 2},
                marker={"size": 5},
            )
        )
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text=y_label)
    return apply_aerospace_theme(fig, title=title)
