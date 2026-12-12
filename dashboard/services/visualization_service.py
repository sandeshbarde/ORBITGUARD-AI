"""Plotly visualization service with aerospace dark-navy styling."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.config import PLOTLY_LAYOUT_DEFAULTS, THEME


def apply_aerospace_theme(fig: go.Figure, title: str | None = None) -> go.Figure:
    """Apply consistent dark-navy aerospace styling to a Plotly figure."""
    layout_kwargs = dict(PLOTLY_LAYOUT_DEFAULTS)
    if title:
        layout_kwargs["title"] = {"text": title, "x": 0.02}
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="rgba(30, 41, 59, 0.7)", zerolinecolor="rgba(51, 65, 85, 0.7)")
    fig.update_yaxes(gridcolor="rgba(30, 41, 59, 0.7)", zerolinecolor="rgba(51, 65, 85, 0.7)")
    return fig


def plot_risk_distribution(df: pd.DataFrame, risk_col: str = "risk") -> go.Figure:
    """Create a histogram of collision log-risk values."""
    if df is None or df.empty or risk_col not in df.columns:
        fig = go.Figure()
        return apply_aerospace_theme(fig, title="Collision Log-Risk Distribution (No Data)")

    fig = px.histogram(
        df,
        x=risk_col,
        nbins=40,
        color_discrete_sequence=[THEME["accent_cyan"]],
    )
    fig.update_traces(marker_line_color=THEME["bg_primary"], marker_line_width=0.6)
    fig.update_layout(xaxis_title="Log10 Collision Risk", yaxis_title="CDM Count")
    return apply_aerospace_theme(fig, title="Collision Log-Risk Distribution")


def plot_tca_timeline(
    df: pd.DataFrame,
    time_col: str = "time_to_tca",
    risk_col: str = "risk",
    max_points: int = 2000,
) -> go.Figure:
    """Create a scatter plot of collision log-risk vs. time to closest approach (TCA)."""
    if df is None or df.empty or time_col not in df.columns or risk_col not in df.columns:
        fig = go.Figure()
        return apply_aerospace_theme(fig, title="Risk vs. Time to TCA (No Data)")

    plot_df = df[[time_col, risk_col]].dropna()
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(n=max_points, random_state=42)

    fig = px.scatter(
        plot_df,
        x=time_col,
        y=risk_col,
        color=risk_col,
        color_continuous_scale=["#0EA5E9", "#F59E0B", "#EF4444"],
        opacity=0.72,
    )
    fig.update_layout(xaxis_title="Time to TCA (days)", yaxis_title="Log10 Collision Risk")
    return apply_aerospace_theme(fig, title="Collision Risk vs. Time to TCA")


def plot_missingness_bar(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Create a horizontal bar chart of top columns by missingness percentage."""
    if df is None or df.empty:
        fig = go.Figure()
        return apply_aerospace_theme(fig, title="Feature Missingness (No Data)")

    missing_pct = (df.isna().mean() * 100.0).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0].head(top_n)
    if missing_pct.empty:
        fig = go.Figure()
        return apply_aerospace_theme(fig, title="Feature Missingness (0% Missing)")

    fig = go.Figure(
        go.Bar(
            x=missing_pct.values[::-1],
            y=missing_pct.index[::-1],
            orientation="h",
            marker_color=THEME["accent_blue"],
        )
    )
    fig.update_layout(xaxis_title="Missing (%)", yaxis_title="Feature")
    return apply_aerospace_theme(fig, title=f"Top {len(missing_pct)} Features by Missingness")


def plot_uncertainty_intervals(records: list[dict[str, Any]], max_items: int = 50) -> go.Figure:
    """Plot predicted log-risk with 90% prediction intervals from UncertaintyAwarePipeline."""
    if not records:
        fig = go.Figure()
        return apply_aerospace_theme(fig, title="Prediction Intervals (No Records)")

    subset = records[:max_items]
    indices = list(range(len(subset)))
    preds = [r.get("predicted_log_risk") for r in subset]
    lowers = [
        (r["prediction_interval"]["lower"] if isinstance(r.get("prediction_interval"), dict) else None)
        for r in subset
    ]
    uppers = [
        (r["prediction_interval"]["upper"] if isinstance(r.get("prediction_interval"), dict) else None)
        for r in subset
    ]

    fig = go.Figure()
    if any(v is not None for v in uppers) and any(v is not None for v in lowers):
        err_plus = [
            (u - p) if (u is not None and p is not None) else 0.0
            for u, p in zip(uppers, preds)
        ]
        err_minus = [
            (p - l) if (l is not None and p is not None) else 0.0
            for l, p in zip(lowers, preds)
        ]
        fig.add_trace(
            go.Scatter(
                x=indices,
                y=preds,
                mode="markers",
                name="Predicted Log-Risk",
                marker={"color": THEME["accent_cyan"], "size": 7},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": err_plus,
                    "arrayminus": err_minus,
                    "color": "rgba(56, 189, 248, 0.55)",
                },
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=indices,
                y=preds,
                mode="markers",
                name="Predicted Log-Risk",
                marker={"color": THEME["accent_cyan"], "size": 7},
            )
        )

    fig.update_layout(xaxis_title="CDM Sample Index", yaxis_title="Predicted Log10 Risk")
    return apply_aerospace_theme(fig, title="Predicted Risk & Uncertainty Intervals")
