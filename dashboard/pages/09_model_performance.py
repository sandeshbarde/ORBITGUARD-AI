"""Page 9: Model Performance & Experiment Registry."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    create_bar_figure,
    render_dataframe_table,
    render_metric_row,
    render_page_header,
    render_plotly_chart,
    render_section_header,
)
from dashboard.services import get_model_metadata, list_registered_models


def main() -> None:
    render_page_header(
        title="Model Performance & Registry",
        subtitle="Actual recorded experiment metrics (MAE, RMSE, R², Spearman, training time, memory usage) from trained models.",
        badge="MODEL METRICS",
        badge_color="#10B981",
    )

    models = list_registered_models()
    if not models:
        st.info("No trained models found in the registry. Run `python scripts/train.py` to generate model artifacts and metrics.")
        return

    rows = []
    for name in models:
        meta = get_model_metadata(name) or {}
        metrics = meta.get("metrics", meta)
        rows.append(
            {
                "model": name,
                "mae": metrics.get("mae"),
                "rmse": metrics.get("rmse"),
                "r2": metrics.get("r2"),
                "spearman": metrics.get("spearman"),
                "training_time_s": metrics.get("training_time_s") or meta.get("training_time_s"),
                "memory_mb": metrics.get("memory_mb") or meta.get("memory_mb"),
                "created_at": meta.get("created_at", "N/A"),
            }
        )

    perf_df = pd.DataFrame(rows)
    render_metric_row(
        [
            {"label": "Registered Models", "value": str(len(models))},
            {"label": "Best MAE", "value": f"{perf_df['mae'].dropna().min():.4f}" if perf_df["mae"].notna().any() else "N/A"},
            {"label": "Best RMSE", "value": f"{perf_df['rmse'].dropna().min():.4f}" if perf_df["rmse"].notna().any() else "N/A"},
            {"label": "Best R²", "value": f"{perf_df['r2'].dropna().max():.4f}" if perf_df["r2"].notna().any() else "N/A"},
        ]
    )

    render_section_header("Model Comparison Table", "Only actual metrics recorded in model metadata are displayed.")
    render_dataframe_table(perf_df, title="Registered Model Metrics", key="perf_table")

    if perf_df["mae"].notna().any():
        col1, col2 = st.columns(2)
        with col1:
            fig_mae = create_bar_figure(
                x=perf_df["model"],
                y=perf_df["mae"].fillna(0.0),
                title="MAE by Model",
                xaxis_title="Model",
                yaxis_title="MAE",
            )
            render_plotly_chart(fig_mae, key="perf_mae")
        with col2:
            if perf_df["rmse"].notna().any():
                fig_rmse = create_bar_figure(
                    x=perf_df["model"],
                    y=perf_df["rmse"].fillna(0.0),
                    title="RMSE by Model",
                    xaxis_title="Model",
                    yaxis_title="RMSE",
                )
                render_plotly_chart(fig_rmse, key="perf_rmse")


main()
