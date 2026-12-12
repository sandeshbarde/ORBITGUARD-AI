"""Page 5: Bayesian Uncertainty Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import (
    apply_aerospace_theme,
    create_histogram_figure,
    render_dataframe_table,
    render_metric_row,
    render_page_header,
    render_plotly_chart,
    render_risk_panel,
    render_section_header,
    render_uncertainty_panel,
)
from dashboard.services import (
    get_default_dataset_path,
    list_registered_models,
    load_dataset_safe,
    load_model_bundle,
    plot_uncertainty_intervals,
    run_cdm_prediction,
)


def main() -> None:
    render_page_header(
        title="Bayesian Uncertainty Analysis",
        subtitle="Epistemic vs. aleatoric uncertainty decomposition and prediction intervals for log10(Pc).",
        badge="UNCERTAINTY",
        badge_color="#38BDF8",
    )

    df, err = load_dataset_safe(get_default_dataset_path(), nrows=2000)
    if err or df is None or df.empty:
        st.warning(f"Dataset unavailable: {err or 'Empty dataset'}")
        return

    models = list_registered_models()
    selected_model = st.sidebar.selectbox("Model", models if models else ["(none)"])
    if not models:
        st.info("No trained models found in the registry. Train a model first using `python scripts/train.py`.")
        return

    bundle, model_err = load_model_bundle(selected_model)
    if model_err or bundle is None:
        st.error(f"Failed to load model `{selected_model}`: {model_err}")
        return

    event_col = "event_id" if "event_id" in df.columns else None
    if event_col:
        events = df[event_col].dropna().unique().tolist()[:200]
        selected_event = st.selectbox("Select Conjunction Event", events)
        event_df = df[df[event_col] == selected_event]
    else:
        selected_event = "Row 0"
        event_df = df.iloc[[0]]

    latest_row = event_df.iloc[-1].to_dict()
    result = run_cdm_prediction(latest_row, model_name=selected_model)

    if result.get("error"):
        st.error(f"Prediction error: {result['error']}")
        return

    pred_log_risk = result.get("predicted_log_risk")
    epistemic = result.get("epistemic_std", 0.0) or 0.0
    aleatoric = result.get("aleatoric_std", 0.0) or 0.0
    total = result.get("total_std", float(np.hypot(epistemic, aleatoric))) or 0.0
    lower = result.get("lower_bound")
    upper = result.get("upper_bound")

    render_section_header("Selected Event Uncertainty", f"Event: {selected_event}")
    if pred_log_risk is not None:
        render_risk_panel(
            predicted_log_risk=float(pred_log_risk),
            event_id=str(selected_event),
            model_name=selected_model,
            note="Predicted log10(Pc) with uncertainty bounds (not a guaranteed physical probability).",
        )
    render_uncertainty_panel(
        epistemic=float(epistemic),
        aleatoric=float(aleatoric),
        total=float(total),
        lower_bound=float(lower) if lower is not None else None,
        upper_bound=float(upper) if upper is not None else None,
        confidence_level=0.95,
    )

    render_section_header("Batch Uncertainty Comparison", "Uncertainty distribution across sampled CDM records.")
    sample_n = min(len(df), 50)
    sample_df = df.iloc[:sample_n]
    records = []
    for idx, row in sample_df.iterrows():
        res = run_cdm_prediction(row.to_dict(), model_name=selected_model)
        if not res.get("error") and res.get("predicted_log_risk") is not None:
            records.append(
                {
                    "id": str(row.get("event_id", idx)),
                    "predicted_log_risk": float(res["predicted_log_risk"]),
                    "epistemic_std": float(res.get("epistemic_std") or 0.0),
                    "aleatoric_std": float(res.get("aleatoric_std") or 0.0),
                    "total_std": float(res.get("total_std") or 0.0),
                    "lower_bound": res.get("lower_bound"),
                    "upper_bound": res.get("upper_bound"),
                }
            )

    if records:
        rec_df = pd.DataFrame(records)
        render_metric_row(
            [
                {"label": "Mean Epistemic Std", "value": f"{rec_df['epistemic_std'].mean():.4f}"},
                {"label": "Mean Aleatoric Std", "value": f"{rec_df['aleatoric_std'].mean():.4f}"},
                {"label": "Mean Total Std", "value": f"{rec_df['total_std'].mean():.4f}"},
                {"label": "Sampled Records", "value": str(len(rec_df))},
            ]
        )

        col1, col2 = st.columns(2)
        with col1:
            fig_hist = create_histogram_figure(
                rec_df["total_std"],
                title="Total Uncertainty Distribution",
                xaxis_title="Total Std (log10 Pc)",
            )
            render_plotly_chart(fig_hist, key="unc_hist")
        with col2:
            fig_scatter = go.Figure()
            fig_scatter.add_trace(
                go.Scatter(
                    x=rec_df["epistemic_std"],
                    y=rec_df["aleatoric_std"],
                    mode="markers",
                    marker=dict(color="#38BDF8", size=7, opacity=0.8),
                    text=rec_df["id"],
                    name="Events",
                )
            )
            fig_scatter.update_layout(
                xaxis_title="Epistemic Std",
                yaxis_title="Aleatoric Std",
            )
            apply_aerospace_theme(fig_scatter, title="Epistemic vs. Aleatoric Uncertainty")
            render_plotly_chart(fig_scatter, key="unc_scatter")

        fig_int = plot_uncertainty_intervals(records, max_items=30)
        render_plotly_chart(fig_int, key="unc_intervals")
        render_dataframe_table(rec_df, title="Sampled Uncertainty Records", max_rows=50, key="unc_table")
    else:
        st.info("No valid batch predictions could be generated for uncertainty comparison.")


main()
