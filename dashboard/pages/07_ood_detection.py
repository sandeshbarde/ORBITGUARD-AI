"""Page 7: Out-of-Distribution (OOD) Detection & Feature Drift."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import (
    apply_aerospace_theme,
    create_bar_figure,
    create_histogram_figure,
    render_dataframe_table,
    render_metric_row,
    render_page_header,
    render_plotly_chart,
    render_section_header,
)
from dashboard.services import (
    get_default_dataset_path,
    list_registered_models,
    load_dataset_safe,
    run_cdm_prediction,
)


def main() -> None:
    render_page_header(
        title="Out-of-Distribution (OOD) Detection",
        subtitle="Feature drift, unusual feature combinations, and reliability warnings for incoming CDM records.",
        badge="OOD MONITOR",
        badge_color="#F59E0B",
    )

    st.info(
        "**Scientific Note**: An OOD score measures how unusual an input CDM is relative to the training distribution. "
        "It is **never** a collision probability and **never** a direct measure of model error."
    )

    df, err = load_dataset_safe(get_default_dataset_path(), nrows=1000)
    if err or df is None or df.empty:
        st.warning(f"Dataset unavailable: {err or 'Empty dataset'}")
        return

    models = list_registered_models()
    if not models:
        st.info("No trained models found in the registry. Train a model first using `python scripts/train.py`.")
        return

    selected_model = st.sidebar.selectbox("Model", models)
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

    ood_flag = bool(result.get("is_ood", False))
    ood_score = result.get("ood_score")
    ood_status_str = "OOD DETECTED" if ood_flag else "IN-DISTRIBUTION"

    render_metric_row(
        [
            {"label": "OOD Status", "value": ood_status_str, "status": "warning" if ood_flag else "ok"},
            {"label": "OOD Score", "value": f"{ood_score:.4f}" if ood_score is not None else "N/A"},
            {"label": "Model", "value": selected_model},
            {"label": "Event", "value": str(selected_event)},
        ]
    )

    if ood_flag:
        st.warning(
            "**Reliability Warning**: This conjunction record is flagged as Out-of-Distribution. "
            "Human operator review is recommended before relying on model outputs."
        )

    render_section_header("Feature Drift & Distribution Comparison", "Z-score deviation of the selected event vs. dataset baseline.")
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ("risk", "event_id")]
    drift_rows = []
    for col in numeric_cols[:40]:
        col_series = df[col].dropna()
        if len(col_series) < 5:
            continue
        mean_val = float(col_series.mean())
        std_val = float(col_series.std())
        val = latest_row.get(col)
        if val is not None and pd.notna(val) and std_val > 1e-12:
            z_score = abs((float(val) - mean_val) / std_val)
            drift_rows.append({"feature": col, "value": float(val), "mean": mean_val, "std": std_val, "abs_z_score": z_score})

    if drift_rows:
        drift_df = pd.DataFrame(drift_rows).sort_values("abs_z_score", ascending=False)
        top_drift = drift_df.head(15)
        fig_drift = create_bar_figure(
            x=top_drift["feature"],
            y=top_drift["abs_z_score"],
            title="Top 15 Feature Deviations (|Z-Score|)",
            xaxis_title="Feature",
            yaxis_title="|Z-Score|",
        )
        render_plotly_chart(fig_drift, key="ood_drift_bar")

        selected_feat = st.selectbox("Inspect Feature Distribution", drift_df["feature"].tolist())
        fig_dist = create_histogram_figure(df[selected_feat], title=f"Baseline Distribution: {selected_feat}", xaxis_title=selected_feat)
        val_sel = latest_row.get(selected_feat)
        if val_sel is not None and pd.notna(val_sel):
            fig_dist.add_vline(x=float(val_sel), line_color="#EF4444", line_width=2, annotation_text="Selected Event")
        render_plotly_chart(fig_dist, key="ood_feat_dist")

        unusual = drift_df[drift_df["abs_z_score"] >= 3.0]
        if not unusual.empty:
            st.warning(f"{len(unusual)} feature(s) exceed |Z| >= 3.0 for this event.")
        render_dataframe_table(drift_df.head(30), title="Feature Deviation Summary", key="ood_drift_table")
    else:
        st.info("Insufficient numeric features to compute feature drift.")


main()
