"""Page 6: Risk Calibration & Residual Analysis."""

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
        title="Risk Calibration & Residual Analysis",
        subtitle="Calibration curves, residual distributions, prediction interval coverage, and risk-range diagnostics.",
        badge="CALIBRATION",
        badge_color="#22D3EE",
    )

    df, err = load_dataset_safe(get_default_dataset_path(), nrows=1000)
    if err or df is None or df.empty:
        st.warning(f"Dataset unavailable: {err or 'Empty dataset'}")
        return

    if "risk" not in df.columns:
        st.info("Ground-truth `risk` column is not present in this dataset; calibration evaluation requires observed `risk`.")
        return

    models = list_registered_models()
    if not models:
        st.info("No trained models found in the registry. Train a model first using `python scripts/train.py`.")
        return

    selected_model = st.sidebar.selectbox("Model", models)
    sample_n = st.sidebar.slider("Sample Size", min_value=20, max_value=min(300, len(df)), value=min(100, len(df)))

    eval_df = df.dropna(subset=["risk"]).iloc[:sample_n]
    preds, trues, lowers, uppers = [], [], [], []
    for _, row in eval_df.iterrows():
        res = run_cdm_prediction(row.to_dict(), model_name=selected_model)
        if not res.get("error") and res.get("predicted_log_risk") is not None:
            preds.append(float(res["predicted_log_risk"]))
            trues.append(float(row["risk"]))
            lowers.append(res.get("lower_bound"))
            uppers.append(res.get("upper_bound"))

    if not preds:
        st.warning("No valid predictions generated for calibration analysis.")
        return

    y_pred = np.array(preds)
    y_true = np.array(trues)
    residuals = y_true - y_pred
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    bias = float(np.mean(residuals))

    coverage = None
    valid_bounds = [(l, u, t) for l, u, t in zip(lowers, uppers, trues) if l is not None and u is not None]
    if valid_bounds:
        covered = sum(1 for l, u, t in valid_bounds if l <= t <= u)
        coverage = covered / len(valid_bounds)

    render_metric_row(
        [
            {"label": "Calibration MAE", "value": f"{mae:.4f}"},
            {"label": "Calibration RMSE", "value": f"{rmse:.4f}"},
            {"label": "Mean Residual Bias", "value": f"{bias:+.4f}"},
            {"label": "95% Interval Coverage", "value": f"{coverage:.1%}" if coverage is not None else "N/A"},
        ]
    )

    render_section_header("Calibration Curve (Predicted vs. Observed)", "Binned mean predicted vs. observed log10(Pc).")
    n_bins = st.slider("Calibration Bins", min_value=4, max_value=15, value=8)
    bins = np.linspace(float(y_pred.min()), float(y_pred.max()) + 1e-9, n_bins + 1)
    bin_pred, bin_true, bin_counts = [], [], []
    for i in range(n_bins):
        mask = (y_pred >= bins[i]) & (y_pred < bins[i + 1])
        if mask.any():
            bin_pred.append(float(y_pred[mask].mean()))
            bin_true.append(float(y_true[mask].mean()))
            bin_counts.append(int(mask.sum()))

    fig_cal = go.Figure()
    min_val = min(float(y_pred.min()), float(y_true.min()))
    max_val = max(float(y_pred.max()), float(y_true.max()))
    fig_cal.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Calibration (y = x)",
            line=dict(color="#94A3B8", dash="dash"),
        )
    )
    if bin_pred:
        fig_cal.add_trace(
            go.Scatter(
                x=bin_pred,
                y=bin_true,
                mode="lines+markers",
                name="Model Calibration",
                line=dict(color="#38BDF8", width=2),
                marker=dict(size=8, color="#22D3EE"),
                text=[f"n={c}" for c in bin_counts],
            )
        )
    fig_cal.update_layout(xaxis_title="Mean Predicted log10(Pc)", yaxis_title="Mean Observed log10(Pc)")
    apply_aerospace_theme(fig_cal, title="Reliability / Calibration Curve")
    render_plotly_chart(fig_cal, key="cal_curve")

    col1, col2 = st.columns(2)
    with col1:
        fig_res = create_histogram_figure(residuals, title="Residual Distribution (Observed - Predicted)", xaxis_title="Residual")
        render_plotly_chart(fig_res, key="cal_residuals")
    with col2:
        fig_rvp = go.Figure()
        fig_rvp.add_trace(
            go.Scatter(
                x=y_pred,
                y=residuals,
                mode="markers",
                marker=dict(color="#38BDF8", size=6, opacity=0.75),
                name="Residuals",
            )
        )
        fig_rvp.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8")
        fig_rvp.update_layout(xaxis_title="Predicted log10(Pc)", yaxis_title="Residual")
        apply_aerospace_theme(fig_rvp, title="Residuals vs. Predicted")
        render_plotly_chart(fig_rvp, key="cal_rvp")

    render_section_header("Risk-Range Analysis", "Performance stratified by observed risk regime.")
    range_df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "abs_err": np.abs(residuals)})
    range_df["risk_regime"] = pd.cut(
        range_df["y_true"],
        bins=[-np.inf, -6.0, -4.0, np.inf],
        labels=["Low (< -6)", "Moderate (-6 to -4)", "High (>= -4)"],
    )
    summary = (
        range_df.groupby("risk_regime", observed=False)
        .agg(count=("y_true", "count"), mae=("abs_err", "mean"), mean_pred=("y_pred", "mean"), mean_obs=("y_true", "mean"))
        .reset_index()
    )
    render_dataframe_table(summary, title="Calibration by Risk Regime", key="cal_regime_table")


main()
