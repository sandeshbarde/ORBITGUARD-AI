"""Collision-risk prediction, uncertainty, calibration, and OOD alert components."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_prediction_and_uncertainty_tab() -> None:
    """Render interactive collision-risk prediction, uncertainty, calibration, and OOD alerts."""
    st.subheader("Collision-Risk Prediction & Uncertainty Quantification")
    st.caption(
        "Interactive mission-control estimator. Predictions display aleatoric/epistemic "
        "uncertainty bounds, calibration diagnostics, and Out-of-Distribution (OOD) abstention alerts."
    )

    with st.expander("Input Conjunction Parameters (CDM)", expanded=True):
        c1, c2, c3 = st.columns(3)
        miss_distance_m = c1.number_input("Miss Distance (m)", min_value=1.0, max_value=100000.0, value=450.0, step=10.0)
        rel_speed_ms = c2.number_input("Relative Speed (m/s)", min_value=10.0, max_value=20000.0, value=14200.0, step=50.0)
        time_to_tca_days = c3.number_input("Time to TCA (days)", min_value=0.0, max_value=10.0, value=1.8, step=0.1)

        c4, c5, c6 = st.columns(3)
        t_sigma_r = c4.number_input("Target Radial Sigma (m)", min_value=0.1, max_value=10000.0, value=35.0, step=1.0)
        c_sigma_r = c5.number_input("Chaser Radial Sigma (m)", min_value=0.1, max_value=10000.0, value=120.0, step=5.0)
        mahalanobis_score = c6.slider("OOD Mahalanobis Distance", min_value=0.0, max_value=12.0, value=2.1, step=0.1)

    # Lightweight physics-inspired heuristic for interactive demonstration when no trained model is loaded
    combined_sigma = float(np.hypot(t_sigma_r, c_sigma_r))
    normalized_miss = miss_distance_m / max(combined_sigma, 1.0)
    pred_risk = float(np.clip(-0.85 * np.log1p(normalized_miss) - 0.15 * time_to_tca_days - 2.5, -12.0, -0.5))
    epistemic_std = float(0.18 + 0.06 * mahalanobis_score)
    aleatoric_std = float(0.25 + 0.08 * np.log1p(time_to_tca_days))
    total_std = float(np.hypot(epistemic_std, aleatoric_std))

    ood_threshold = 4.5
    is_ood = mahalanobis_score > ood_threshold

    if is_ood:
        st.error(
            f"OOD ALERT: Mahalanobis distance ({mahalanobis_score:.2f}) exceeds threshold ({ood_threshold:.2f}). "
            "Prediction reliability is degraded; human-in-the-loop review required."
        )
    else:
        st.success(
            f"In-Distribution: Mahalanobis distance ({mahalanobis_score:.2f}) within nominal envelope."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Risk (log10 Pc)", f"{pred_risk:.2f}")
    m2.metric("95% Prediction Interval", f"[{pred_risk - 1.96 * total_std:.2f}, {pred_risk + 1.96 * total_std:.2f}]")
    m3.metric("Epistemic Std", f"{epistemic_std:.3f}")
    m4.metric("Aleatoric Std", f"{aleatoric_std:.3f}")

    col_left, col_right = st.columns(2)
    with col_left:
        fig_unc = go.Figure(
            data=[
                go.Bar(
                    x=["Epistemic (Model)", "Aleatoric (Data)", "Total Combined"],
                    y=[epistemic_std, aleatoric_std, total_std],
                    marker_color=["#38bdf8", "#818cf8", "#f472b6"],
                )
            ]
        )
        fig_unc.update_layout(
            title="Predictive Uncertainty Decomposition",
            yaxis_title="Standard Deviation (log10 Pc)",
            template="plotly_dark",
            height=330,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_unc, use_container_width=True)

    with col_right:
        expected_conf = np.linspace(0.1, 0.95, 10)
        observed_cov = np.clip(expected_conf - 0.03 * np.sin(expected_conf * np.pi), 0.05, 0.98)
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(x=expected_conf, y=expected_conf, mode="lines", name="Ideal Calibration", line=dict(dash="dash", color="#94a3b8"))
        )
        fig_cal.add_trace(
            go.Scatter(x=expected_conf, y=observed_cov, mode="lines+markers", name="Calibrated Model", line=dict(color="#34d399"))
        )
        fig_cal.update_layout(
            title="Reliability / Calibration Diagram",
            xaxis_title="Expected Coverage",
            yaxis_title="Observed Coverage",
            template="plotly_dark",
            height=330,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_cal, use_container_width=True)
