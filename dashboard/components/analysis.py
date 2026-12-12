"""Event-level analysis and hypothetical maneuver comparison components."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_event_and_maneuver_tab() -> None:
    """Render Event-Level Analysis and Hypothetical Maneuver Comparison."""
    st.subheader("Event-Level Trajectory & Hypothetical Maneuver Support")
    st.info(
        "Decision-support only: ORBITGUARD AI never auto-executes maneuvers. "
        "All trade-offs are evaluated using J(a) = Cc * Pc(a) + Cm(a) + Cmission(a)."
    )

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Event-Level Risk Evolution (Time to TCA)")
        days_to_tca = np.linspace(7.0, 0.2, 15)
        risk_mean = -5.2 + 0.35 * (7.0 - days_to_tca) + 0.1 * np.sin(days_to_tca)
        risk_std = 0.65 * np.exp(-0.18 * (7.0 - days_to_tca)) + 0.15

        fig_ev = go.Figure()
        fig_ev.add_trace(
            go.Scatter(
                x=days_to_tca,
                y=risk_mean + 1.96 * risk_std,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig_ev.add_trace(
            go.Scatter(
                x=days_to_tca,
                y=risk_mean - 1.96 * risk_std,
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.2)",
                line=dict(width=0),
                name="95% Uncertainty Band",
            )
        )
        fig_ev.add_trace(
            go.Scatter(
                x=days_to_tca,
                y=risk_mean,
                mode="lines+markers",
                name="Predicted Risk (log10 Pc)",
                line=dict(color="#38bdf8"),
            )
        )
        fig_ev.update_layout(
            xaxis_title="Days to TCA",
            yaxis_title="Risk (log10 Pc)",
            xaxis=dict(autorange="reversed"),
            template="plotly_dark",
            height=360,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_ev, use_container_width=True)

    with col_right:
        st.markdown("#### Hypothetical Maneuver Comparison")
        cc = st.number_input("Collision Cost Weight (Cc)", min_value=1.0, max_value=1e9, value=1_000_000.0, step=50_000.0)
        cm_a = st.number_input("Maneuver A Fuel Cost Cm(A)", min_value=0.0, max_value=1e6, value=250.0, step=25.0)
        cm_b = st.number_input("Maneuver B Fuel Cost Cm(B)", min_value=0.0, max_value=1e6, value=600.0, step=25.0)

        scenarios = pd.DataFrame(
            [
                {"Action": "No-Action", "Pc(a)": 1.2e-4, "Cm(a)": 0.0, "Cmission(a)": 0.0},
                {"Action": "Hypothetical Maneuver A (Small Delta-V)", "Pc(a)": 1.5e-6, "Cm(a)": cm_a, "Cmission(a)": 100.0},
                {"Action": "Hypothetical Maneuver B (Large Delta-V)", "Pc(a)": 1.0e-8, "Cm(a)": cm_b, "Cmission(a)": 350.0},
            ]
        )
        scenarios["J(a)"] = cc * scenarios["Pc(a)"] + scenarios["Cm(a)"] + scenarios["Cmission(a)"]
        st.dataframe(scenarios, use_container_width=True, hide_index=True)
        best_action = scenarios.loc[scenarios["J(a)"].idxmin(), "Action"]
        st.success(f"Lowest expected cost J(a): **{best_action}** (advisory only).")
