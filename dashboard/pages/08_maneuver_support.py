"""Page 8: Hypothetical Maneuver Support (Advisory Only)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import (
    apply_aerospace_theme,
    render_key_value_table,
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
        title="Hypothetical Maneuver Support",
        subtitle="Advisory-only what-if miss-distance & trajectory comparison. No automatic maneuver generation or execution.",
        badge="ADVISORY ONLY",
        badge_color="#38BDF8",
    )

    st.info(
        "**Advisory Notice**: This tool evaluates user-specified hypothetical perturbations for decision support only. "
        "It does **not** generate, optimize, or execute autonomous spacecraft maneuvers."
    )

    df, err = load_dataset_safe(get_default_dataset_path(), nrows=1000)
    if err or df is None or df.empty:
        st.warning(f"Dataset unavailable: {err or 'Empty dataset'}")
        return

    models = list_registered_models()
    selected_model = st.sidebar.selectbox("Model", models if models else ["(none)"])

    event_col = "event_id" if "event_id" in df.columns else None
    if event_col:
        events = df[event_col].dropna().unique().tolist()[:200]
        selected_event = st.selectbox("Select Conjunction Event", events)
        event_df = df[df[event_col] == selected_event]
    else:
        selected_event = "Row 0"
        event_df = df.iloc[[0]]

    base_row = event_df.iloc[-1].to_dict()
    base_miss = float(base_row.get("miss_distance", 1000.0) or 1000.0)

    render_section_header("Hypothetical Perturbation Parameters", "Specify manual what-if miss-distance offset.")
    col1, col2 = st.columns(2)
    with col1:
        delta_miss_m = st.slider("Hypothetical Miss-Distance Increase (m)", min_value=0.0, max_value=5000.0, value=500.0, step=50.0)
    with col2:
        fuel_cost_kg = st.number_input("Estimated Propellant Cost (kg)", min_value=0.0, max_value=100.0, value=0.5, step=0.1)

    hyp_row = dict(base_row)
    if "miss_distance" in hyp_row and hyp_row["miss_distance"] is not None:
        hyp_row["miss_distance"] = base_miss + delta_miss_m

    base_res = run_cdm_prediction(base_row, model_name=selected_model) if models else {"error": "No model"}
    hyp_res = run_cdm_prediction(hyp_row, model_name=selected_model) if models else {"error": "No model"}

    base_risk = base_res.get("predicted_log_risk")
    hyp_risk = hyp_res.get("predicted_log_risk")
    base_std = base_res.get("total_std")
    hyp_std = hyp_res.get("total_std")

    render_metric_row(
        [
            {"label": "Original Miss Distance", "value": f"{base_miss:,.1f} m"},
            {"label": "Hypothetical Miss Distance", "value": f"{base_miss + delta_miss_m:,.1f} m"},
            {"label": "Original log10(Pc)", "value": f"{base_risk:.3f}" if base_risk is not None else "N/A"},
            {"label": "Hypothetical log10(Pc)", "value": f"{hyp_risk:.3f}" if hyp_risk is not None else "N/A"},
        ]
    )

    render_section_header("Original vs. Hypothetical Trajectory (Illustrative)", "2D relative-plane projection around TCA.")
    t = np.linspace(-1.0, 1.0, 100)
    orig_y = np.sqrt((base_miss / 1000.0) ** 2 + (t * 2.0) ** 2)
    hyp_y = np.sqrt(((base_miss + delta_miss_m) / 1000.0) ** 2 + (t * 2.0) ** 2)

    fig_traj = go.Figure()
    fig_traj.add_trace(go.Scatter(x=t, y=orig_y, mode="lines", name="Original Trajectory", line=dict(color="#F59E0B", width=2)))
    fig_traj.add_trace(go.Scatter(x=t, y=hyp_y, mode="lines", name="Hypothetical Trajectory", line=dict(color="#22D3EE", width=2, dash="dash")))
    fig_traj.update_layout(xaxis_title="Normalized Time to TCA", yaxis_title="Relative Separation (km)")
    apply_aerospace_theme(fig_traj, title="Original vs. Hypothetical Relative Separation")
    render_plotly_chart(fig_traj, key="maneuver_traj")

    missing_count = int(sum(1 for v in base_row.values() if v is None or (isinstance(v, float) and np.isnan(v))))
    render_key_value_table(
        {
            "Event ID": str(selected_event),
            "Model Used": selected_model,
            "Original Uncertainty (Total Std)": f"{base_std:.4f}" if base_std is not None else "N/A",
            "Hypothetical Uncertainty (Total Std)": f"{hyp_std:.4f}" if hyp_std is not None else "N/A",
            "Missing Fields in Base CDM": str(missing_count),
            "Estimated Propellant Cost": f"{fuel_cost_kg:.2f} kg",
            "Assumptions": "Static covariance, linear miss-distance perturbation, advisory only.",
        },
        title="Data Quality & Assumptions",
    )


main()
