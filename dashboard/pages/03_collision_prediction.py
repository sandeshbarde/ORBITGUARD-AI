"""Page 3: Collision Risk Prediction — Run trained models on ESA CDM conjunction events."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dashboard.config import LOGO_PATH, STYLES_PATH
from dashboard.components.data_table import render_dataframe_table, render_key_value_table
from dashboard.components.header import render_page_header, render_section_header
from dashboard.components.risk_panel import render_risk_panel
from dashboard.components.sidebar import (
    render_refresh_controls,
    render_sidebar_branding,
    render_system_status_sidebar,
)
from dashboard.services.dataset_service import load_dataset_safe
from dashboard.services.model_service import get_model_metadata, list_registered_models
from dashboard.services.prediction_service import run_cdm_prediction


def _inject_styles() -> None:
    if STYLES_PATH.exists():
        st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Collision Prediction | OrbitGuard AI", page_icon="🎯", layout="wide")
    _inject_styles()

    logo = str(LOGO_PATH) if LOGO_PATH.exists() else None
    render_sidebar_branding(logo_path=logo)
    refresh = render_refresh_controls(key_prefix="p3_sidebar")

    df, df_err = load_dataset_safe(nrows=5000, refresh=refresh)
    models = list_registered_models()

    render_system_status_sidebar(
        dataset_status="Loaded" if df is not None else "Missing",
        model_status=f"{len(models)} Available" if models else "Not Loaded",
        ood_status="Standby",
    )

    render_page_header(
        title="Collision Risk Prediction",
        subtitle="Select a conjunction event, inspect its CDM records, and run a trained model to predict log-risk.",
        badge="MODULE 03",
    )

    if df_err or df is None or df.empty:
        st.error(df_err or "No dataset available. Please add an ESA CDM dataset.")
        return

    if not models:
        st.warning("No trained models found in the model registry. Train and register a model first.")
        return

    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        selected_model = st.selectbox("Select Trained Model", models, index=0)

    with col_sel2:
        if "event_id" in df.columns:
            unique_events = sorted(df["event_id"].dropna().unique().tolist())[:500]
            selected_event = st.selectbox("Select Conjunction Event ID", unique_events, index=0)
            event_df = df[df["event_id"] == selected_event]
        else:
            selected_idx = st.number_input("Select Record Index", min_value=0, max_value=len(df) - 1, value=0)
            selected_event = f"Row {selected_idx}"
            event_df = df.iloc[[selected_idx]]

    render_section_header("Event CDM Records", f"Conjunction event {selected_event} ({len(event_df)} CDM(s))")
    render_dataframe_table(event_df, max_rows=50, height=240, key="p3_event_cdms")

    if st.button("Run Collision Risk Prediction", type="primary"):
        latest_cdm = event_df.iloc[-1].to_dict()
        result = run_cdm_prediction(latest_cdm, model_name=selected_model)

        if not result.get("ok"):
            st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
        else:
            pred_log_risk = result.get("predicted_log_risk")
            if pred_log_risk is not None:
                render_risk_panel(
                    predicted_log_risk=float(pred_log_risk),
                    event_id=str(selected_event),
                    model_name=selected_model,
                    note="Predicted log10-risk is a model estimate, distinct from verified collision probability.",
                )

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                render_section_header("Prediction Details")
                details = {
                    "Event ID": str(selected_event),
                    "Model Used": selected_model,
                    "Predicted Log-Risk": f"{pred_log_risk:.5f}" if pred_log_risk is not None else "N/A",
                }
                if "risk" in latest_cdm and latest_cdm["risk"] is not None:
                    details["Recorded Log-Risk (Dataset)"] = str(latest_cdm["risk"])
                render_key_value_table(details)

            with col_d2:
                render_section_header("Model Metadata")
                meta = get_model_metadata(selected_model)
                if meta:
                    render_key_value_table({k: str(v) for k, v in list(meta.items())[:10]})
                else:
                    st.info("No additional metadata recorded for this model.")


if __name__ == "__main__":
    main()
