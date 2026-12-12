"""OrbitGuard AI — Main Streamlit Application Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root and src/ are on sys.path
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dashboard.config import LOGO_PATH, STYLES_PATH
from dashboard.components.header import render_page_header, render_section_header
from dashboard.components.metric_cards import render_metric_row
from dashboard.components.sidebar import (
    render_refresh_controls,
    render_sidebar_branding,
    render_system_status_sidebar,
)
from dashboard.services.dataset_service import (
    get_dataset_summary,
    list_available_datasets,
    load_dataset_safe,
)
from dashboard.services.model_service import list_registered_models


def _inject_styles() -> None:
    """Load custom dark-navy aerospace CSS if available."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="OrbitGuard AI — Space Situational Awareness",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    logo = str(LOGO_PATH) if LOGO_PATH.exists() else None
    render_sidebar_branding(
        title="ORBITGUARD AI",
        subtitle="Space Situational Awareness",
        logo_path=logo,
    )
    refresh = render_refresh_controls(key_prefix="app_sidebar")

    datasets = list_available_datasets()
    models = list_registered_models()

    df, df_err = load_dataset_safe(nrows=5000, refresh=refresh)
    dataset_status = "Loaded" if df is not None else ("Missing" if df_err else "Unavailable")
    model_status = f"{len(models)} Registered" if models else "Not Loaded"

    render_system_status_sidebar(
        dataset_status=dataset_status,
        model_status=model_status,
        ood_status="Standby",
        extra_items={"Available Datasets": str(len(datasets))},
    )

    render_page_header(
        title="OrbitGuard AI",
        subtitle="ESA Conjunction Data Message (CDM) Risk Assessment & 3D Orbital Visualization",
        badge="SSA PLATFORM",
        badge_color="#38BDF8",
    )

    summary = get_dataset_summary(df) if df is not None else {}
    total_records = f"{summary.get('n_rows', 0):,}" if df is not None else "0"
    total_events = f"{summary.get('n_events', 0):,}" if df is not None else "0"

    render_metric_row(
        [
            {"label": "Dataset Status", "value": dataset_status, "status": "success" if df is not None else "warning"},
            {"label": "Sampled CDM Records", "value": total_records, "status": "info"},
            {"label": "Conjunction Events", "value": total_events, "status": "info"},
            {"label": "Registered Models", "value": str(len(models)), "status": "success" if models else "warning"},
        ]
    )

    if df_err:
        st.warning(f"Dataset notice: {df_err}")

    render_section_header(
        "Navigation",
        "Use the left sidebar to open any of the 9 OrbitGuard AI analysis modules.",
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            - **01 Overview**: System health, dataset validation, model & uncertainty status.
            - **02 Dataset Explorer**: Browse ESA CDM records, filter by event ID, inspect quality.
            - **03 Collision Prediction**: Run trained models on conjunction events (log-risk).
            - **04 3D Orbit Visualization**: Interactive 3D Earth, trajectories, TCA & covariance.
            """
        )
    with col2:
        st.markdown(
            """
            - **05 Uncertainty Analysis**: Epistemic, aleatoric & total uncertainty intervals.
            - **06 Risk Calibration**: Calibration curves, residuals & interval coverage.
            - **07 OOD Detection**: Out-of-distribution scoring & feature drift warnings.
            - **08 Maneuver Support**: Hypothetical trajectory & risk comparison.
            - **09 Model Performance**: Benchmark metrics (MAE, RMSE, R², Spearman).
            """
        )


if __name__ == "__main__":
    main()
