"""Page 4: 3D Orbit Visualization — Interactive 3D Earth, trajectories, TCA & covariance."""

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
from dashboard.components.charts import render_plotly_chart
from dashboard.components.conjunction_view import render_conjunction_details
from dashboard.components.earth_view import render_earth_controls
from dashboard.components.header import render_page_header, render_section_header
from dashboard.components.orbit_view import apply_camera_reset, render_orbit_controls
from dashboard.components.risk_legend import render_risk_legend
from dashboard.components.satellite_details import (
    render_satellite_details,
    render_satellite_selector,
)
from dashboard.components.sidebar import (
    render_refresh_controls,
    render_sidebar_branding,
    render_system_status_sidebar,
)
from dashboard.services.dataset_service import load_dataset_safe
from orbitguard.visualization import (
    ConjunctionVisualizer,
    create_synthetic_conjunction_data,
    inspect_and_build_conjunction_data,
)


def _inject_styles() -> None:
    if STYLES_PATH.exists():
        st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="3D Orbit Visualization | OrbitGuard AI", page_icon="🌍", layout="wide")
    _inject_styles()

    logo = str(LOGO_PATH) if LOGO_PATH.exists() else None
    render_sidebar_branding(logo_path=logo)
    refresh = render_refresh_controls(key_prefix="p4_sidebar")

    df, df_err = load_dataset_safe(nrows=2000, refresh=refresh)
    render_system_status_sidebar(
        dataset_status="Loaded" if df is not None else "Missing",
        model_status="Standby",
        ood_status="Standby",
    )

    render_page_header(
        title="3D Orbit & Conjunction Visualization",
        subtitle="Interactive 3D Earth, satellite trajectories, closest approach (TCA), miss distance, relative velocity, and covariance ellipsoids.",
        badge="MODULE 04",
    )

    # Sidebar / Top Controls
    earth_ctrl = render_earth_controls(key_prefix="p4_earth")
    orbit_ctrl = render_orbit_controls(key_prefix="p4_orbit", max_time_steps=100)

    # Select data source: CDM record or illustrative synthetic demo
    use_synthetic = st.sidebar.checkbox(
        "Use Illustrative Synthetic Demo",
        value=(df is None or df.empty),
        help="Explicitly labeled synthetic orbital geometry when CDM state vectors are unavailable.",
    )

    record_dict = None
    if not use_synthetic and df is not None and not df.empty:
        if "event_id" in df.columns:
            events = sorted(df["event_id"].dropna().unique().tolist())[:200]
            chosen_event = st.sidebar.selectbox("Conjunction Event ID", events, index=0)
            event_rows = df[df["event_id"] == chosen_event]
            record_dict = event_rows.iloc[-1].to_dict()
        else:
            idx = st.sidebar.number_input("CDM Row Index", min_value=0, max_value=len(df) - 1, value=0)
            record_dict = df.iloc[int(idx)].to_dict()

    if use_synthetic or record_dict is None:
        viz_data = create_synthetic_conjunction_data(
            miss_distance_km=1.25,
            altitude_km=550.0,
            reason="User-selected illustrative synthetic conjunction demo.",
        )
    else:
        viz_data = inspect_and_build_conjunction_data(record_dict)

    is_synthetic = bool(getattr(viz_data, "is_synthetic", False))
    if is_synthetic:
        st.info(
            "Displaying **[SYNTHETIC ILLUSTRATIVE DATA]** — ESA CDM records do not include full 3D ECI state vectors."
        )

    visualizer = ConjunctionVisualizer(
        earth_resolution=36,
        orbit_points=180,
        covariance_sigma=3.0,
    )
    fig = visualizer.build_figure(
        viz_data,
        show_earth=earth_ctrl.get("show_earth", True),
        show_equatorial_plane=earth_ctrl.get("show_equatorial_plane", True),
        show_axes=earth_ctrl.get("show_axes", True),
        show_orbits=orbit_ctrl.get("show_orbits", True),
        show_velocity_vectors=orbit_ctrl.get("show_velocity_vectors", True),
        show_covariance=orbit_ctrl.get("show_covariance", True),
    )

    if orbit_ctrl.get("reset_camera"):
        fig = apply_camera_reset(fig)

    render_plotly_chart(fig, key="p4_3d_conjunction")
    render_risk_legend(include_3d_markers=True)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        render_section_header("Conjunction & TCA Details")
        conj_info = {
            "tca_utc": getattr(viz_data, "tca_utc", "N/A"),
            "miss_distance_km": getattr(viz_data, "miss_distance_km", None),
            "relative_speed_km_s": getattr(viz_data, "relative_speed_km_s", None),
            "collision_probability": getattr(viz_data, "collision_probability", None),
        }
        render_conjunction_details(conj_info, is_synthetic=is_synthetic)

    with col_c2:
        render_section_header("Satellite State Details")
        sat_choice = render_satellite_selector(
            satellites=["Target (Satellite A)", "Chaser (Satellite B)"],
            key_prefix="p4_sat",
        )
        sat_obj = (
            getattr(viz_data, "primary", None)
            if "A" in sat_choice
            else getattr(viz_data, "secondary", None)
        )
        if sat_obj is not None:
            sat_dict = {
                "name": getattr(sat_obj, "name", sat_choice),
                "position_km": getattr(sat_obj, "position_km", None),
                "velocity_km_s": getattr(sat_obj, "velocity_km_s", None),
                "frame": str(getattr(sat_obj, "frame", "ECI")),
            }
            render_satellite_details(sat_dict, label=sat_choice)
        else:
            st.info("Satellite state details unavailable.")


if __name__ == "__main__":
    main()
