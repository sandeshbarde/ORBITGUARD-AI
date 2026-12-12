"""Page 2: ESA Dataset Explorer — Browse CDM records, inspect quality & download validation reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dashboard.config import LOGO_PATH, STYLES_PATH
from dashboard.components.charts import render_plotly_chart
from dashboard.components.data_table import render_dataframe_table, render_key_value_table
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
from dashboard.services.visualization_service import (
    plot_missingness_bar,
    plot_risk_distribution,
    plot_tca_timeline,
)


def _inject_styles() -> None:
    if STYLES_PATH.exists():
        st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Dataset Explorer | OrbitGuard AI", page_icon="📊", layout="wide")
    _inject_styles()

    logo = str(LOGO_PATH) if LOGO_PATH.exists() else None
    render_sidebar_branding(logo_path=logo)
    refresh = render_refresh_controls(key_prefix="p2_sidebar")

    datasets = list_available_datasets()
    if not datasets:
        render_system_status_sidebar(dataset_status="Missing", model_status="N/A", ood_status="N/A")
        render_page_header("ESA Dataset Explorer", "Inspect train/test CDM datasets.", badge="MODULE 02")
        st.warning("No datasets found in the workspace. Place ESA CDM CSV files in data/raw/ or data/.")
        return

    selected_dataset = st.sidebar.selectbox("Select Dataset File", datasets, index=0)
    nrows = st.sidebar.slider("Max Rows to Load", min_value=500, max_value=20000, value=5000, step=500)

    df, df_err = load_dataset_safe(file_path=selected_dataset, nrows=nrows, refresh=refresh)
    render_system_status_sidebar(
        dataset_status="Loaded" if df is not None else "Error",
        model_status="Standby",
        ood_status="Standby",
    )

    render_page_header(
        title="ESA Dataset Explorer",
        subtitle="Load train/test CDM datasets, filter by event ID, inspect missingness, distributions, and export validation reports.",
        badge="MODULE 02",
    )

    if df_err or df is None or df.empty:
        st.error(df_err or "Dataset is empty or could not be loaded.")
        return

    summary = get_dataset_summary(df)
    render_metric_row(
        [
            {"label": "Rows Loaded", "value": f"{summary.get('n_rows', 0):,}", "status": "info"},
            {"label": "Columns", "value": str(summary.get("n_cols", 0)), "status": "info"},
            {"label": "Unique Events", "value": f"{summary.get('n_events', 0):,}", "status": "info"},
            {"label": "Missing Cells", "value": f"{summary.get('missing_cells', 0):,}", "status": "warning" if summary.get("missing_cells", 0) > 0 else "success"},
        ]
    )

    # Filter by event_id if present
    filtered_df = df
    if "event_id" in df.columns:
        render_section_header("Filter by Conjunction Event ID")
        unique_events = sorted(df["event_id"].dropna().unique().tolist())
        event_options = ["All Events"] + [str(e) for e in unique_events[:500]]
        chosen_event = st.selectbox("Event ID", event_options, index=0)
        if chosen_event != "All Events":
            filtered_df = df[df["event_id"].astype(str) == chosen_event]

    render_section_header("CDM Records", f"Showing {len(filtered_df):,} records")
    render_dataframe_table(filtered_df, max_rows=500, height=360, key="p2_cdm_table")

    # Data quality & missingness
    col_q1, col_q2 = st.columns(2)
    with col_q1:
        render_section_header("Missing Values (Top Features)")
        fig_miss = plot_missingness_bar(df, top_n=15)
        render_plotly_chart(fig_miss, key="p2_missingness")

    with col_q2:
        render_section_header("Log-Risk Distribution")
        if "risk" in df.columns:
            fig_risk = plot_risk_distribution(df, risk_col="risk")
            render_plotly_chart(fig_risk, key="p2_risk_dist")
        else:
            st.info("No 'risk' column found in this dataset.")

    if "time_to_tca" in df.columns and "risk" in df.columns:
        render_section_header("Risk vs. Time to TCA")
        fig_tca = plot_tca_timeline(df, time_col="time_to_tca", risk_col="risk", max_points=2000)
        render_plotly_chart(fig_tca, key="p2_tca_timeline")

    # Download validation report
    render_section_header("Dataset Validation Report", "Download a JSON quality & schema summary for this dataset.")
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}
    report = {
        "dataset_path": str(selected_dataset),
        "summary": summary,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_by_column": missing_by_col,
    }
    st.download_button(
        label="Download Validation Report (JSON)",
        data=json.dumps(report, indent=2, default=str),
        file_name=f"validation_report_{Path(selected_dataset).stem}.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
