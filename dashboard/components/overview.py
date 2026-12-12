"""Dataset overview and validation report components for ORBITGUARD AI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def _load_sample_dataset(project_root: Path) -> tuple[pd.DataFrame | None, str]:
    """Load available CDM dataset from data/ or test_data.csv."""
    candidates = [
        project_root / "data" / "processed" / "cdm_processed.csv",
        project_root / "data" / "raw" / "train_data.csv",
        project_root / "Collision Avoidance Challenge - Dataset" / "train_data.csv",
        project_root / "test_data.csv",
    ]
    for path in candidates:
        if path.exists():
            try:
                df = pd.read_csv(path, nrows=5000)
                return df, str(path.relative_to(project_root))
            except Exception as exc:
                st.warning(f"Could not read {path.name}: {exc}")
    return None, ""


def _load_validation_report(project_root: Path) -> dict | None:
    """Load JSON validation report if present in reports/."""
    report_path = project_root / "reports" / "dataset_validation_report.json"
    if report_path.exists():
        try:
            return json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def render_dataset_and_validation_tab(project_root: Path) -> None:
    """Render Dataset Overview and Validation Report."""
    st.subheader("Dataset Overview & Integrity Validation")
    df, source_label = _load_sample_dataset(project_root)

    if df is None:
        st.info(
            "No dataset CSV found in `data/` or workspace root. "
            "Run `python scripts/validate_dataset.py` once data is placed in `data/raw/`."
        )
        return

    st.caption(f"Loaded sample from `{source_label}` (up to 5,000 rows for interactive responsiveness).")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows (Sample)", f"{len(df):,}")
    col2.metric("Columns", f"{df.shape[1]}")
    event_count = df["event_id"].nunique() if "event_id" in df.columns else "N/A"
    col3.metric("Unique Events", f"{event_count:,}" if isinstance(event_count, int) else event_count)
    missing_pct = float(df.isna().mean().mean() * 100.0)
    col4.metric("Overall Missingness", f"{missing_pct:.2f}%")

    if "risk" in df.columns:
        fig = px.histogram(
            df.dropna(subset=["risk"]),
            x="risk",
            nbins=40,
            title="Target Distribution (`risk` = log10 Pc)",
            template="plotly_dark",
            color_discrete_sequence=["#38bdf8"],
        )
        fig.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Missingness by Column (Top 15)")
    missing_series = (df.isna().mean() * 100.0).sort_values(ascending=False).head(15)
    missing_df = missing_series.reset_index()
    missing_df.columns = ["Column", "Missing (%)"]
    st.dataframe(missing_df, use_container_width=True, hide_index=True)

    st.markdown("#### Validation Report")
    report = _load_validation_report(project_root)
    if report is not None:
        st.json(report)
    else:
        st.info(
            "No `reports/dataset_validation_report.json` found yet. "
            "Run `python scripts/validate_dataset.py` to generate the full schema & leakage report."
        )
