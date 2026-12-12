"""Data table components for the ORBITGUARD AI dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def render_dataframe_table(
    df: pd.DataFrame,
    title: str | None = None,
    max_rows: int = 500,
    height: int = 400,
    key: str | None = None,
) -> None:
    """Render a pandas DataFrame with row-cap protection for UI responsiveness."""
    if title:
        st.markdown(f"**{title}**")
    if df is None or df.empty:
        st.info("No records available to display.")
        return
    if len(df) > max_rows:
        st.caption(f"Showing first {max_rows:,} of {len(df):,} rows.")
        display_df = df.head(max_rows)
    else:
        display_df = df
    st.dataframe(display_df, use_container_width=True, height=height, key=key)


def render_key_value_table(
    data: dict[str, Any],
    title: str | None = None,
) -> None:
    """Render a clean two-column key/value inspection table."""
    if title:
        st.markdown(f"**{title}**")
    if not data:
        st.info("No metadata available.")
        return
    rows = [{"Field": str(k), "Value": str(v)} for k, v in data.items()]
    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )
