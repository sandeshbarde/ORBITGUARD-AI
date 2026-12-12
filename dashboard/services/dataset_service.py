"""Dataset discovery, cached loading, and summary service for ORBITGUARD AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.config import CACHE_TTL_SECONDS, DEFAULT_SAMPLE_ROWS, get_default_dataset_path
from orbitguard.config import get_project_root, resolve_path
from orbitguard.data.loader import load_cdm_dataset


def list_available_datasets() -> list[str]:
    """Discover available CSV/ZIP CDM datasets in the workspace."""
    root = get_project_root()
    candidates: list[Path] = []
    search_dirs = [
        root,
        root / "data" / "raw",
        root / "data" / "processed",
        root / "data" / "interim",
        root / "Collision Avoidance Challenge - Dataset" / "kelvins_competition_data",
    ]
    for directory in search_dirs:
        if directory.exists() and directory.is_dir():
            for ext in ("*.csv", "*.zip"):
                candidates.extend(directory.glob(ext))

    unique_rel = sorted(
        {str(p.relative_to(root)).replace("\\", "/") for p in candidates if p.is_file()}
    )
    return unique_rel


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _cached_load_cdm(file_path: str, nrows: int | None) -> pd.DataFrame:
    return load_cdm_dataset(file_path=file_path, nrows=nrows)


def load_dataset_safe(
    file_path: str | Path | None = None,
    nrows: int | None = DEFAULT_SAMPLE_ROWS,
    refresh: bool = False,
) -> tuple[pd.DataFrame | None, str | None]:
    """Load a CDM dataset with Streamlit caching and graceful error handling.

    Returns:
        Tuple of (DataFrame or None, error_message or None).
    """
    if refresh:
        _cached_load_cdm.clear()

    target = str(file_path) if file_path else str(get_default_dataset_path())
    resolved = resolve_path(target)
    if not resolved.exists():
        return None, f"Dataset not found: {resolved}"

    try:
        df = _cached_load_cdm(str(resolved), nrows)
        return df, None
    except Exception as exc:
        return None, f"Failed to load dataset '{resolved.name}': {exc}"


def get_dataset_summary(df: pd.DataFrame | None) -> dict[str, Any]:
    """Compute high-level mission-control summary metrics for a CDM DataFrame."""
    if df is None or df.empty:
        return {
            "rows": 0,
            "columns": 0,
            "unique_events": 0,
            "missing_pct": 0.0,
            "has_risk": False,
            "mean_risk": None,
            "max_risk": None,
            "min_tca": None,
            "max_tca": None,
        }

    total_cells = max(1, df.shape[0] * df.shape[1])
    missing_pct = float(df.isna().sum().sum() / total_cells * 100.0)
    unique_events = int(df["event_id"].nunique()) if "event_id" in df.columns else int(len(df))
    has_risk = "risk" in df.columns

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "unique_events": unique_events,
        "missing_pct": round(missing_pct, 2),
        "has_risk": has_risk,
        "mean_risk": float(df["risk"].mean()) if has_risk and df["risk"].notna().any() else None,
        "max_risk": float(df["risk"].max()) if has_risk and df["risk"].notna().any() else None,
        "min_tca": (
            float(df["time_to_tca"].min())
            if "time_to_tca" in df.columns and df["time_to_tca"].notna().any()
            else None
        ),
        "max_tca": (
            float(df["time_to_tca"].max())
            if "time_to_tca" in df.columns and df["time_to_tca"].notna().any()
            else None
        ),
    }
