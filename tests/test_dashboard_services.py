"""Tests for dashboard services: dataset loading errors, missing models, and visualization helpers."""

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go

from dashboard.services.dataset_service import (
    get_dataset_summary,
    load_dataset_safe,
)
from dashboard.services.model_service import (
    get_model_metadata,
    list_registered_models,
    load_model_bundle,
)
from dashboard.services.visualization_service import (
    apply_aerospace_theme,
    plot_missingness_bar,
    plot_risk_distribution,
    plot_tca_timeline,
)


def test_load_dataset_safe_missing_file(tmp_path: Path):
    missing_path = tmp_path / "nonexistent_cdm.csv"
    df, err = load_dataset_safe(file_path=missing_path, nrows=10, refresh=True)
    assert df is None
    assert err is not None
    assert len(err) > 0


def test_get_dataset_summary_empty_and_populated():
    empty_summary = get_dataset_summary(None)
    assert empty_summary["rows"] == 0

    df = pd.DataFrame(
        {
            "event_id": [1, 1, 2],
            "risk": [-5.0, -4.5, -6.0],
            "time_to_tca": [1.0, 0.5, 2.0],
        }
    )
    summary = get_dataset_summary(df)
    assert summary["rows"] == 3
    assert summary["unique_events"] == 2
    assert summary["columns"] == 3


def test_model_service_missing_artifacts(tmp_path: Path):
    models = list_registered_models(registry_dir=tmp_path)
    assert models == []

    bundle, err = load_model_bundle("missing_model", registry_dir=tmp_path, refresh=True)
    assert bundle is None
    assert err is not None

    meta = get_model_metadata("missing_model", registry_dir=tmp_path)
    assert isinstance(meta, dict)
    assert meta.get("error") or meta.get("status") or meta == {} or "missing" in str(meta).lower()


def test_visualization_service_plots():
    df = pd.DataFrame(
        {
            "event_id": [1, 2, 3],
            "risk": [-5.2, -4.1, -6.3],
            "time_to_tca": [1.2, 0.8, 2.5],
            "extra_col": [1.0, None, 3.0],
        }
    )
    fig1 = apply_aerospace_theme(plot_risk_distribution(df), title="Risk Dist")
    assert isinstance(fig1, go.Figure)

    fig2 = plot_tca_timeline(df)
    assert isinstance(fig2, go.Figure)

    fig3 = plot_missingness_bar(df)
    assert isinstance(fig3, go.Figure)
