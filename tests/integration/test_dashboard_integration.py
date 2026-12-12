"""Integration test for dashboard services."""

from __future__ import annotations

import plotly.graph_objects as go

from dashboard.services import (
    get_dataset_summary,
    plot_risk_distribution,
    run_cdm_prediction,
)
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_dashboard_services_smoke() -> None:
    df = make_synthetic_cdm_df(n_events=8, cdms_per_event=3)
    summary = get_dataset_summary(df)
    assert summary["rows"] == 24

    fig = plot_risk_distribution(df)
    assert isinstance(fig, go.Figure)

    pred_res = run_cdm_prediction(df, model_name=None)
    assert pred_res["status"] == "unavailable"
