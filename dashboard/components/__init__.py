"""Reusable Streamlit UI components for the ORBITGUARD AI dashboard."""

from dashboard.components.analysis import render_event_and_maneuver_tab
from dashboard.components.charts import (
    apply_aerospace_theme,
    create_bar_figure,
    create_histogram_figure,
    create_line_figure,
    create_scatter_figure,
    render_plotly_chart,
)
from dashboard.components.conjunction_view import render_conjunction_details
from dashboard.components.data_table import (
    render_dataframe_table,
    render_key_value_table,
)
from dashboard.components.earth_view import render_earth_controls
from dashboard.components.header import render_page_header, render_section_header
from dashboard.components.metric_cards import (
    render_metric_card,
    render_metric_row,
    render_status_badge,
)
from dashboard.components.orbit_view import apply_camera_reset, render_orbit_controls
from dashboard.components.overview import render_dataset_and_validation_tab
from dashboard.components.prediction import render_prediction_and_uncertainty_tab
from dashboard.components.risk_legend import render_risk_legend
from dashboard.components.risk_panel import classify_log_risk, render_risk_panel
from dashboard.components.satellite_details import (
    render_satellite_details,
    render_satellite_selector,
)
from dashboard.components.sidebar import (
    render_refresh_controls,
    render_sidebar_branding,
    render_system_status_sidebar,
)
from dashboard.components.uncertainty_panel import (
    create_uncertainty_breakdown_figure,
    render_uncertainty_panel,
)

__all__ = [
    "apply_aerospace_theme",
    "apply_camera_reset",
    "classify_log_risk",
    "create_bar_figure",
    "create_histogram_figure",
    "create_line_figure",
    "create_scatter_figure",
    "create_uncertainty_breakdown_figure",
    "render_conjunction_details",
    "render_dataframe_table",
    "render_dataset_and_validation_tab",
    "render_earth_controls",
    "render_event_and_maneuver_tab",
    "render_key_value_table",
    "render_metric_card",
    "render_metric_row",
    "render_orbit_controls",
    "render_page_header",
    "render_plotly_chart",
    "render_prediction_and_uncertainty_tab",
    "render_refresh_controls",
    "render_risk_legend",
    "render_risk_panel",
    "render_satellite_details",
    "render_satellite_selector",
    "render_section_header",
    "render_sidebar_branding",
    "render_status_badge",
    "render_system_status_sidebar",
    "render_uncertainty_panel",
]
