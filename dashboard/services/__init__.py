"""Dashboard service layer exports for ORBITGUARD AI."""

from dashboard.config import get_default_dataset_path
from dashboard.services.dataset_service import (
    get_dataset_summary,
    list_available_datasets,
    load_dataset_safe,
)
from dashboard.services.model_service import (
    get_model_metadata,
    list_registered_models,
    load_model_bundle,
)
from dashboard.services.prediction_service import (
    run_cdm_prediction,
    run_uncertainty_pipeline,
)
from dashboard.services.visualization_service import (
    apply_aerospace_theme,
    plot_missingness_bar,
    plot_risk_distribution,
    plot_tca_timeline,
    plot_uncertainty_intervals,
)

__all__ = [
    "apply_aerospace_theme",
    "get_dataset_summary",
    "get_default_dataset_path",
    "get_model_metadata",
    "list_available_datasets",
    "list_registered_models",
    "load_dataset_safe",
    "load_model_bundle",
    "plot_missingness_bar",
    "plot_risk_distribution",
    "plot_tca_timeline",
    "plot_uncertainty_intervals",
    "run_cdm_prediction",
    "run_uncertainty_pipeline",
]
