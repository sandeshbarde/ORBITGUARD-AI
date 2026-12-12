"""Evaluation subpackage for ORBITGUARD AI."""

from orbitguard.evaluation.metrics import (
    MetricSummary,
    compute_all_metrics,
    compute_brier_score,
    compute_decision_regret,
    compute_ece,
    compute_log_loss,
    compute_mae,
    compute_ood_auroc,
    compute_prediction_interval_metrics,
    compute_r2,
    compute_rmse,
    compute_spearman,
)
from orbitguard.evaluation.model_comparison import (
    ModelComparisonResult,
    compare_regression_models,
)
from orbitguard.evaluation.reports import (
    build_evaluation_report,
    format_report_markdown,
    save_report_json,
    save_report_markdown,
)
from orbitguard.evaluation.validation import (
    EventSplit,
    analyze_errors,
    evaluate_distribution_shift,
    event_level_split,
    iter_event_kfold,
)

__all__ = [
    "MetricSummary",
    "ModelComparisonResult",
    "EventSplit",
    "compare_regression_models",
    "compute_all_metrics",
    "compute_brier_score",
    "compute_decision_regret",
    "compute_ece",
    "compute_log_loss",
    "compute_mae",
    "compute_ood_auroc",
    "compute_prediction_interval_metrics",
    "compute_r2",
    "compute_rmse",
    "compute_spearman",
    "build_evaluation_report",
    "format_report_markdown",
    "save_report_json",
    "save_report_markdown",
    "analyze_errors",
    "evaluate_distribution_shift",
    "event_level_split",
    "iter_event_kfold",
]
