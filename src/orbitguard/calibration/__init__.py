"""Risk calibration subpackage for ORBITGUARD AI."""

from orbitguard.calibration.calibration import RiskCalibrator
from orbitguard.calibration.calibration_metrics import (
    compute_calibration_slope_intercept,
    compute_mace,
    compute_residual_diagnostics,
    evaluate_calibration_suite,
)
from orbitguard.calibration.calibration_report import save_calibration_artifacts
from orbitguard.calibration.conformal import SplitConformalRegressor
from orbitguard.calibration.isotonic import IsotonicRiskCalibrator
from orbitguard.calibration.reliability import compute_reliability_table

__all__ = [
    "RiskCalibrator",
    "SplitConformalRegressor",
    "IsotonicRiskCalibrator",
    "compute_calibration_slope_intercept",
    "compute_mace",
    "compute_residual_diagnostics",
    "evaluate_calibration_suite",
    "compute_reliability_table",
    "save_calibration_artifacts",
]
