"""ORBITGUARD AI model, uncertainty, calibration, and OOD detection modules."""

from orbitguard.models.baseline import (
    BaseOrbitGuardModel,
    BaselineModelConfig,
    DummyBaseline,
    DummyRiskRegressor,
    GradientBoostingBaseline,
    RandomForestBaseline,
)
from orbitguard.models.bayesian_model import (
    BayesianLogisticApproximation,
    BayesianRidgeRiskRegressor,
    DeepEnsembleClassifier,
    EnsembleConfig,
)
from orbitguard.models.calibration import (
    ProbabilityCalibrator,
    ReliabilityData,
    SplitConformalClassifier,
    compute_reliability_data,
    expected_calibration_error,
)
from orbitguard.models.gradient_boosting import (
    GradientBoostingRegressorConfig,
    GradientBoostingRiskRegressor,
)
from orbitguard.models.model_registry import ModelRegistry
from orbitguard.models.ood_detector import OODDetector, OODResult
from orbitguard.models.predictor import CDMPredictor
from orbitguard.models.random_forest import (
    RandomForestRegressorConfig,
    RandomForestRiskRegressor,
)
from orbitguard.models.uncertainty import (
    UncertaintyEstimate,
    binary_entropy,
    decompose_ensemble_uncertainty,
    estimate_uncertainty,
)

__all__ = [
    "BaseOrbitGuardModel",
    "BaselineModelConfig",
    "DummyBaseline",
    "DummyRiskRegressor",
    "GradientBoostingBaseline",
    "RandomForestBaseline",
    "BayesianLogisticApproximation",
    "BayesianRidgeRiskRegressor",
    "DeepEnsembleClassifier",
    "EnsembleConfig",
    "GradientBoostingRegressorConfig",
    "GradientBoostingRiskRegressor",
    "RandomForestRegressorConfig",
    "RandomForestRiskRegressor",
    "ModelRegistry",
    "CDMPredictor",
    "ProbabilityCalibrator",
    "ReliabilityData",
    "SplitConformalClassifier",
    "compute_reliability_data",
    "expected_calibration_error",
    "OODDetector",
    "OODResult",
    "UncertaintyEstimate",
    "binary_entropy",
    "decompose_ensemble_uncertainty",
    "estimate_uncertainty",
]
