# System Architecture

ORBITGUARD AI is a modular, CPU-first probabilistic collision risk prediction and maneuver decision-support system designed for the ESA Collision Avoidance Challenge (Conjunction Data Messages, CDMs).

## High-Level Data Flow

```text
ESA CDM CSV
   │
   ▼
[1. Data & Validation]  src/orbitguard/data/
   │  load_cdm_dataset() -> validate_cdm_dataframe() -> CDMPipelinePreprocessor
   ▼
[2. Feature Engineering] src/orbitguard/features/ & src/orbitguard/physics/
   │  FeatureEngineer / EventFeatureEngineer + orbital_geometry + covariance_analysis
   ▼
[3. Modeling & Uncertainty] src/orbitguard/models/ & src/orbitguard/uncertainty/
   │  DummyRiskRegressor, RandomForestRiskRegressor, GradientBoostingRiskRegressor,
   │  BayesianRidgeUncertaintyRegressor, BootstrapEnsembleUncertaintyRegressor
   ▼
[4. Calibration & OOD] src/orbitguard/calibration/ & src/orbitguard/ood/
   │  IsotonicRiskCalibrator, SplitConformalRegressor, UnifiedOODDetector
   ▼
[5. Reliability & Decision] src/orbitguard/reliability_pipeline.py & decision/
   │  assess_prediction_reliability() -> evaluate_maneuver_scenarios() (Advisory Only)
   ▼
[6. Visualization & UI] src/orbitguard/visualization/ & dashboard/
      3D Orbit & Covariance Ellipsoid (Plotly) + 9-Page Streamlit Mission Control
```

## Package Layout (`src/orbitguard/`)

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Project root resolution, YAML config loading (`load_all_configs`), path resolution. |
| `data/` | Dataset loading (`loader.py`), schema/physics validation (`validator.py`), missingness/distribution analysis (`feature_analysis.py`), event-level splitting & preprocessing (`preprocessing.py`), and report generation (`dataset_report.py`). |
| `features/` | CDM-level feature engineering (`engineering.py`) and event-level aggregation (`event_features.py`). |
| `physics/` | Orbital geometry calculations (`orbital_geometry.py`) and 3x3 position covariance validation (`covariance_analysis.py`). |
| `models/` | Regression & baseline models (`baseline.py`, `random_forest.py`, `gradient_boosting.py`, `bayesian_model.py`), unified predictor (`predictor.py`), and artifact registry (`model_registry.py`). |
| `uncertainty/` | Bayesian Ridge & Bootstrap Ensemble uncertainty regressors (`bayesian_regression.py`), epistemic/aleatoric decomposition (`epistemic.py`, `aleatoric.py`), Gaussian prediction intervals (`prediction_intervals.py`), and metrics (`uncertainty_metrics.py`). |
| `calibration/` | Risk calibration (`calibration.py`, `isotonic.py`), split conformal prediction (`conformal.py`), reliability tables (`reliability.py`), and calibration metrics/reports (`calibration_metrics.py`, `calibration_report.py`). |
| `ood/` | Mahalanobis distance (`mahalanobis.py`), Isolation Forest (`isolation_forest.py`), PSI/KS feature drift (`feature_drift.py`), distribution monitoring (`distribution_monitor.py`), and `UnifiedOODDetector` (`detector.py`). |
| `decision/` | Advisory-only expected-cost maneuver scenario evaluation (`maneuver_support.py`). |
| `evaluation/` | Regression, calibration, OOD, and decision regret metrics (`metrics.py`), model comparison (`model_comparison.py`), event-level CV (`validation.py`), and JSON/Markdown reports (`reports.py`). |
| `visualization/` | 3D Earth (`earth_model.py`), two-body trajectory propagation (`trajectory.py`), orbit/satellite renderers (`orbit_renderer.py`, `satellite_renderer.py`), covariance ellipsoids (`uncertainty_visualizer.py`), and `ConjunctionVisualizer` (`conjunction_visualizer.py`). |
| `utils/` | Logging (`logging.py`) and deterministic seeding (`reproducibility.py`). |
| `uncertainty_pipeline.py` | End-to-end `UncertaintyAwarePipeline` combining prediction, uncertainty decomposition, and intervals. |
| `reliability_pipeline.py` | `assess_prediction_reliability` and `summarize_reliability_batch` combining calibration, OOD, and uncertainty. |

## Configuration Files (`configs/`)

- `config.yaml`: Global paths, random seed, dataset locations, and logging settings.
- `features.yaml`: Predictor column definitions, excluded/leakage columns, and feature engineering toggles.
- `model_config.yaml`: Hyperparameters for Baseline, Random Forest, Gradient Boosting, and Bayesian models.
- `uncertainty_config.yaml`: Epistemic/aleatoric decomposition and bootstrap/Bayesian settings.
- `calibration_config.yaml`: Isotonic and conformal calibration parameters.
- `ood_config.yaml`: Mahalanobis, Isolation Forest, and PSI/KS drift thresholds.
