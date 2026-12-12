# Changelog

All notable changes to ORBITGUARD AI are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

### Added
- **Data Pipeline (`src/orbitguard/data/`)**: ESA Collision Avoidance Challenge CDM loader, schema/physics validator, missingness & feature analysis, and event-level preprocessing without target leakage.
- **Feature Engineering (`src/orbitguard/features/`)**: Conjunction feature engineering and event-level aggregation (`engineering.py`, `event_features.py`).
- **Physics & Geometry (`src/orbitguard/physics/`)**: Orbital geometry and covariance ellipsoid analysis (`orbital_geometry.py`, `covariance_analysis.py`).
- **Machine Learning (`src/orbitguard/models/`)**: Baseline, Random Forest, Gradient Boosting, Bayesian Ridge/Regression, and unified `OrbitGuardPredictor` + `ModelRegistry`.
- **Bayesian Uncertainty (`src/orbitguard/uncertainty/`)**: Epistemic vs. aleatoric uncertainty decomposition, predictive distributions, prediction intervals, and uncertainty metrics.
- **Calibration (`src/orbitguard/calibration/`)**: Isotonic calibration, conformal prediction intervals, reliability diagrams, and calibration metrics/reports.
- **OOD Detection (`src/orbitguard/ood/`)**: Mahalanobis distance, Isolation Forest, feature drift monitoring, distribution monitor, and OOD reporting.
- **Decision Support (`src/orbitguard/decision/`)**: Advisory-only hypothetical maneuver cost-benefit analysis (`maneuver_support.py`).
- **3D Visualization (`src/orbitguard/visualization/`)**: 3D Earth model, satellite/orbit renderers, conjunction visualizer, uncertainty visualizer, and coordinate transforms.
- **Streamlit Mission Control Dashboard (`dashboard/`)**: 9-page interactive dashboard covering Overview, Dataset Explorer, Collision Prediction, 3D Orbit Visualization, Uncertainty Analysis, Risk Calibration, OOD Detection, Maneuver Support, and Model Performance.
- **CLI Scripts (`scripts/`)**: `validate_dataset.py`, `train.py`, `train_uncertainty.py`, `evaluate.py`, `evaluate_uncertainty.py`, `calibrate_risk.py`, `detect_ood.py`, `predict.py`, `run_uncertainty_pipeline.py`, `run_dashboard.py`.
- **Documentation (`docs/`)**: Comprehensive architecture, methodology, API reference, Windows 11 setup, and deployment guides.
