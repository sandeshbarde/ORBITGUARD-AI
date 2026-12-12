# API Reference

This reference lists the primary public classes and functions in `src/orbitguard/`.

## Versioned mission-control API

The React Earth Explorer uses the FastAPI routes documented in [mission_control.md](mission_control.md). The routes are under `/api/v1/mission` and include Earth imagery metadata, CelesTrak TLE catalogue and SGP4 orbit samples, historical conjunction records, timeline metadata, data-source provenance, and a live WebSocket status stream.

Satellite states use UTC and TEME coordinates. They are labeled `PROPAGATED`; feed freshness is labeled `LIVE` or `CACHED`. The historical conjunction dataset does not contain absolute UTC TCA or NORAD object IDs, and its risk field is not presented as physical collision probability.

## External data feeds

The FastAPI backend exposes these read-only integrations under `/api/integrations/`:

- `GET /nasa-ssc/observatories` fetches the SSCWeb REST API v2 observatory catalogue.
- `GET /noaa/planetary-k-index` fetches NOAA SWPC's current planetary K-index records.
- `GET /gfz/kpdata?startdate=2010-01-01&enddate=YYYY-MM-DD&format=kp1|kp2` fetches the original GFZ ASCII data. The default end date is today, and the response preserves the source text because the two GFZ formats have different column layouts.
- `GET /celestrak/iss/gp` fetches the current CelesTrak GP JSON record for NORAD catalog ID 25544.
- `GET /space-track/satcat` fetches active SATCAT entries with orbital periods from 1430 to 1450 minutes.
- `GET /space-track/boxscore` fetches the Space-Track boxscore JSON.

Space-Track routes require `SPACETRACK_USERNAME` and `SPACETRACK_PASSWORD` in the process environment or the repository `.env` file. Copy `.env.example` to `.env` and add credentials locally; never commit them. The SATCAT export can also be generated from the `backend` directory with `python -m app.integrations.spacetrack_client`.

GFZ Kp data are provided by the GFZ German Research Centre for Geosciences; cite Matzka et al. (2021), https://doi.org/10.1029/2020SW002641, when using them.

## Configuration (`orbitguard.config`)
- `get_project_root() -> Path`
- `load_yaml_config(path: Path) -> dict`
- `load_all_configs() -> dict`
- `resolve_path(relative_path: str) -> Path`

## Data & Validation (`orbitguard.data`)
- `load_cdm_dataset(path: Path | str, ...) -> pd.DataFrame` (`loader.py`)
- `validate_cdm_dataframe(df: pd.DataFrame, ...) -> ValidationResult` (`validator.py`)
- `get_predictor_columns(df: pd.DataFrame, ...) -> list[str]` (`preprocessing.py`)
- `split_by_event_id(df: pd.DataFrame, ...)` (`preprocessing.py`)
- `CDMPipelinePreprocessor` (`preprocessing.py`)
- `generate_dataset_report()`, `save_validation_artifacts()` (`dataset_report.py`)
- `analyze_feature_distributions()`, `compare_train_test_schemas()` (`feature_analysis.py`)

## Features & Physics (`orbitguard.features`, `orbitguard.physics`)
- `FeatureEngineer`, `engineer_features()` (`features/engineering.py`)
- `EventFeatureEngineer`, `compute_event_features()` (`features/event_features.py`)
- `evaluate_orbital_geometry()`, `compute_miss_distance()`, `compute_relative_speed()` (`physics/orbital_geometry.py`)
- `validate_covariance_matrix()`, `build_position_covariance_3x3()`, `compute_covariance_metrics()` (`physics/covariance_analysis.py`)

## Models (`orbitguard.models`)
- `DummyRiskRegressor` (`baseline.py`)
- `RandomForestRiskRegressor`, `RandomForestRegressorConfig` (`random_forest.py`)
- `GradientBoostingRiskRegressor`, `GradientBoostingRegressorConfig` (`gradient_boosting.py`)
- `BayesianRidgeRiskRegressor` (`bayesian_model.py`)
- `CDMPredictor` (`predictor.py`)
- `ModelRegistry` (`model_registry.py`)

## Uncertainty (`orbitguard.uncertainty` & `orbitguard.uncertainty_pipeline`)
- `BayesianRidgeUncertaintyRegressor`, `BootstrapEnsembleUncertaintyRegressor` (`bayesian_regression.py`)
- `compute_bayesian_epistemic_std()`, `compute_ensemble_epistemic_std()` (`epistemic.py`)
- `estimate_homoscedastic_aleatoric_std()` (`aleatoric.py`)
- `gaussian_prediction_interval()` (`prediction_intervals.py`)
- `PredictiveDistribution` (`predictive_distribution.py`)
- `interval_coverage()`, `mean_interval_width()`, `gaussian_nll()` (`uncertainty_metrics.py`)
- `UncertaintyAwarePipeline` (`uncertainty_pipeline.py`)

## Calibration (`orbitguard.calibration`)
- `RiskCalibrator` (`calibration.py`)
- `IsotonicRiskCalibrator` (`isotonic.py`)
- `SplitConformalRegressor` (`conformal.py`)
- `compute_reliability_table()` (`reliability.py`)
- `evaluate_calibration_suite()`, `compute_mace()`, `compute_calibration_slope_intercept()` (`calibration_metrics.py`)
- `save_calibration_artifacts()` (`calibration_report.py`)

## OOD Detection (`orbitguard.ood`)
- `UnifiedOODDetector`, `OODStatus` (`detector.py`)
- `MahalanobisOOD` (`mahalanobis.py`)
- `IsolationForestOOD` (`isolation_forest.py`)
- `compute_psi()`, `compute_ks_test()`, `compute_feature_drift_report()` (`feature_drift.py`)
- `DistributionMonitor` (`distribution_monitor.py`)
- `generate_ood_report()`, `save_ood_report()` (`ood_report.py`)

## Reliability & Decision (`orbitguard.reliability_pipeline`, `orbitguard.decision`)
- `assess_prediction_reliability()`, `summarize_reliability_batch()` (`reliability_pipeline.py`)
- `ManeuverScenario`, `ScenarioEvaluation`, `DecisionSupportResult`, `compute_expected_cost()`, `evaluate_maneuver_scenarios()` (`decision/maneuver_support.py`)

## Visualization (`orbitguard.visualization`)
- `ConjunctionVisualizer`, `build_conjunction_figure()` (`conjunction_visualizer.py`)
- `inspect_and_build_conjunction_data()`, `create_synthetic_conjunction_data()` (`visualization_data.py`)
- `propagate_two_body()`, `estimate_orbital_period_s()` (`trajectory.py`)
- `analyze_covariance()`, `create_covariance_ellipsoid_trace()` (`uncertainty_visualizer.py`)
