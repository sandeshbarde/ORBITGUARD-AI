# Mission Control Dashboard Guide

The ORBITGUARD AI Mission Control Dashboard is a 9-page Streamlit application (`dashboard/app.py`).

## Launching the Dashboard

```powershell
python scripts/run_dashboard.py
```
Or directly:
```powershell
streamlit run dashboard/app.py
```

## Dashboard Pages (`dashboard/pages/`)

1. **`01_overview.py` — Overview**: Dataset validation status, model training status, latest prediction, uncertainty & OOD summary.
2. **`02_dataset_explorer.py` — ESA Dataset Explorer**: Browse CDM records, filter by `event_id`, inspect missingness and feature distributions.
3. **`03_collision_prediction.py` — Collision Risk Prediction**: Run trained models on selected conjunction events and inspect predicted $\log_{10}(P_c)$.
4. **`04_3d_orbit_visualization.py` — 3D Orbit Visualization**: Interactive 3D Earth, satellite trajectories, closest approach, TCA, miss distance, and covariance ellipsoids.
5. **`05_uncertainty_analysis.py` — Bayesian Uncertainty Analysis**: Epistemic vs. aleatoric uncertainty decomposition and prediction intervals.
6. **`06_risk_calibration.py` — Risk Calibration**: Calibration curves, residual distributions, interval coverage, and risk-range diagnostics.
7. **`07_ood_detection.py` — OOD Detection**: OOD status, score, feature drift, and reliability warnings.
8. **`08_maneuver_support.py` — Hypothetical Maneuver Support**: Advisory-only what-if miss-distance & trajectory comparison.
9. **`09_model_performance.py` — Model Performance**: Actual recorded MAE, RMSE, $R^2$, Spearman, training time, and memory usage.

## Services (`dashboard/services/`)

- `dataset_service.py`: Cached dataset loading and event filtering.
- `model_service.py`: Model artifact loading via `ModelRegistry`.
- `prediction_service.py`: End-to-end prediction, uncertainty, and OOD inference.
- `visualization_service.py`: 3D conjunction figure generation.
