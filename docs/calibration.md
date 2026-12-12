# Risk Calibration & Conformal Prediction

ORBITGUARD AI calibrates raw model predictions and prediction intervals so that reported confidence levels match empirical frequencies.

## Implemented Components (`src/orbitguard/calibration/`)

| Symbol | Module | Role |
| :--- | :--- | :--- |
| `RiskCalibrator` | `calibration.py` | Core calibration wrapper for continuous risk predictions. |
| `IsotonicRiskCalibrator` | `isotonic.py` | Non-parametric monotonic calibration using isotonic regression. |
| `SplitConformalRegressor` | `conformal.py` | Distribution-free split conformal prediction intervals with finite-sample coverage guarantees. |
| `compute_reliability_table` | `reliability.py` | Bins predictions vs. observed outcomes for reliability diagrams. |
| `compute_calibration_slope_intercept`, `compute_mace`, `compute_residual_diagnostics`, `evaluate_calibration_suite` | `calibration_metrics.py` | Computes calibration slope/intercept, Mean Absolute Calibration Error (MACE), and residual diagnostics. |
| `save_calibration_artifacts` | `calibration_report.py` | Persists calibration metrics and reliability tables to `reports/calibration/`. |

## CLI Usage

```powershell
python scripts/calibrate_risk.py
```

Configuration is controlled by `configs/calibration_config.yaml`.
