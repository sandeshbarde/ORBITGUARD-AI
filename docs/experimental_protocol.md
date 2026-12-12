# Experimental Protocol

This document defines the standardized experimental protocol for reproducible evaluation in ORBITGUARD AI.

## 1. Reproducibility

- Global random seed is set via `set_global_seed()` (`src/orbitguard/utils/reproducibility.py`) and configured in `configs/config.yaml`.

## 2. Data Splitting (No Leakage)

- **Event-Level Splitting**: All train/validation/test splits and K-fold cross-validation (`event_level_split()`, `iter_event_kfold()` in `src/orbitguard/evaluation/validation.py`) group strictly by `event_id`.
- **Target Exclusion**: `risk` is strictly excluded from all predictor matrices via `get_predictor_columns()`.

## 3. Evaluation Metrics (`src/orbitguard/evaluation/metrics.py`)

| Category | Metrics |
| :--- | :--- |
| **Regression** | `compute_mae`, `compute_rmse`, `compute_r2`, `compute_spearman` |
| **Uncertainty** | `compute_prediction_interval_metrics`, `interval_coverage`, `mean_interval_width`, `gaussian_nll` |
| **Calibration** | `compute_mace`, `compute_calibration_slope_intercept`, `compute_ece`, `compute_brier_score` |
| **OOD Detection** | `compute_ood_auroc` |
| **Decision Support** | `compute_decision_regret` |

## 4. Standard Execution Sequence

```powershell
python scripts/validate_dataset.py
python scripts/train.py
python scripts/train_uncertainty.py
python scripts/evaluate.py
python scripts/evaluate_uncertainty.py
python scripts/calibrate_risk.py
python scripts/detect_ood.py
```
