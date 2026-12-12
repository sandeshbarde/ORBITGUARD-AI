# Pending Evaluation Tables — ORBITGUARD AI

> **STRICT RESULTS POLICY**: No experimental runs have been executed in this repository yet (`models/` and `reports/` contain no trained artifacts or evaluation outputs). All metric cells below are marked **Not yet evaluated.**

## Table 1: Model Performance Comparison (Event-Level Split)

| Model | MAE (log10 risk) | RMSE (log10 risk) | R² | High-Risk F1 (risk > -6.0) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Persistence Baseline (Latest CDM) | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_baselines.py` |
| Linear / Ridge Regression | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_baselines.py` |
| Random Forest | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_baselines.py` |
| XGBoost | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_baselines.py` |
| LightGBM | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_baselines.py` |
| Bayesian / MC-Dropout / Ensemble | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_uncertainty.py` |

## Table 2: Uncertainty Calibration & Conformal Coverage

| Method | Empirical Coverage (90% Target) | Mean Interval Width | ECE | NLL | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Uncalibrated Ensemble | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_uncertainty.py` |
| Split Conformal Prediction | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_calibration.py` |
| Conformalized Quantile Regression (CQR) | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_calibration.py` |
| Temperature / Isotonic Calibration | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_calibration.py` |

## Table 3: Out-of-Distribution (OOD) Detection & Distribution Shift

| Detector | AUROC (In-Dist vs Shifted) | FPR @ 95% TPR | High-Risk Enrichment Sensitivity | Status |
| :--- | :--- | :--- | :--- | :--- |
| Mahalanobis Distance | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_ood.py` |
| Isolation Forest | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_ood.py` |
| Combined OOD Ensemble | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Pending `experiments/run_ood.py` |
