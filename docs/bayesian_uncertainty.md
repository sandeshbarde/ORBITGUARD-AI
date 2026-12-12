# Bayesian Uncertainty Quantification

ORBITGUARD AI quantifies both **epistemic** (model) and **aleatoric** (data/noise) uncertainty for every collision risk prediction.

## Implemented Components (`src/orbitguard/uncertainty/`)

| Symbol | Module | Role |
| :--- | :--- | :--- |
| `BayesianRidgeUncertaintyRegressor` | `bayesian_regression.py` | Closed-form Bayesian Ridge regression with posterior predictive standard deviation. |
| `BootstrapEnsembleUncertaintyRegressor` | `bayesian_regression.py` | Bootstrap ensemble of regressors for non-linear epistemic uncertainty estimation. |
| `compute_bayesian_epistemic_std` | `epistemic.py` | Extracts epistemic standard deviation from Bayesian posterior covariance. |
| `compute_ensemble_epistemic_std` | `epistemic.py` | Computes epistemic standard deviation across ensemble members. |
| `estimate_homoscedastic_aleatoric_std` | `aleatoric.py` | Estimates irreducible residual noise standard deviation. |
| `gaussian_prediction_interval` | `prediction_intervals.py` | Constructs $(1 - \alpha)$ Gaussian prediction intervals from total predictive std. |
| `PredictiveDistribution` | `predictive_distribution.py` | Dataclass holding mean, epistemic std, aleatoric std, total std, and interval bounds. |
| `interval_coverage`, `mean_interval_width`, `gaussian_nll` | `uncertainty_metrics.py` | Evaluates interval calibration, sharpness, and negative log-likelihood. |

## End-to-End Uncertainty Pipeline

`UncertaintyAwarePipeline` (`src/orbitguard/uncertainty_pipeline.py`) integrates preprocessing, uncertainty-aware regression, and interval generation.

### CLI Usage
```powershell
python scripts/train_uncertainty.py
python scripts/evaluate_uncertainty.py
python scripts/run_uncertainty_pipeline.py
```
