# Machine Learning Models

ORBITGUARD AI trains CPU-first regression models to predict continuous collision risk $\log_{10}(P_c)$ from CDM features.

## Implemented Models (`src/orbitguard/models/`)

| Class | Module | Description |
| :--- | :--- | :--- |
| `DummyRiskRegressor` | `baseline.py` | Baseline regressor (mean/median strategy) for sanity-checking against trivial predictions. |
| `RandomForestRiskRegressor` | `random_forest.py` | Scikit-learn Random Forest regressor configured via `RandomForestRegressorConfig`. |
| `GradientBoostingRiskRegressor` | `gradient_boosting.py` | Histogram-based / Gradient Boosting regressor configured via `GradientBoostingRegressorConfig`. |
| `BayesianRidgeRiskRegressor` | `bayesian_model.py` | Bayesian Ridge linear regressor providing closed-form posterior mean and variance. |
| `CDMPredictor` | `predictor.py` | Unified inference wrapper combining preprocessing and trained model prediction. |
| `ModelRegistry` | `model_registry.py` | Saves, loads, and versions trained model artifacts in `models/`. |

## Training & Evaluation

### Train Models
```powershell
python scripts/train.py
```
- Splits data by `event_id` using `split_by_event_id()` / `event_level_split()`.
- Evaluates MAE, RMSE, $R^2$, and Spearman rank correlation (`src/orbitguard/evaluation/metrics.py`).
- Compares models via `compare_regression_models()` (`src/orbitguard/evaluation/model_comparison.py`).

### Evaluate Models
```powershell
python scripts/evaluate.py
```
Generates JSON and Markdown evaluation reports in `reports/`.
