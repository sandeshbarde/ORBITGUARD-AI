"""Reproducible baseline model experiments for ORBITGUARD AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_tracking import (  # noqa: E402
    ExperimentTracker,
    compute_dataset_version,
    load_experiment_config,
)
from orbitguard.config import load_all_configs  # noqa: E402


def load_experiment_data(
    max_rows: int | None = None, seed: int = 42
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Load dataset and return (X, y, groups, feature_config)."""
    configs = load_all_configs()
    master_cfg = configs["config"]
    dataset_path = ROOT / master_cfg["paths"]["default_dataset"]
    target_col = master_cfg["dataset"]["target_column"]
    id_col = master_cfg["dataset"]["id_column"]
    forbidden = set(master_cfg["dataset"]["forbidden_predictors"])

    if dataset_path.exists():
        df = pd.read_csv(dataset_path, nrows=max_rows)
    else:
        rng = np.random.default_rng(seed)
        n = max_rows or 500
        df = pd.DataFrame(
            {
                id_col: np.repeat(np.arange(n // 5), 5),
                "time_to_tca": rng.uniform(0.1, 7.0, size=n),
                "miss_distance": rng.lognormal(mean=6.0, sigma=1.2, size=n),
                "relative_speed": rng.uniform(1000.0, 15000.0, size=n),
                target_col: rng.normal(-5.0, 1.5, size=n),
            }
        )

    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c not in forbidden
    ]
    X = df[numeric_cols]
    y = df[target_col].astype(float)
    groups = df[id_col] if id_col in df.columns else pd.Series(np.arange(len(df)))

    feat_cfg = {
        "n_features": len(numeric_cols),
        "feature_names": numeric_cols[:20],
        "imputation": "median",
        "scaling": "standard",
    }
    return X, y, groups, feat_cfg


def build_model(name: str, seed: int) -> Pipeline:
    """Build a scikit-learn pipeline for a named baseline model."""
    estimators = {
        "ridge": Ridge(alpha=1.0, random_state=seed),
        "random_forest": RandomForestRegressor(
            n_estimators=50, max_depth=10, random_state=seed, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=50, max_depth=4, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=50, max_depth=6, random_state=seed
        ),
    }
    if name not in estimators:
        raise ValueError(f"Unknown baseline model: {name}")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimators[name]),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ORBITGUARD AI baseline experiments.")
    parser.add_argument("--quick", action="store_true", help="Limit rows for fast verification.")
    args = parser.parse_args()

    exp_cfg = load_experiment_config()
    seed = int(exp_cfg["experiment"]["random_seed"])
    max_rows = int(exp_cfg["experiment"]["max_rows_quick"]) if args.quick else None
    dataset_version = compute_dataset_version(
        "test_data.csv", exp_cfg["experiment"]["dataset_version"]
    )

    X, y, groups, feat_cfg = load_experiment_data(max_rows=max_rows, seed=seed)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    for model_name in exp_cfg["baselines"]["models"]:
        model_cfg = {"model_name": model_name, "params": {"random_state": seed}}
        with ExperimentTracker(
            experiment_name=f"baseline_{model_name}",
            dataset_version=dataset_version,
            feature_config=feat_cfg,
            model_config=model_cfg,
            random_seed=seed,
            validation_strategy=exp_cfg["experiment"]["validation_strategy"],
            results_dir=exp_cfg["experiment"]["results_dir"],
        ) as tracker:
            pipe = build_model(model_name, seed)
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            metrics = {
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 5),
                "mae": round(float(mean_absolute_error(y_test, preds)), 5),
                "r2": round(float(r2_score(y_test, preds)), 5),
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
            }
            out_path = tracker.log_run(metrics=metrics, notes="Baseline regression run")
            print(f"[{model_name}] metrics={metrics} -> {out_path.name}")


if __name__ == "__main__":
    main()
