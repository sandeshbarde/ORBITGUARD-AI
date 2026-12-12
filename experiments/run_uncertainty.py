"""Reproducible uncertainty quantification experiments for ORBITGUARD AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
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
from run_baselines import load_experiment_data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ORBITGUARD AI uncertainty experiments.")
    parser.add_argument("--quick", action="store_true", help="Limit rows for fast verification.")
    args = parser.parse_args()

    exp_cfg = load_experiment_config()
    seed = int(exp_cfg["experiment"]["random_seed"])
    max_rows = int(exp_cfg["experiment"]["max_rows_quick"]) if args.quick else None
    n_bootstrap = int(exp_cfg["uncertainty"]["n_bootstrap"])
    alpha = float(exp_cfg["uncertainty"]["alpha"])
    dataset_version = compute_dataset_version(
        "test_data.csv", exp_cfg["experiment"]["dataset_version"]
    )

    X, y, groups, feat_cfg = load_experiment_data(max_rows=max_rows, seed=seed)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model_cfg = {
        "method": "bootstrap_ensemble",
        "base_estimator": "HistGradientBoostingRegressor",
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
    }

    with ExperimentTracker(
        experiment_name="uncertainty_bootstrap",
        dataset_version=dataset_version,
        feature_config=feat_cfg,
        model_config=model_cfg,
        random_seed=seed,
        validation_strategy=exp_cfg["experiment"]["validation_strategy"],
        results_dir=exp_cfg["experiment"]["results_dir"],
    ) as tracker:
        rng = np.random.default_rng(seed)
        boot_preds = []
        n_train = len(X_train)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n_train, size=n_train)
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        HistGradientBoostingRegressor(max_iter=40, random_state=seed + b),
                    ),
                ]
            )
            pipe.fit(X_train.iloc[idx], y_train.iloc[idx])
            boot_preds.append(pipe.predict(X_test))

        preds_arr = np.vstack(boot_preds)
        mean_pred = preds_arr.mean(axis=0)
        epistemic_std = preds_arr.std(axis=0)
        z = 1.645 if abs(alpha - 0.10) < 1e-6 else 1.96
        lower = mean_pred - z * epistemic_std
        upper = mean_pred + z * epistemic_std
        coverage = float(np.mean((y_test.to_numpy() >= lower) & (y_test.to_numpy() <= upper)))
        mean_width = float(np.mean(upper - lower))
        rmse = float(np.sqrt(mean_squared_error(y_test, mean_pred)))

        metrics = {
            "rmse": round(rmse, 5),
            "mean_epistemic_std": round(float(np.mean(epistemic_std)), 5),
            "interval_coverage": round(coverage, 5),
            "mean_interval_width": round(mean_width, 5),
            "n_bootstrap": n_bootstrap,
        }
        out_path = tracker.log_run(metrics=metrics, notes="Bootstrap epistemic uncertainty run")
        print(f"[uncertainty] metrics={metrics} -> {out_path.name}")


if __name__ == "__main__":
    main()
