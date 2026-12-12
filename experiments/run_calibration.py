"""Reproducible calibration experiments for ORBITGUARD AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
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
    parser = argparse.ArgumentParser(description="Run ORBITGUARD AI calibration experiments.")
    parser.add_argument("--quick", action="store_true", help="Limit rows for fast verification.")
    args = parser.parse_args()

    exp_cfg = load_experiment_config()
    seed = int(exp_cfg["experiment"]["random_seed"])
    max_rows = int(exp_cfg["experiment"]["max_rows_quick"]) if args.quick else None
    alpha = float(exp_cfg["calibration"]["alpha"])
    dataset_version = compute_dataset_version(
        "test_data.csv", exp_cfg["experiment"]["dataset_version"]
    )

    X, y, groups, feat_cfg = load_experiment_data(max_rows=max_rows, seed=seed)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train_idx, rest_idx = next(gss1.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    cal_rel, test_rel = next(gss2.split(X.iloc[rest_idx], y.iloc[rest_idx], groups.iloc[rest_idx]))
    cal_idx = rest_idx[cal_rel]
    test_idx = rest_idx[test_rel]

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HistGradientBoostingRegressor(max_iter=50, random_state=seed)),
        ]
    )
    pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
    cal_preds = pipe.predict(X.iloc[cal_idx])
    test_preds = pipe.predict(X.iloc[test_idx])
    y_cal = y.iloc[cal_idx].to_numpy()
    y_test = y.iloc[test_idx].to_numpy()

    model_cfg = {"methods": exp_cfg["calibration"]["methods"], "alpha": alpha}
    with ExperimentTracker(
        experiment_name="calibration_suite",
        dataset_version=dataset_version,
        feature_config=feat_cfg,
        model_config=model_cfg,
        random_seed=seed,
        validation_strategy=exp_cfg["experiment"]["validation_strategy"],
        results_dir=exp_cfg["experiment"]["results_dir"],
    ) as tracker:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(cal_preds, y_cal)
        iso_test = iso.predict(test_preds)

        residuals = np.abs(y_cal - cal_preds)
        q = float(np.quantile(residuals, 1.0 - alpha))
        conformal_cov = float(np.mean((y_test >= test_preds - q) & (y_test <= test_preds + q)))

        metrics = {
            "raw_rmse": round(float(np.sqrt(mean_squared_error(y_test, test_preds))), 5),
            "isotonic_rmse": round(float(np.sqrt(mean_squared_error(y_test, iso_test))), 5),
            "isotonic_mae": round(float(mean_absolute_error(y_test, iso_test)), 5),
            "conformal_quantile": round(q, 5),
            "conformal_coverage": round(conformal_cov, 5),
            "target_coverage": round(1.0 - alpha, 5),
        }
        out_path = tracker.log_run(metrics=metrics, notes="Isotonic + split conformal calibration")
        print(f"[calibration] metrics={metrics} -> {out_path.name}")


if __name__ == "__main__":
    main()
