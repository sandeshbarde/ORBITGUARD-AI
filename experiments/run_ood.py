"""Reproducible Out-of-Distribution (OOD) detection experiments for ORBITGUARD AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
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
    parser = argparse.ArgumentParser(description="Run ORBITGUARD AI OOD experiments.")
    parser.add_argument("--quick", action="store_true", help="Limit rows for fast verification.")
    args = parser.parse_args()

    exp_cfg = load_experiment_config()
    seed = int(exp_cfg["experiment"]["random_seed"])
    max_rows = int(exp_cfg["experiment"]["max_rows_quick"]) if args.quick else None
    contamination = float(exp_cfg["ood"]["contamination"])
    dataset_version = compute_dataset_version(
        "test_data.csv", exp_cfg["experiment"]["dataset_version"]
    )

    X, y, groups, feat_cfg = load_experiment_data(max_rows=max_rows, seed=seed)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    X_train_s = prep.fit_transform(X.iloc[train_idx])
    X_test_s = prep.transform(X.iloc[test_idx])

    model_cfg = {"methods": exp_cfg["ood"]["methods"], "contamination": contamination}
    with ExperimentTracker(
        experiment_name="ood_detection",
        dataset_version=dataset_version,
        feature_config=feat_cfg,
        model_config=model_cfg,
        random_seed=seed,
        validation_strategy=exp_cfg["experiment"]["validation_strategy"],
        results_dir=exp_cfg["experiment"]["results_dir"],
    ) as tracker:
        iso_forest = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1)
        iso_forest.fit(X_train_s)
        test_flags = iso_forest.predict(X_test_s)
        ood_rate_id = float(np.mean(test_flags == -1))

        # Synthetic shifted OOD batch (+4 std shift)
        X_shifted = X_test_s + 4.0
        shifted_flags = iso_forest.predict(X_shifted)
        ood_rate_shifted = float(np.mean(shifted_flags == -1))

        metrics = {
            "id_flagged_rate": round(ood_rate_id, 5),
            "shifted_ood_detection_rate": round(ood_rate_shifted, 5),
            "n_train": int(len(X_train_s)),
            "n_test": int(len(X_test_s)),
        }
        out_path = tracker.log_run(metrics=metrics, notes="IsolationForest OOD detection run")
        print(f"[ood] metrics={metrics} -> {out_path.name}")


if __name__ == "__main__":
    main()
