"""Train all registered ORBITGUARD serving artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from orbitguard.calibration.calibration import RiskCalibrator
from orbitguard.models.gradient_boosting import (
    GradientBoostingRegressorConfig,
    GradientBoostingRiskRegressor,
)
from orbitguard.models.ood_detector import OODDetector
from orbitguard.uncertainty.bayesian_regression import (
    BootstrapEnsembleConfig,
    BootstrapEnsembleUncertaintyRegressor,
)


EXCLUDED_COLUMNS = frozenset({"risk", "high_risk", "label", "target", "event_id"})


def save_metadata(directory: Path, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metadata.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def load_data(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(path)
    if "risk" not in df.columns or "event_id" not in df.columns:
        raise ValueError("Training data must contain risk and event_id columns.")

    feature_names = [
        column
        for column in df.columns
        if column.lower() not in EXCLUDED_COLUMNS
        and pd.api.types.is_numeric_dtype(df[column])
    ]
    X_float = (
        df[feature_names]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    X_float = np.nan_to_num(X_float, nan=0.0, posinf=1e6, neginf=-1e6)
    X = np.clip(X_float, -1e6, 1e6).astype(np.float32)
    y = df["risk"].to_numpy(dtype=np.float64)
    groups = df["event_id"].to_numpy()
    return X, y, groups, feature_names


def main() -> int:
    parser = argparse.ArgumentParser(description="Train registered ORBITGUARD serving models.")
    parser.add_argument("--data", type=Path, default=Path("test_data.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_path = args.data if args.data.is_absolute() else root / args.data
    models_dir = args.models_dir if args.models_dir.is_absolute() else root / args.models_dir
    X, y, groups, feature_names = load_data(data_path)

    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    train_val_idx, test_idx = next(gss_test.split(X, y, groups))
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=args.seed + 1)
    train_rel, val_rel = next(
        gss_val.split(X[train_val_idx], y[train_val_idx], groups[train_val_idx])
    )
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]

    collision_dir = models_dir / "collision_risk_prediction"
    collision_dir.mkdir(parents=True, exist_ok=True)
    collision = GradientBoostingRiskRegressor(
        config=GradientBoostingRegressorConfig(random_state=args.seed),
        feature_names=feature_names,
    )
    collision.fit(X[train_idx], y[train_idx])
    joblib.dump(collision, collision_dir / "model.joblib", compress=3)

    val_pred = collision.predict(X[val_idx])
    test_pred = collision.predict(X[test_idx])
    collision_metrics = {
        "model_name": "collision_risk_prediction",
        "version": "1.0",
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "feature_names": feature_names,
        "val_mae": float(mean_absolute_error(y[val_idx], val_pred)),
        "val_rmse": float(root_mean_squared_error(y[val_idx], val_pred)),
        "val_r2": float(r2_score(y[val_idx], val_pred)),
        "test_mae": float(mean_absolute_error(y[test_idx], test_pred)),
        "test_rmse": float(root_mean_squared_error(y[test_idx], test_pred)),
        "test_r2": float(r2_score(y[test_idx], test_pred)),
    }
    save_metadata(collision_dir, collision_metrics)

    uncertainty_dir = models_dir / "bayesian_uncertainty"
    uncertainty_dir.mkdir(parents=True, exist_ok=True)
    uncertainty = BootstrapEnsembleUncertaintyRegressor(
        config=BootstrapEnsembleConfig(
            n_estimators=10,
            subsample_fraction=0.85,
            max_iter=80,
            max_depth=5,
            learning_rate=0.08,
            seed=args.seed,
        ),
        feature_names=feature_names,
    )
    uncertainty.fit(X[train_idx], y[train_idx])
    joblib.dump(uncertainty, uncertainty_dir / "model.joblib", compress=3)
    uncertainty_pred = uncertainty.predict(X[val_idx])
    uncertainty_metrics = {
        "model_name": "bayesian_uncertainty",
        "version": "1.0",
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "n_train": int(len(train_idx)),
        "feature_names": feature_names,
        "val_mae": float(mean_absolute_error(y[val_idx], uncertainty_pred)),
        "val_rmse": float(root_mean_squared_error(y[val_idx], uncertainty_pred)),
    }
    save_metadata(uncertainty_dir, uncertainty_metrics)

    calibration_dir = models_dir / "risk_calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    calibrator = RiskCalibrator(method="conformal", nominal_coverage=0.90)
    calibrator.fit(
        y_true=y[val_idx],
        y_pred=val_pred,
    )
    joblib.dump(calibrator, calibration_dir / "model.joblib", compress=3)
    save_metadata(
        calibration_dir,
        {
            "model_name": "risk_calibration",
            "version": "1.0",
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "method": "conformal",
            "nominal_coverage": 0.90,
            "n_calibration": int(len(val_idx)),
        },
    )

    ood_dir = models_dir / "ood_detection"
    ood_dir.mkdir(parents=True, exist_ok=True)
    ood = OODDetector(contamination=0.02, random_state=args.seed)
    ood.fit(X[train_idx])
    joblib.dump(ood, ood_dir / "model.joblib", compress=3)
    ood_result = ood.score(X[val_idx])
    save_metadata(
        ood_dir,
        {
            "model_name": "ood_detection",
            "version": "1.0",
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "n_train": int(len(train_idx)),
            "feature_names": feature_names,
            "val_flagged_rate": float(np.mean(ood_result.is_ood)),
        },
    )

    print(json.dumps({
        "collision_risk_prediction": collision_metrics,
        "bayesian_uncertainty": uncertainty_metrics,
        "risk_calibration": {"status": "saved", "nominal_coverage": 0.90},
        "ood_detection": {"status": "saved", "val_flagged_rate": float(np.mean(ood_result.is_ood))},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
