"""CLI training script for ORBITGUARD AI continuous log-risk regression models.

Performs event-level (GroupShuffleSplit on ``event_id``) train/val/test splitting,
strictly excludes ``risk`` and target/ID columns from predictors, trains all 4
regression models (Dummy, RandomForest, HistGradientBoosting, BayesianRidge),
fits an OODDetector on the training split, and saves artifacts via ModelRegistry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from orbitguard.models import (
    BayesianRidgeRiskRegressor,
    DummyRiskRegressor,
    GradientBoostingRiskRegressor,
    ModelRegistry,
    OODDetector,
    RandomForestRiskRegressor,
)


EXCLUDED_COLUMNS = frozenset({"risk", "high_risk", "label", "target", "event_id"})


def load_config(config_path: str | None) -> dict[str, Any]:
    """Load YAML or JSON configuration file if provided."""
    if not config_path:
        return {}
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(text) or {}
    return json.loads(text)


def build_regression_models(feature_names: list[str]) -> dict[str, Any]:
    """Instantiate all 4 continuous log-risk regression models."""
    return {
        "dummy": DummyRiskRegressor(feature_names=feature_names),
        "random_forest": RandomForestRiskRegressor(feature_names=feature_names),
        "gradient_boosting": GradientBoostingRiskRegressor(feature_names=feature_names),
        "bayesian_ridge": BayesianRidgeRiskRegressor(feature_names=feature_names),
    }


def event_level_split(
    df: pd.DataFrame,
    event_col: str = "event_id",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices into train/val/test without leaking events across splits."""
    groups = df[event_col].values
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(df, groups=groups))

    relative_val = val_size / max(1.0 - test_size, 1e-6)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=random_state + 1)
    tr_rel, val_rel = next(gss_val.split(df.iloc[train_val_idx], groups=groups[train_val_idx]))
    return train_val_idx[tr_rel], train_val_idx[val_rel], test_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ORBITGUARD AI regression models.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config.")
    parser.add_argument("--data", type=str, required=True, help="Path to training CSV/Parquet.")
    parser.add_argument("--registry-dir", type=str, default="models", help="Model registry dir.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", args.seed))

    data_path = Path(args.data)
    df = pd.read_parquet(data_path) if data_path.suffix == ".parquet" else pd.read_csv(data_path)

    if "risk" not in df.columns or "event_id" not in df.columns:
        raise ValueError("Dataset must contain 'risk' (target) and 'event_id' (for splitting).")

    y = df["risk"].to_numpy(dtype=np.float64)
    feature_cols = [
        c for c in df.columns
        if c.lower() not in EXCLUDED_COLUMNS and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)

    tr_idx, val_idx, te_idx = event_level_split(df, random_state=seed)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    ood = OODDetector(random_state=seed).fit(X_tr)
    registry = ModelRegistry(registry_dir=args.registry_dir)
    models = build_regression_models(feature_names=feature_cols)

    summary: dict[str, Any] = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        val_pred = model.predict(X_val)
        te_pred = model.predict(X_te)

        metrics = {
            "n_train": int(len(tr_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(te_idx)),
            "val_mae": float(mean_absolute_error(y_val, val_pred)),
            "val_rmse": float(root_mean_squared_error(y_val, val_pred)),
            "val_r2": float(r2_score(y_val, val_pred)),
            "test_mae": float(mean_absolute_error(y_te, te_pred)),
            "test_rmse": float(root_mean_squared_error(y_te, te_pred)),
            "test_r2": float(r2_score(y_te, te_pred)),
            "feature_names": feature_cols,
        }
        registry.save_model(model=model, model_name=name, metadata=metrics, ood_detector=ood)
        summary[name] = {k: v for k, v in metrics.items() if k != "feature_names"}

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
