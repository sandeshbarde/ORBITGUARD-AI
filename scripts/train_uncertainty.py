"""CLI script to train Bayesian/Bootstrap uncertainty regression models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

from orbitguard.uncertainty import (
    BayesianRidgeConfig,
    BayesianRidgeUncertaintyRegressor,
    BootstrapEnsembleConfig,
    BootstrapEnsembleUncertaintyRegressor,
)


EXCLUDED_COLUMNS = frozenset({"risk", "high_risk", "label", "target", "event_id"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ORBITGUARD uncertainty model.")
    parser.add_argument("--config", type=str, default="configs/uncertainty_config.yaml")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV/Parquet dataset.")
    parser.add_argument("--model-type", type=str, default=None, choices=["bayesian_ridge", "bootstrap_ensemble"])
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}
    model_type = args.model_type or cfg.get("model_type", "bayesian_ridge")
    output_dir = Path(args.output_dir or cfg.get("output_dir", "models/uncertainty"))
    seed = int(cfg.get("seed", 42))

    data_path = Path(args.data)
    df = pd.read_parquet(data_path) if data_path.suffix == ".parquet" else pd.read_csv(data_path)
    if "risk" not in df.columns or "event_id" not in df.columns:
        raise ValueError("Dataset must contain 'risk' and 'event_id'.")

    y = df["risk"].to_numpy(dtype=np.float64)
    feature_cols = [
        c for c in df.columns
        if c.lower() not in EXCLUDED_COLUMNS and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, _ = next(gss.split(df, groups=df["event_id"].values))

    if model_type == "bayesian_ridge":
        br_cfg = BayesianRidgeConfig(**cfg.get("bayesian_ridge", {}))
        model = BayesianRidgeUncertaintyRegressor(config=br_cfg, feature_names=feature_cols)
    else:
        be_cfg = BootstrapEnsembleConfig(**cfg.get("bootstrap_ensemble", {}), seed=seed)
        model = BootstrapEnsembleUncertaintyRegressor(config=be_cfg, feature_names=feature_cols)

    model.fit(X[tr_idx], y[tr_idx])
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = model.save(output_dir / f"{model_type}.joblib")
    meta = {"model_type": model_type, "n_train": int(len(tr_idx)), "feature_names": feature_cols}
    (output_dir / f"{model_type}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved uncertainty model to {model_path}")


if __name__ == "__main__":
    main()
