"""CLI script to evaluate Bayesian/Bootstrap uncertainty models on event-split data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from orbitguard.uncertainty import (
    PredictiveDistribution,
    gaussian_nll,
    gaussian_prediction_interval,
    interval_coverage,
    mean_interval_width,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ORBITGUARD uncertainty model.")
    parser.add_argument("--model", type=str, required=True, help="Path to saved .joblib model.")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV/Parquet dataset.")
    parser.add_argument("--output", type=str, default="reports/uncertainty/eval_metrics.json")
    parser.add_argument("--confidence", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model = joblib.load(Path(args.model))
    data_path = Path(args.data)
    df = pd.read_parquet(data_path) if data_path.suffix == ".parquet" else pd.read_csv(data_path)
    if "risk" not in df.columns or "event_id" not in df.columns:
        raise ValueError("Dataset must contain 'risk' and 'event_id'.")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    _, te_idx = next(gss.split(df, groups=df["event_id"].values))

    feature_cols = model.feature_names
    X_te = df.iloc[te_idx][feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_te = df.iloc[te_idx]["risk"].to_numpy(dtype=np.float64)

    mean, ep_std, al_std, tot_std = model.predict_decomposed(X_te)
    dist = PredictiveDistribution(
        mean=mean, epistemic_std=ep_std, aleatoric_std=al_std, total_std=tot_std
    )
    records = dist.to_structured_records(confidence=args.confidence)

    metrics: dict[str, float | int | None] = {"n_test": int(len(te_idx))}
    if tot_std is not None:
        lo, hi = gaussian_prediction_interval(mean, tot_std, confidence=args.confidence)
        metrics["interval_coverage"] = interval_coverage(y_te, lo, hi)
        metrics["mean_interval_width"] = mean_interval_width(lo, hi)
        metrics["gaussian_nll"] = gaussian_nll(y_te, mean, tot_std)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"metrics": metrics, "sample_record": records[0] if records else None}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
