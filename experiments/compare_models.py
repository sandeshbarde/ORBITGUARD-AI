"""Compare recorded ORBITGUARD AI experiments from the non-overwriting registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_tracking import get_project_root, load_experiment_config  # noqa: E402


def load_registry(results_dir: str | Path) -> pd.DataFrame:
    """Load all experiment records from experiment_registry.jsonl."""
    res_path = Path(results_dir)
    if not res_path.is_absolute():
        res_path = get_project_root() / res_path
    registry_path = res_path / "experiment_registry.jsonl"
    if not registry_path.exists():
        return pd.DataFrame()

    rows = []
    with registry_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            flat = {
                "experiment_id": rec["experiment_id"],
                "experiment_name": rec["experiment_name"],
                "dataset_version": rec["dataset_version"],
                "random_seed": rec["random_seed"],
                "training_date": rec["training_date"],
                "runtime_seconds": rec["runtime_seconds"],
                "memory_consumption_mb": rec["memory_consumption_mb"],
            }
            for k, v in rec.get("metrics", {}).items():
                flat[f"metric_{k}"] = v
            rows.append(flat)
    return pd.DataFrame(rows)


def main() -> None:
    exp_cfg = load_experiment_config()
    results_dir = exp_cfg["experiment"]["results_dir"]
    df = load_registry(results_dir)
    if df.empty:
        print("No experiments recorded yet.")
        return

    res_path = get_project_root() / results_dir
    summary_csv = res_path / "experiment_comparison.csv"
    df.to_csv(summary_csv, index=False)
    print(f"Loaded {len(df)} experiment runs. Summary saved to {summary_csv}")
    cols = [c for c in ["experiment_id", "experiment_name", "metric_rmse", "metric_r2", "runtime_seconds", "memory_consumption_mb"] if c in df.columns]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
