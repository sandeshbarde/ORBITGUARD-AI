"""OOD report generation and artifact saving."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


def generate_ood_report(
    batch_results: List[Dict[str, Any]],
    shift_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate per-sample OOD results and dataset shift summary into a report."""
    total = len(batch_results)
    counts: Dict[str, int] = {}
    for res in batch_results:
        st = str(res.get("ood_status", "NOT_EVALUATED"))
        counts[st] = counts.get(st, 0) + 1

    return {
        "total_samples": total,
        "status_counts": counts,
        "distribution_shift_status": shift_summary.get("status", "NOT_EVALUATED"),
        "n_features_checked": shift_summary.get("n_features_checked", 0),
        "n_critical_drift": shift_summary.get("n_critical_drift", 0),
        "n_warning_drift": shift_summary.get("n_warning_drift", 0),
        "drifted_features": shift_summary.get("drifted_features", []),
    }


def save_ood_report(
    report: Dict[str, Any],
    drift_table: pd.DataFrame,
    output_dir: str | Path = "reports/ood",
) -> Path:
    """Save OOD summary JSON and feature drift CSV to `output_dir`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "ood_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not drift_table.empty:
        csv_path = out_path / "feature_drift.csv"
        drift_table.to_csv(csv_path, index=False)

    logger.info("Saved OOD report to %s", out_path)
    return out_path
