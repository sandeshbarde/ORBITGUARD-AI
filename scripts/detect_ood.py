"""CLI script to run Out-of-Distribution (OOD) detection and drift monitoring."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import pandas as pd

from orbitguard.ood import (
    DistributionMonitor,
    UnifiedOODDetector,
    generate_ood_report,
    save_ood_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_EXCLUDED_COLS = {"risk", "max_risk_estimate", "max_risk_scaling", "event_id"}


def _select_numeric_features(
    ref_df: pd.DataFrame,
    target_df: pd.DataFrame,
) -> List[str]:
    """Select shared numeric predictor columns, excluding target/ID columns."""
    return [
        c
        for c in ref_df.columns
        if c in target_df.columns
        and c not in _EXCLUDED_COLS
        and pd.api.types.is_numeric_dtype(ref_df[c])
    ]


def main() -> None:
    """Run OOD detection and feature drift analysis from CLI."""
    parser = argparse.ArgumentParser(
        description="Run ORBITGUARD AI OOD detection and feature drift monitoring."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Path to reference (in-distribution) CDM CSV file.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="Path to target CDM CSV file to evaluate for OOD/drift.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/ood"),
        help="Directory to save OOD report artifacts.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit for fast CPU testing.",
    )
    args = parser.parse_args()

    ref_df = pd.read_csv(args.reference, nrows=args.nrows)
    tgt_df = pd.read_csv(args.target, nrows=args.nrows)

    features = _select_numeric_features(ref_df, tgt_df)
    if not features:
        raise ValueError("No shared numeric predictor columns found.")

    ref_clean = ref_df[features].dropna()
    tgt_clean = tgt_df[features].dropna()

    detector = UnifiedOODDetector()
    detector.fit(ref_clean)
    batch_results = detector.evaluate_batch(tgt_clean)

    monitor = DistributionMonitor()
    shift_summary = monitor.evaluate_shift(ref_clean, tgt_clean, features=features)

    report = generate_ood_report(batch_results, shift_summary)
    save_ood_report(report, shift_summary["drift_table"], output_dir=args.output_dir)
    logger.info("OOD detection complete: %s", report["status_counts"])


if __name__ == "__main__":
    main()
