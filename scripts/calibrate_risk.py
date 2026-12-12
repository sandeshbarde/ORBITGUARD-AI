"""CLI script to calibrate ORBITGUARD AI risk predictions and generate reports."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from orbitguard.calibration.calibration import RiskCalibrator
from orbitguard.calibration.calibration_metrics import evaluate_calibration_suite
from orbitguard.calibration.calibration_report import save_calibration_artifacts
from orbitguard.calibration.reliability import compute_reliability_table
from orbitguard.evaluation.validation import event_level_split

logger = logging.getLogger("orbitguard.calibrate_risk")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for risk calibration."""
    parser = argparse.ArgumentParser(
        description="Calibrate ORBITGUARD AI risk predictions on event-separated data."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="CSV with y_true, y_pred, event_id, and optional y_std / y_true_binary / y_prob.",
    )
    parser.add_argument(
        "--nominal-coverage",
        type=float,
        default=0.90,
        help="Nominal prediction interval coverage (default: 0.90).",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=10,
        help="Number of bins for reliability diagram and ECE.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "calibration",
        help="Directory to write calibration artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run event-separated split conformal calibration and emit reports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)

    if not args.predictions.exists():
        logger.error("Predictions file not found: %s", args.predictions)
        return 1

    df = pd.read_csv(args.predictions)
    for col in ("y_true", "y_pred"):
        if col not in df.columns:
            logger.error("Required column '%s' missing from %s", col, args.predictions)
            return 1

    if "event_id" in df.columns and df["event_id"].nunique() >= 2:
        split = event_level_split(df, event_col="event_id", val_size=0.5, random_state=42)
        cal_idx, eval_idx = split.train_idx, split.val_idx
    else:
        mid = max(1, len(df) // 2)
        cal_idx = np.arange(0, mid)
        eval_idx = np.arange(mid, len(df))

    y_std = df["y_std"].to_numpy() if "y_std" in df.columns else None
    calibrator = RiskCalibrator(method="conformal", nominal_coverage=args.nominal_coverage)
    calibrator.fit(
        df["y_true"].to_numpy()[cal_idx],
        df["y_pred"].to_numpy()[cal_idx],
        y_std=y_std[cal_idx] if y_std is not None else None,
    )

    eval_true = df["y_true"].to_numpy()[eval_idx]
    eval_pred = df["y_pred"].to_numpy()[eval_idx]
    eval_std = y_std[eval_idx] if y_std is not None else None
    lower, upper = calibrator.predict_interval(eval_pred, y_std=eval_std)

    y_true_bin = (
        df["y_true_binary"].to_numpy()[eval_idx]
        if "y_true_binary" in df.columns
        else None
    )
    y_prob = df["y_prob"].to_numpy()[eval_idx] if "y_prob" in df.columns else None

    metrics = evaluate_calibration_suite(
        y_true=eval_true,
        y_pred=eval_pred,
        lower=lower,
        upper=upper,
        nominal_coverage=args.nominal_coverage,
        y_true_binary=y_true_bin,
        y_prob=y_prob,
        n_bins=args.n_bins,
    )

    if y_true_bin is not None and y_prob is not None:
        reliability_df = compute_reliability_table(y_true_bin, y_prob, n_bins=args.n_bins)
    else:
        reliability_df = pd.DataFrame(
            columns=[
                "bin_index",
                "bin_lower",
                "bin_upper",
                "count",
                "mean_predicted_prob",
                "empirical_frequency",
            ]
        )

    interval_report = {
        "nominal_coverage": args.nominal_coverage,
        "empirical_coverage": metrics["interval_coverage"],
        "mean_width": metrics["interval_mean_width"],
        "coverage_gap": metrics["interval_coverage_gap"],
        "num_eval_samples": int(len(eval_idx)),
    }

    save_calibration_artifacts(
        metrics=metrics,
        reliability_df=reliability_df,
        interval_report=interval_report,
        output_dir=args.output_dir,
    )
    logger.info("Risk calibration completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
