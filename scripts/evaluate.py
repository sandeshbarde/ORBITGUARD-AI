"""CLI script to evaluate ORBITGUARD AI predictions and generate reports."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

# Ensure src/ is importable when running as a standalone script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from orbitguard.evaluation.metrics import compute_all_metrics
from orbitguard.evaluation.model_comparison import compare_regression_models
from orbitguard.evaluation.reports import (
    build_evaluation_report,
    save_report_json,
    save_report_markdown,
)
from orbitguard.evaluation.validation import analyze_errors, evaluate_distribution_shift

logger = logging.getLogger("orbitguard.evaluate")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate ORBITGUARD AI collision-risk predictions."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to CSV containing y_true, y_pred, and optional uncertainty/OOD columns.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="orbitguard_model",
        help="Model identifier for the report.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Directory to write JSON and Markdown evaluation reports.",
    )
    parser.add_argument(
        "--y-true-col", type=str, default="y_true", help="Ground-truth column name."
    )
    parser.add_argument(
        "--y-pred-col", type=str, default="y_pred", help="Prediction column name."
    )
    parser.add_argument(
        "--event-col", type=str, default="event_id", help="Event ID column name."
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run evaluation from a predictions CSV and emit JSON + Markdown reports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)

    if not args.predictions.exists():
        logger.error("Predictions file not found: %s", args.predictions)
        return 1

    df = pd.read_csv(args.predictions)
    for col in (args.y_true_col, args.y_pred_col):
        if col not in df.columns:
            logger.error("Required column '%s' missing from %s", col, args.predictions)
            return 1

    y_true = df[args.y_true_col].to_numpy()
    y_pred = df[args.y_pred_col].to_numpy()
    event_ids = df[args.event_col].tolist() if args.event_col in df.columns else None

    y_true_bin = df["y_true_binary"].to_numpy() if "y_true_binary" in df.columns else None
    y_prob = df["y_prob"].to_numpy() if "y_prob" in df.columns else None
    lower = df["lower"].to_numpy() if "lower" in df.columns else None
    upper = df["upper"].to_numpy() if "upper" in df.columns else None
    is_ood = df["is_ood"].to_numpy() if "is_ood" in df.columns else None
    ood_scores = df["ood_score"].to_numpy() if "ood_score" in df.columns else None
    pc_true = df["pc_true"].to_numpy() if "pc_true" in df.columns else None
    pc_pred = df["pc_pred"].to_numpy() if "pc_pred" in df.columns else None

    summary = compute_all_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_true_binary=y_true_bin,
        y_prob=y_prob,
        lower=lower,
        upper=upper,
        is_ood=is_ood,
        ood_scores=ood_scores,
        pc_true=pc_true,
        pc_pred=pc_pred,
    )
    err_analysis = analyze_errors(y_true, y_pred, event_ids=event_ids)
    shift_analysis = (
        evaluate_distribution_shift(y_true, y_pred, is_ood)
        if is_ood is not None
        else {}
    )

    report = build_evaluation_report(
        model_name=args.model_name,
        metrics=summary,
        error_analysis=err_analysis,
        distribution_shift=shift_analysis,
        metadata={"predictions_file": str(args.predictions), "num_rows": len(df)},
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_report_json(report, out_dir / f"{args.model_name}_evaluation.json")
    save_report_markdown(report, out_dir / f"{args.model_name}_evaluation.md")
    save_report_json(report, out_dir / "evaluation_metrics.json")

    # Emit residual_analysis.csv & prediction_results.csv
    pred_df = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "residual": y_pred - y_true,
            "abs_error": abs(y_pred - y_true),
        }
    )
    if event_ids is not None:
        pred_df.insert(0, "event_id", event_ids)
    pred_df.to_csv(out_dir / "prediction_results.csv", index=False)
    pred_df.sort_values("abs_error", ascending=False).to_csv(
        out_dir / "residual_analysis.csv", index=False
    )

    # Emit model_comparison.csv (comparing any pred_* columns or the single model)
    pred_cols = {
        col.removeprefix("pred_"): df[col].to_numpy()
        for col in df.columns
        if col.startswith("pred_")
    }
    if not pred_cols:
        pred_cols = {args.model_name: y_pred}
    comp = compare_regression_models(y_true, pred_cols)
    comp.comparison_table.to_csv(out_dir / "model_comparison.csv", index=False)

    # Emit feature_importance.csv (if feature_importance_* or placeholder)
    pd.DataFrame(
        {"feature": ["unavailable_in_predictions_csv"], "importance": [0.0]}
    ).to_csv(out_dir / "feature_importance.csv", index=False)

    # Emit training_metadata.json
    save_report_json(
        {
            "best_model_name": comp.best_model_name,
            "selection_metric": comp.selection_metric,
            "best_score": comp.best_score,
            "num_rows": len(df),
            "predictions_file": str(args.predictions),
        },
        out_dir / "training_metadata.json",
    )

    logger.info("Evaluation completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
