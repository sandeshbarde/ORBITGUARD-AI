"""CLI script to run the integrated uncertainty-aware prediction pipeline."""

from __future__ import annotations

import argparse
import json
import sys

from orbitguard.config import load_yaml_config, resolve_path
from orbitguard.data.loader import load_cdm_dataset
from orbitguard.data.preprocessing import CDMPipelinePreprocessor, get_predictor_columns
from orbitguard.reliability_pipeline import summarize_reliability_batch
from orbitguard.uncertainty_pipeline import UncertaintyAwarePipeline
from orbitguard.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run ORBITGUARD AI integrated uncertainty-aware prediction pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to CDM CSV/ZIP file (defaults to configs/config.yaml default_dataset).",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=50,
        help="Number of rows to evaluate (default: 50).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/uncertainty_pipeline_output.json",
        help="Path to save JSON predictions and reliability summary.",
    )
    return parser.parse_args()


def main() -> int:
    """Run integrated uncertainty-aware pipeline and save JSON output."""
    cfg = load_yaml_config("configs/config.yaml")
    setup_logging(level=cfg.get("logging", {}).get("level", "INFO"))
    args = parse_args()

    data_path = args.data_path or cfg["paths"]["default_dataset"]
    df = load_cdm_dataset(data_path, nrows=args.nrows)

    predictor_cols = get_predictor_columns(df)
    preprocessor = CDMPipelinePreprocessor(feature_columns=predictor_cols)
    X = preprocessor.fit_transform(df)

    pipeline = UncertaintyAwarePipeline()
    predictions = pipeline.predict(X)
    summary = summarize_reliability_batch(predictions)

    payload = {"summary": summary, "predictions": predictions}
    out_path = resolve_path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
