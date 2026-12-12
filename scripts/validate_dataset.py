"""CLI script to validate an ESA CDM dataset and save validation/quality reports."""

from __future__ import annotations

import argparse
import json
import sys

from orbitguard.config import load_yaml_config, resolve_path
from orbitguard.data.dataset_report import (
    generate_dataset_report,
    save_validation_artifacts,
)
from orbitguard.data.loader import load_cdm_dataset
from orbitguard.data.validator import validate_cdm_dataframe
from orbitguard.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate an ESA Collision Avoidance Challenge CDM dataset."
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
        default=None,
        help="Optional number of rows to load for quick validation.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save the validation report as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    """Run dataset validation, save artifacts, and return exit code (0 if valid, 1 otherwise)."""
    cfg = load_yaml_config("configs/config.yaml")
    log_cfg = cfg.get("logging", {})
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_format=log_cfg.get(
            "format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        ),
    )

    args = parse_args()
    data_path = args.data_path or cfg["paths"]["default_dataset"]

    df = load_cdm_dataset(data_path, nrows=args.nrows)
    validation = validate_cdm_dataframe(df)
    report = generate_dataset_report(df, validation=validation)

    save_validation_artifacts(df, validation=validation, report=report)
    print(json.dumps(report, indent=2))

    if args.output_json:
        out_path = resolve_path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0 if validation.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
