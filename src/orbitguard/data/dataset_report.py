"""Dataset summary and profiling report generator for ESA CDM data."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orbitguard.config import resolve_path
from orbitguard.data.feature_analysis import analyze_feature_distributions
from orbitguard.data.validator import ValidationResult, validate_cdm_dataframe

logger = logging.getLogger(__name__)


def generate_dataset_report(
    df: pd.DataFrame,
    validation: ValidationResult | None = None,
) -> dict[str, Any]:
    """Generate a structured summary report for an ESA CDM DataFrame.

    Args:
        df: Input CDM DataFrame.
        validation: Optional pre-computed ValidationResult.

    Returns:
        Dictionary containing shape, event statistics, missingness, and target summary.
    """
    if validation is None:
        validation = validate_cdm_dataframe(df)

    report: dict[str, Any] = {
        "n_rows": validation.n_rows,
        "n_cols": validation.n_cols,
        "n_unique_events": validation.n_unique_events,
        "is_valid": validation.is_valid,
        "n_columns_with_nulls": len(validation.columns_with_nulls),
        "n_columns_with_inf": len(validation.columns_with_inf),
        "errors": validation.errors,
        "warnings": validation.warnings,
    }

    if "event_id" in df.columns and not df.empty:
        cdms_per_event = df.groupby("event_id").size()
        report["cdms_per_event"] = {
            "min": int(cdms_per_event.min()),
            "median": float(cdms_per_event.median()),
            "mean": float(cdms_per_event.mean()),
            "max": int(cdms_per_event.max()),
        }

    if "risk" in df.columns and not df.empty:
        risk_vals = df["risk"].dropna().to_numpy(dtype=float)
        if len(risk_vals) > 0:
            report["risk_summary"] = {
                "min": float(np.min(risk_vals)),
                "median": float(np.median(risk_vals)),
                "mean": float(np.mean(risk_vals)),
                "max": float(np.max(risk_vals)),
                "pct_high_risk_gt_neg5": float(np.mean(risk_vals > -5.0) * 100.0),
            }

    logger.info("Generated dataset report for %d rows.", len(df))
    return report


def save_validation_artifacts(
    df: pd.DataFrame,
    validation: ValidationResult | None = None,
    report: dict[str, Any] | None = None,
    validation_dir: str | Path = "reports/dataset_validation",
    quality_dir: str | Path = "reports/data_quality",
) -> dict[str, Path]:
    """Save validation and data-quality artifacts to disk.

    Generates:
      - validation_report.json (in validation_dir)
      - dataset_overview.json (in validation_dir)
      - missing_values.csv (in quality_dir)
      - duplicate_report.csv (in quality_dir)
      - feature_summary.csv (in quality_dir)
      - event_summary.csv (in quality_dir)
    """
    if validation is None:
        validation = validate_cdm_dataframe(df)
    if report is None:
        report = generate_dataset_report(df, validation=validation)

    val_path = resolve_path(validation_dir)
    qual_path = resolve_path(quality_dir)
    val_path.mkdir(parents=True, exist_ok=True)
    qual_path.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}

    # 1. validation_report.json
    val_report_file = val_path / "validation_report.json"
    val_payload = {
        "is_valid": validation.is_valid,
        "n_rows": validation.n_rows,
        "n_cols": validation.n_cols,
        "n_unique_events": validation.n_unique_events,
        "missing_required_columns": validation.missing_required_columns,
        "columns_with_nulls": validation.columns_with_nulls,
        "columns_with_inf": validation.columns_with_inf,
        "warnings": validation.warnings,
        "errors": validation.errors,
    }
    val_report_file.write_text(json.dumps(val_payload, indent=2), encoding="utf-8")
    outputs["validation_report"] = val_report_file

    # 2. dataset_overview.json
    overview_file = val_path / "dataset_overview.json"
    overview_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    outputs["dataset_overview"] = overview_file

    # 3. missing_values.csv
    n_rows = max(len(df), 1)
    missing_df = pd.DataFrame(
        {
            "column": df.columns.astype(str),
            "missing_count": [int(df[c].isna().sum()) for c in df.columns],
            "missing_pct": [float(df[c].isna().sum() / n_rows * 100.0) for c in df.columns],
        }
    )
    missing_file = qual_path / "missing_values.csv"
    missing_df.to_csv(missing_file, index=False)
    outputs["missing_values"] = missing_file

    # 4. duplicate_report.csv
    exact_dups = int(df.duplicated().sum()) if not df.empty else 0
    subset_cols = [c for c in ("event_id", "time_to_tca") if c in df.columns]
    key_dups = int(df.duplicated(subset=subset_cols).sum()) if subset_cols and not df.empty else 0
    dup_df = pd.DataFrame(
        [
            {"check": "exact_row_duplicates", "count": exact_dups},
            {"check": "event_id_time_to_tca_duplicates", "count": key_dups},
        ]
    )
    dup_file = qual_path / "duplicate_report.csv"
    dup_df.to_csv(dup_file, index=False)
    outputs["duplicate_report"] = dup_file

    # 5. feature_summary.csv
    feature_df = analyze_feature_distributions(df)
    feature_file = qual_path / "feature_summary.csv"
    feature_df.to_csv(feature_file, index=False)
    outputs["feature_summary"] = feature_file

    # 6. event_summary.csv
    if "event_id" in df.columns and not df.empty:
        agg_dict: dict[str, Any] = {"cdm_count": ("event_id", "size")}
        if "time_to_tca" in df.columns:
            agg_dict["min_time_to_tca"] = ("time_to_tca", "min")
            agg_dict["max_time_to_tca"] = ("time_to_tca", "max")
        if "risk" in df.columns:
            agg_dict["max_risk"] = ("risk", "max")
            agg_dict["min_risk"] = ("risk", "min")
        event_df = df.groupby("event_id", as_index=False).agg(**agg_dict)
    else:
        event_df = pd.DataFrame(columns=["event_id", "cdm_count"])
    event_file = qual_path / "event_summary.csv"
    event_df.to_csv(event_file, index=False)
    outputs["event_summary"] = event_file

    logger.info("Saved %d validation/quality artifacts.", len(outputs))
    return outputs
