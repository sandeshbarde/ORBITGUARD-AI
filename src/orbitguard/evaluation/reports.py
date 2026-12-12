"""Structured evaluation report generation for ORBITGUARD AI."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from orbitguard.evaluation.metrics import MetricSummary

logger = logging.getLogger(__name__)


def build_evaluation_report(
    model_name: str,
    metrics: MetricSummary,
    error_analysis: Optional[Dict[str, Any]] = None,
    distribution_shift: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble a structured evaluation report dictionary."""
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "metrics": metrics.to_dict(),
        "error_analysis": error_analysis or {},
        "distribution_shift": distribution_shift or {},
        "metadata": metadata or {},
    }


def save_report_json(report: Dict[str, Any], output_path: Path | str) -> Path:
    """Persist an evaluation report as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    logger.info("Saved evaluation JSON report to %s", path)
    return path


def format_report_markdown(report: Dict[str, Any]) -> str:
    """Render an evaluation report dictionary into a human-readable Markdown string."""
    lines = [
        f"# ORBITGUARD AI Evaluation Report: {report.get('model_name', 'Unknown')}",
        "",
        f"- **Generated (UTC)**: `{report.get('generated_at_utc', 'N/A')}`",
        "",
    ]
    metrics = report.get("metrics", {})
    for section, values in metrics.items():
        if not values:
            continue
        lines.append(f"## {section.capitalize()} Metrics")
        lines.append("| Metric | Value |")
        lines.append("| --- | ---: |")
        for key, val in values.items():
            lines.append(f"| {key} | {val:.6f} |")
        lines.append("")

    shift = report.get("distribution_shift", {})
    if shift:
        lines.append("## Distribution Shift")
        lines.append(f"- In-distribution count: {shift.get('in_distribution_count', 0)}")
        lines.append(f"- Shifted count: {shift.get('shifted_count', 0)}")
        if shift.get("mae_degradation") is not None:
            lines.append(f"- MAE degradation: {shift['mae_degradation']:.6f}")
        if shift.get("rmse_degradation") is not None:
            lines.append(f"- RMSE degradation: {shift['rmse_degradation']:.6f}")
        lines.append("")

    return "\n".join(lines)


def save_report_markdown(report: Dict[str, Any], output_path: Path | str) -> Path:
    """Persist an evaluation report as Markdown."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = format_report_markdown(report)
    path.write_text(content, encoding="utf-8")
    logger.info("Saved evaluation Markdown report to %s", path)
    return path
