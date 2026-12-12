"""Calibration report and plot generation under reports/calibration/."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def save_calibration_artifacts(
    metrics: Dict[str, Any],
    reliability_df: pd.DataFrame,
    interval_report: Dict[str, Any],
    output_dir: Path | str = "reports/calibration",
) -> Dict[str, Path]:
    """Save all required calibration artifacts to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_path = out / "calibration_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    summary_rows = [
        {"metric": k, "value": v}
        for k, v in metrics.items()
        if isinstance(v, (int, float))
    ]
    summary_path = out / "calibration_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    rel_path = out / "reliability_data.csv"
    reliability_df.to_csv(rel_path, index=False)

    interval_path = out / "prediction_interval_report.json"
    interval_path.write_text(
        json.dumps(interval_report, indent=2, default=str), encoding="utf-8"
    )

    curve_path = out / "calibration_curve.png"
    _plot_calibration_curve(reliability_df, curve_path)

    logger.info("Saved calibration artifacts to %s", out)
    return {
        "calibration_metrics": metrics_path,
        "calibration_summary": summary_path,
        "reliability_data": rel_path,
        "prediction_interval_report": interval_path,
        "calibration_curve": curve_path,
    }


def _plot_calibration_curve(reliability_df: pd.DataFrame, output_path: Path) -> None:
    """Plot reliability diagram and save as PNG."""
    valid = reliability_df.dropna(subset=["mean_predicted_prob", "empirical_frequency"])
    fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal Calibration")
    if not valid.empty:
        ax.plot(
            valid["mean_predicted_prob"],
            valid["empirical_frequency"],
            marker="o",
            linewidth=2,
            label="Model",
        )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Frequency")
    ax.set_title("ORBITGUARD AI Reliability Diagram")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
