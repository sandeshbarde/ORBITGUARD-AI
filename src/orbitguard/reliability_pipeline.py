"""Reliability assessment and human-review gating for ORBITGUARD AI."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def assess_prediction_reliability(
    prediction_record: dict[str, Any],
    max_epistemic_std: float = 1.0,
) -> dict[str, Any]:
    """Assess whether a single CDM prediction is reliable or requires human review.

    Never presents an OOD score as a calibrated probability of error.

    Args:
        prediction_record: Per-CDM dictionary from `UncertaintyAwarePipeline`.
        max_epistemic_std: Threshold above which epistemic uncertainty triggers review.

    Returns:
        Updated dictionary with `reliability_status` and `requires_human_review`.
    """
    record = dict(prediction_record)
    ood_status = record.get("ood_status", "not_evaluated")
    cal_status = record.get("calibration_status", "not_evaluated")
    epistemic = record.get("epistemic_uncertainty")
    pred = record.get("predicted_log_risk")

    if pred is None:
        record["reliability_status"] = "unknown"
        record["requires_human_review"] = True
        return record

    if ood_status in {"HIGH_OOD", "POSSIBLE_OOD"}:
        record["reliability_status"] = "unreliable_ood"
        record["requires_human_review"] = True
        return record

    if epistemic is not None and float(epistemic) > max_epistemic_std:
        record["reliability_status"] = "high_epistemic_uncertainty"
        record["requires_human_review"] = True
        return record

    if cal_status == "calibrated" and ood_status == "IN_DISTRIBUTION":
        record["reliability_status"] = "reliable"
        record["requires_human_review"] = False
        return record

    record["reliability_status"] = "provisional"
    record["requires_human_review"] = True
    return record


def summarize_reliability_batch(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize reliability and human-review counts across a batch of CDM predictions."""
    total = len(records)
    if total == 0:
        return {"total": 0, "requires_human_review": 0, "status_counts": {}}

    status_counts: dict[str, int] = {}
    review_count = 0
    for rec in records:
        status = str(rec.get("reliability_status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
        if rec.get("requires_human_review", True):
            review_count += 1

    return {
        "total": total,
        "requires_human_review": review_count,
        "pct_requires_human_review": float(review_count / total * 100.0),
        "status_counts": status_counts,
    }
