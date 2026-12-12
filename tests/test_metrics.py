"""Unit tests for orbitguard.evaluation and orbitguard.decision."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orbitguard.decision.maneuver_support import (
    ManeuverScenario,
    compute_expected_cost,
    evaluate_maneuver_scenarios,
)
from orbitguard.evaluation.metrics import (
    compute_all_metrics,
    compute_brier_score,
    compute_decision_regret,
    compute_ece,
    compute_log_loss,
    compute_mae,
    compute_ood_auroc,
    compute_prediction_interval_metrics,
    compute_r2,
    compute_rmse,
    compute_spearman,
)
from orbitguard.evaluation.validation import event_level_split


def test_regression_and_ranking_metrics() -> None:
    """MAE, RMSE, R^2, and Spearman correlation return expected values."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0])

    assert np.isclose(compute_mae(y_true, y_pred), 0.0)
    assert np.isclose(compute_rmse(y_true, y_pred), 0.0)
    assert np.isclose(compute_r2(y_true, y_pred), 1.0)
    assert np.isclose(compute_spearman(y_true, y_pred), 1.0)


def test_calibration_and_interval_metrics() -> None:
    """ECE, Brier, LogLoss, interval coverage/width, OOD AUROC, and regret."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])

    assert 0.0 <= compute_ece(y_true, y_prob, n_bins=2) <= 1.0
    assert compute_brier_score(y_true, y_prob) < 0.05
    assert compute_log_loss(y_true, y_prob) < 0.3

    interval_res = compute_prediction_interval_metrics(
        y_true=np.array([1.0, 2.0, 3.0]),
        lower=np.array([0.5, 1.5, 2.5]),
        upper=np.array([1.5, 2.5, 3.5]),
    )
    assert np.isclose(interval_res["coverage"], 1.0)
    assert np.isclose(interval_res["mean_width"], 1.0)

    auroc = compute_ood_auroc(
        is_ood=np.array([0, 0, 1, 1]),
        ood_scores=np.array([0.1, 0.2, 0.8, 0.9]),
    )
    assert np.isclose(auroc, 1.0)

    regret_res = compute_decision_regret(
        pc_true=np.array([0.001, 0.05]),
        pc_pred=np.array([0.001, 0.05]),
    )
    assert np.isclose(regret_res["mean_regret"], 0.0)

    summary = compute_all_metrics(y_true=y_true, y_pred=y_prob, y_prob=y_prob)
    assert summary.mae is not None
    assert summary.ece is not None


def test_event_level_split_disjoint() -> None:
    """event_level_split keeps event_id groups strictly disjoint."""
    df = pd.DataFrame(
        {
            "event_id": np.repeat(np.arange(10), 3),
            "risk": np.linspace(-7.0, -4.0, 30),
        }
    )
    split = event_level_split(df, test_size=0.2, val_size=0.2, random_state=42)
    tr_ids = set(df.iloc[split.train_idx]["event_id"])
    va_ids = set(df.iloc[split.val_idx]["event_id"])
    te_ids = set(df.iloc[split.test_idx]["event_id"])

    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)


def test_maneuver_decision_support_never_auto_executes() -> None:
    """Decision support compares scenarios using J(a) and never auto-executes."""
    cost = compute_expected_cost(pc=0.01, cost_collision=1000.0, cost_maneuver=5.0, cost_mission=2.0)
    assert np.isclose(cost, 17.0)

    scenarios = [
        ManeuverScenario(name="No Action", pc_after=0.05, maneuver_cost=0.0, mission_cost=0.0),
        ManeuverScenario(name="Hypothetical Maneuver A", pc_after=0.001, maneuver_cost=5.0, mission_cost=2.0),
    ]
    res = evaluate_maneuver_scenarios(
        scenarios=scenarios,
        cost_collision=1000.0,
        uncertainty_std=0.05,
        is_ood=False,
        is_calibrated=True,
    )
    assert res.auto_execute is False
    assert res.recommended_scenario == "Hypothetical Maneuver A"
    assert res.insufficient_information is False


def test_compare_regression_models_selects_best() -> None:
    """compare_regression_models ranks models and selects the best by RMSE."""
    from orbitguard.evaluation.model_comparison import compare_regression_models

    y_true = np.array([-6.0, -5.0, -4.0, -3.0])
    preds = {
        "dummy": np.array([-4.5, -4.5, -4.5, -4.5]),
        "rf": np.array([-5.9, -5.1, -4.1, -2.9]),
    }
    res = compare_regression_models(y_true, preds, selection_metric="rmse")
    assert res.best_model_name == "rf"
    assert len(res.comparison_table) == 2
