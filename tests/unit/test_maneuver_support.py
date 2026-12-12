"""Unit tests for orbitguard.decision.maneuver_support."""

from __future__ import annotations

from orbitguard.decision.maneuver_support import ManeuverScenario, evaluate_maneuver_scenarios


def test_evaluate_maneuver_scenarios_advisory() -> None:
    scenarios = [
        ManeuverScenario(name="No Action", pc_after=1e-3, maneuver_cost=0.0, mission_cost=0.0),
        ManeuverScenario(name="Small Burn", pc_after=1e-6, maneuver_cost=5.0, mission_cost=2.0),
    ]
    result = evaluate_maneuver_scenarios(
        scenarios=scenarios,
        cost_collision=1e5,
        is_ood=False,
    )
    assert result.recommended_scenario == "Small Burn"
    assert len(result.scenarios) == 2
    assert result.auto_execute is False
