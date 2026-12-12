"""Decision-support subpackage for ORBITGUARD AI."""

from orbitguard.decision.maneuver_support import (
    DecisionSupportResult,
    ManeuverScenario,
    ScenarioEvaluation,
    compute_expected_cost,
    evaluate_maneuver_scenarios,
)

__all__ = [
    "DecisionSupportResult",
    "ManeuverScenario",
    "ScenarioEvaluation",
    "compute_expected_cost",
    "evaluate_maneuver_scenarios",
]
