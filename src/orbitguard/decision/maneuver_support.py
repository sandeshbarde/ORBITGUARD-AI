"""Hypothetical maneuver decision-support module for ORBITGUARD AI.

Compares a no-action baseline against hypothetical maneuver scenarios (e.g.
Scenario A, Scenario B) using the expected-cost objective:

    J(a) = Cc * Pc(a) + Cm(a) + Cmission(a)

where:
- `Cc`: Cost weight of a collision event.
- `Pc(a)`: Predicted probability of collision under action `a`.
- `Cm(a)`: Direct maneuver cost (delta-v / propellant / operations).
- `Cmission(a)`: Mission-impact cost (science downtime, orbit-maintenance impact).

This module is strictly advisory: it displays uncertainty and reliability
indicators, flags insufficient information or out-of-distribution (OOD)
conditions, and NEVER auto-executes maneuvers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ManeuverScenario:
    """Definition of a hypothetical maneuver (or no-action) scenario."""

    name: str
    pc_after: float
    maneuver_cost: float = 0.0
    mission_cost: float = 0.0
    pc_std: Optional[float] = None
    description: str = ""


@dataclass(frozen=True)
class ScenarioEvaluation:
    """Evaluated cost and uncertainty breakdown for a single scenario."""

    name: str
    expected_cost: float
    collision_cost_component: float
    maneuver_cost: float
    mission_cost: float
    pc_after: float
    pc_std: Optional[float] = None
    cost_lower: Optional[float] = None
    cost_upper: Optional[float] = None


@dataclass(frozen=True)
class DecisionSupportResult:
    """Advisory comparison across no-action and hypothetical maneuver scenarios."""

    recommended_scenario: Optional[str]
    advisory_status: str
    insufficient_information: bool
    flags: List[str] = field(default_factory=list)
    reliability: Dict[str, Any] = field(default_factory=dict)
    scenarios: List[ScenarioEvaluation] = field(default_factory=list)
    auto_execute: bool = False  # Strictly advisory; never auto-executes maneuvers.

    def to_dict(self) -> Dict[str, Any]:
        """Serialize decision-support output to a dictionary."""
        return {
            "recommended_scenario": self.recommended_scenario,
            "advisory_status": self.advisory_status,
            "insufficient_information": self.insufficient_information,
            "flags": list(self.flags),
            "reliability": dict(self.reliability),
            "auto_execute": self.auto_execute,
            "scenarios": [
                {
                    "name": s.name,
                    "expected_cost": s.expected_cost,
                    "collision_cost_component": s.collision_cost_component,
                    "maneuver_cost": s.maneuver_cost,
                    "mission_cost": s.mission_cost,
                    "pc_after": s.pc_after,
                    "pc_std": s.pc_std,
                    "cost_lower": s.cost_lower,
                    "cost_upper": s.cost_upper,
                }
                for s in self.scenarios
            ],
        }


def compute_expected_cost(
    pc: float,
    cost_collision: float,
    cost_maneuver: float,
    cost_mission: float,
) -> float:
    """Compute J(a) = Cc * Pc(a) + Cm(a) + Cmission(a)."""
    return float(cost_collision * pc + cost_maneuver + cost_mission)


def evaluate_maneuver_scenarios(
    scenarios: Sequence[ManeuverScenario],
    cost_collision: float = 1e6,
    is_ood: Optional[bool] = None,
    uncertainty_std: Optional[float] = None,
    max_acceptable_std: float = 0.15,
    is_calibrated: Optional[bool] = None,
) -> DecisionSupportResult:
    """Compare no-action vs hypothetical maneuver scenarios A/B.

    Parameters
    ----------
    scenarios:
        Sequence of `ManeuverScenario` objects (typically No-Action, Scenario A,
        Scenario B).
    cost_collision:
        Collision cost weight `Cc`.
    is_ood:
        Whether the conjunction event is flagged as out-of-distribution.
    uncertainty_std:
        Predictive uncertainty (e.g., standard deviation on Pc or risk).
    max_acceptable_std:
        Threshold above which uncertainty is flagged as high.
    is_calibrated:
        Whether the underlying model has demonstrated empirical calibration.
    """
    if not scenarios:
        raise ValueError("At least one scenario must be provided.")
    if cost_collision < 0:
        raise ValueError("cost_collision must be non-negative.")

    flags: List[str] = []
    insufficient_info = False

    if is_ood is None:
        flags.append("OOD status unknown: reliability cannot be fully verified.")
        insufficient_info = True
    elif is_ood:
        flags.append("OOD_DETECTED: conjunction lies outside training distribution.")

    if uncertainty_std is None:
        flags.append("Predictive uncertainty missing: treating point estimate with caution.")
        insufficient_info = True
    elif not np.isfinite(uncertainty_std) or uncertainty_std < 0:
        flags.append("Invalid predictive uncertainty value.")
        insufficient_info = True
    elif uncertainty_std > max_acceptable_std:
        flags.append(
            f"HIGH_UNCERTAINTY: std={uncertainty_std:.4f} exceeds {max_acceptable_std:.4f}."
        )

    if is_calibrated is False:
        flags.append("UNCALIBRATED_MODEL: probabilities are not empirically calibrated.")

    evaluations: List[ScenarioEvaluation] = []
    for sc in scenarios:
        if not np.isfinite(sc.pc_after) or sc.pc_after < 0.0 or sc.pc_after > 1.0:
            flags.append(f"INVALID_PC in scenario '{sc.name}': {sc.pc_after}.")
            insufficient_info = True
            continue
        if sc.maneuver_cost < 0 or sc.mission_cost < 0:
            flags.append(f"NEGATIVE_COST in scenario '{sc.name}'.")
            insufficient_info = True
            continue

        cc_comp = float(cost_collision * sc.pc_after)
        total = compute_expected_cost(
            sc.pc_after, cost_collision, sc.maneuver_cost, sc.mission_cost
        )

        std_to_use = sc.pc_std if sc.pc_std is not None else uncertainty_std
        cost_lower: Optional[float] = None
        cost_upper: Optional[float] = None
        if std_to_use is not None and np.isfinite(std_to_use) and std_to_use >= 0:
            pc_lo = float(np.clip(sc.pc_after - 1.96 * std_to_use, 0.0, 1.0))
            pc_hi = float(np.clip(sc.pc_after + 1.96 * std_to_use, 0.0, 1.0))
            cost_lower = compute_expected_cost(
                pc_lo, cost_collision, sc.maneuver_cost, sc.mission_cost
            )
            cost_upper = compute_expected_cost(
                pc_hi, cost_collision, sc.maneuver_cost, sc.mission_cost
            )

        evaluations.append(
            ScenarioEvaluation(
                name=sc.name,
                expected_cost=total,
                collision_cost_component=cc_comp,
                maneuver_cost=float(sc.maneuver_cost),
                mission_cost=float(sc.mission_cost),
                pc_after=float(sc.pc_after),
                pc_std=std_to_use,
                cost_lower=cost_lower,
                cost_upper=cost_upper,
            )
        )

    recommended: Optional[str] = None
    if evaluations:
        best = min(evaluations, key=lambda item: item.expected_cost)
        recommended = best.name

    if insufficient_info:
        advisory_status = "INSUFFICIENT_INFORMATION_HUMAN_REVIEW_REQUIRED"
    elif is_ood:
        advisory_status = "OOD_CAUTION_HUMAN_REVIEW_REQUIRED"
    else:
        advisory_status = "ADVISORY_READY_HUMAN_APPROVAL_REQUIRED"

    reliability = {
        "is_ood": is_ood,
        "uncertainty_std": uncertainty_std,
        "is_calibrated": is_calibrated,
    }

    return DecisionSupportResult(
        recommended_scenario=recommended,
        advisory_status=advisory_status,
        insufficient_information=insufficient_info,
        flags=flags,
        reliability=reliability,
        scenarios=evaluations,
        auto_execute=False,
    )
