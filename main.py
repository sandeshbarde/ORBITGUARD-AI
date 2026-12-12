"""Unified CLI entrypoint for ORBITGUARD AI."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from orbitguard.decision.maneuver_support import (
    ManeuverScenario,
    evaluate_maneuver_scenarios,
)

logger = logging.getLogger("orbitguard.main")


def _run_script(script_rel_path: str, extra_args: Sequence[str]) -> int:
    """Execute a project script with the current Python interpreter."""
    script_path = PROJECT_ROOT / script_rel_path
    if not script_path.exists():
        logger.error("Script not found: %s", script_path)
        return 1
    cmd = [sys.executable, str(script_path), *extra_args]
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def _run_decision_demo() -> int:
    """Run a deterministic hypothetical maneuver decision-support demonstration."""
    scenarios = [
        ManeuverScenario(
            name="No-Action",
            pc_after=1.5e-3,
            maneuver_cost=0.0,
            mission_cost=0.0,
            description="Maintain current trajectory.",
        ),
        ManeuverScenario(
            name="Scenario-A (Small Delta-V)",
            pc_after=1.0e-5,
            maneuver_cost=400.0,
            mission_cost=150.0,
            description="Low-propellant radial burn.",
        ),
        ManeuverScenario(
            name="Scenario-B (Large Delta-V)",
            pc_after=1.0e-7,
            maneuver_cost=1200.0,
            mission_cost=600.0,
            description="Conservative high-clearance burn.",
        ),
    ]
    result = evaluate_maneuver_scenarios(
        scenarios=scenarios,
        cost_collision=1e6,
        is_ood=False,
        uncertainty_std=2.0e-4,
        is_calibrated=True,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ORBITGUARD AI CLI parser."""
    parser = argparse.ArgumentParser(
        prog="orbitguard",
        description="ORBITGUARD AI: Spacecraft Collision Risk & Decision Support CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("validate", "train", "evaluate", "dashboard"):
        sub = subparsers.add_parser(cmd_name, help=f"Run {cmd_name} workflow.")
        sub.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to script.")

    subparsers.add_parser(
        "decision-demo",
        help="Run hypothetical maneuver decision-support advisory demo.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Dispatch ORBITGUARD AI CLI commands."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    parsed = parser.parse_args(argv)

    script_map = {
        "validate": "scripts/validate_dataset.py",
        "train": "scripts/train.py",
        "evaluate": "scripts/evaluate.py",
        "dashboard": "scripts/run_dashboard.py",
    }

    if parsed.command == "decision-demo":
        return _run_decision_demo()
    if parsed.command in script_map:
        return _run_script(script_map[parsed.command], parsed.args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
