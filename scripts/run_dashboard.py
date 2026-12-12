"""Launcher script for the ORBITGUARD AI Streamlit dashboard."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("orbitguard.run_dashboard")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for launching the Streamlit dashboard."""
    parser = argparse.ArgumentParser(
        description="Launch the ORBITGUARD AI Collision Avoidance Dashboard."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port to bind the Streamlit server (default: 8501).",
    )
    parser.add_argument(
        "--address",
        type=str,
        default="localhost",
        help="Host address to bind (default: localhost).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Streamlit in headless mode without opening a browser.",
    )
    return parser.parse_args()


def main() -> int:
    """Launch Streamlit pointing at dashboard/app.py."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    app_path = project_root / "dashboard" / "app.py"

    if not app_path.exists():
        logger.error("Dashboard entrypoint not found at %s", app_path)
        return 1

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.address",
        args.address,
    ]
    if args.headless:
        cmd.extend(["--server.headless", "true"])

    logger.info("Starting ORBITGUARD AI dashboard: %s", " ".join(cmd))
    try:
        completed = subprocess.run(cmd, cwd=str(project_root), check=False)
        return completed.returncode
    except KeyboardInterrupt:
        logger.info("Dashboard stopped by user.")
        return 0
    except Exception as exc:
        logger.exception("Failed to launch dashboard: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
