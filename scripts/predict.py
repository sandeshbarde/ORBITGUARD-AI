"""CLI script to generate ORBITGUARD AI collision-risk predictions on CDM inputs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logger = logging.getLogger("orbitguard.predict")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for CDM prediction."""
    parser = argparse.ArgumentParser(
        description="Generate collision-risk predictions from valid CDM CSV input."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input CDM CSV file.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Path to saved model artifact or registry directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "predictions_output.json",
        help="Path to write JSON prediction results.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Load predictor and run inference on CDM input rows."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)

    if not args.input.exists():
        logger.error("Input CDM file not found: %s", args.input)
        return 1

    try:
        from orbitguard.models.predictor import CDMPredictor  # type: ignore[attr-defined]
    except ImportError as exc:
        logger.error("CDMPredictor unavailable in orbitguard.models.predictor: %s", exc)
        return 1

    df = pd.read_csv(args.input)
    predictor = CDMPredictor.from_path(args.model_path)

    results: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        results.append(predictor.predict(row.to_dict()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote %d predictions to %s", len(results), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
