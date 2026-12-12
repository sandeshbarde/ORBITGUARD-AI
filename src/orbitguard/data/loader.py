"""Dataset loader for ESA Collision Avoidance Challenge (CDM) CSV/ZIP files."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from orbitguard.config import resolve_path

logger = logging.getLogger(__name__)


def load_cdm_dataset(
    file_path: str | Path = "test_data.csv",
    nrows: int | None = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load an ESA CDM dataset from CSV or ZIP into a pandas DataFrame.

    Args:
        file_path: Path to the CSV or ZIP file (relative to project root or absolute).
        nrows: Optional row limit for memory-constrained inspection.
        **read_csv_kwargs: Additional keyword arguments forwarded to `pd.read_csv`.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the file cannot be parsed or is empty.
    """
    resolved = resolve_path(file_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"ESA CDM dataset not found at '{resolved}'. "
            "Provide a valid CSV/ZIP path; never fabricate ESA data."
        )

    logger.info("Loading CDM dataset from %s (nrows=%s)", resolved, nrows)
    try:
        compression = "zip" if resolved.suffix.lower() == ".zip" else "infer"
        df = pd.read_csv(
            resolved,
            nrows=nrows,
            compression=compression,
            low_memory=False,
            **read_csv_kwargs,
        )
    except Exception as exc:
        raise ValueError(f"Failed to read CDM dataset from {resolved}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Loaded CDM dataset from {resolved} is empty.")

    mem_mb = df.memory_usage(deep=True).sum() / (1024**2)
    logger.info(
        "Loaded %d rows x %d columns (%.2f MB in memory)",
        len(df),
        len(df.columns),
        mem_mb,
    )
    return df
