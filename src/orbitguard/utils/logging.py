"""Structured logging configuration for ORBITGUARD AI."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from orbitguard.config import resolve_path


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
) -> logging.Logger:
    """Configure root logger with console and optional file handlers.

    Args:
        level: Logging level name (e.g., 'INFO', 'DEBUG', 'WARNING').
        log_file: Optional path to log file (relative to project root or absolute).
        log_format: Format string for log records.

    Returns:
        Configured root logger.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear existing handlers to avoid duplicate logs on repeated calls
    if root_logger.handlers:
        root_logger.handlers.clear()

    formatter = logging.Formatter(log_format)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    if log_file is not None:
        resolved_log = resolve_path(log_file)
        resolved_log.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(resolved_log, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger
