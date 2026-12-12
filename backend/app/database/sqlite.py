"""SQLite persistence for predictions, scenario comparisons, and telemetry logs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.config import get_project_root, settings


def _resolve_db_path() -> Path:
    db_path = Path(settings.sqlite_db_path)
    if not db_path.is_absolute():
        db_path = get_project_root() / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


_DB_INITIALIZED = False


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory enabled."""
    global _DB_INITIALIZED
    conn = sqlite3.connect(_resolve_db_path(), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        if not _DB_INITIALIZED:
            _create_tables(conn)
            _DB_INITIALIZED = True
        yield conn
        conn.commit()
    finally:
        conn.close()


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            event_id TEXT,
            model_name TEXT,
            status TEXT NOT NULL,
            predicted_risk REAL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scenario_comparisons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            scenario_count INTEGER NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )


def init_db() -> None:
    """Initialize SQLite tables if they do not exist."""
    with get_connection() as conn:
        _create_tables(conn)


def log_prediction(
    event_id: str | None,
    model_name: str | None,
    status: str,
    predicted_risk: float | None,
    payload: dict[str, Any],
) -> None:
    """Persist a prediction request/result record."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (created_at, event_id, model_name, status, predicted_risk, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                event_id,
                model_name,
                status,
                predicted_risk,
                json.dumps(payload),
            ),
        )


def log_scenario_comparison(scenario_count: int, payload: dict[str, Any]) -> None:
    """Persist a scenario comparison record."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO scenario_comparisons (created_at, scenario_count, payload_json)
            VALUES (?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                scenario_count,
                json.dumps(payload),
            ),
        )
