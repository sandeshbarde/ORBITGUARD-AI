"""Local operational performance diagnostics."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter

from app.database.sqlite import get_connection
from app.schemas.performance import PerformanceResponse
from app.services.model_manager import model_manager
from app.services.request_metrics import request_metrics

router = APIRouter(tags=["performance"])


@router.get("/performance", response_model=PerformanceResponse)
def get_performance() -> dict:
    database_status = "available"
    try:
        with get_connection() as connection:
            connection.execute("SELECT 1")
    except (OSError, sqlite3.Error):
        database_status = "unavailable"

    return {
        **request_metrics.snapshot(),
        "database_status": database_status,
        "models": model_manager.performance_metrics(),
    }
