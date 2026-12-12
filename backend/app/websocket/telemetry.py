"""WebSocket /ws/telemetry endpoint."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.mission_service import mission_service
from app.services.orbitguard_service import orbitguard_service

ws_router = APIRouter()


@ws_router.websocket("/ws/telemetry")
async def telemetry_stream(websocket: WebSocket) -> None:
    """Stream real system & dataset telemetry status without fabricating live data."""
    await websocket.accept()
    try:
        while True:
            health = orbitguard_service.health()
            payload = {
                "timestamp": datetime.now(UTC).isoformat(),
                "status": health["status"],
                "dataset_available": health["dataset_available"],
                "models_available": health["models_available"],
                "database_ok": health["database_ok"],
            }
            await websocket.send_json(payload)
            await asyncio.sleep(2.0)
    except WebSocketDisconnect:
        return


@ws_router.websocket("/api/v1/mission/live")
async def mission_live_stream(websocket: WebSocket) -> None:
    """Stream UTC and source freshness without claiming the feed is a live measurement."""
    await websocket.accept()
    try:
        while True:
            source_status, source_fetched_at = mission_service.source_status()
            await websocket.send_json(
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "satellite_source_status": source_status,
                    "satellite_source_fetched_at_utc": (
                        source_fetched_at.isoformat() if source_fetched_at else None
                    ),
                    "dataset_available": orbitguard_service.health()["dataset_available"],
                }
            )
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            except TimeoutError:
                continue
            except WebSocketDisconnect:
                return
            try:
                heartbeat = json.loads(message)
            except json.JSONDecodeError:
                continue
            if isinstance(heartbeat, dict) and heartbeat.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        return
