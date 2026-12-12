"""FastAPI application entrypoint for ORBITGUARD AI."""

from __future__ import annotations

import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.mission_routes import router as mission_api_router
from app.api.model_routes import router as model_api_router
from app.api.performance_routes import router as performance_api_router
from app.api.routes import router as api_router
from app.core.config import settings
from app.database.sqlite import init_db
from app.services.request_metrics import request_metrics
from app.websocket.telemetry import ws_router


class RequestMetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        incoming_id = headers.get(b"x-request-id", b"").decode("ascii", errors="ignore")
        request_id = (
            incoming_id
            if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", incoming_id)
            else uuid.uuid4().hex
        )
        scope.setdefault("state", {})["request_id"] = request_id
        path = str(scope.get("path", "/"))
        record_request = path != "/api/v1/performance"
        request_metrics.begin()
        started = time.perf_counter()
        status_code = 500
        response_bytes = 0

        async def send_with_metrics(message: Message) -> None:
            nonlocal status_code, response_bytes
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                response_headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"x-request-id"
                ]
                response_headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = response_headers
            elif message["type"] == "http.response.body":
                response_bytes += len(message.get("body", b""))
            await send(message)

        try:
            await self.app(scope, receive, send_with_metrics)
        finally:
            route = scope.get("route")
            route_path = getattr(route, "path", path)
            request_metrics.finish(
                route_path,
                status_code,
                (time.perf_counter() - started) * 1000,
                response_bytes,
                record=record_request,
            )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)


@app.get("/")
def get_root() -> dict[str, str]:
    return {
        "message": "ORBITGUARD AI Backend is running.",
        "docs": "/docs",
        "health": f"{settings.api_prefix}/health",
    }


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=r"https://([a-zA-Z0-9-]+\.)?(vercel\.app|onrender\.com)",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=4)
app.add_middleware(RequestMetricsMiddleware)

app.include_router(api_router, prefix=settings.api_prefix)
app.include_router(model_api_router, prefix="/api/v1")
app.include_router(performance_api_router, prefix="/api/v1")
app.include_router(mission_api_router, prefix="/api/v1/mission")
app.include_router(ws_router)
