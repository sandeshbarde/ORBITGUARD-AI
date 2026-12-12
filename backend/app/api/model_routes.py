"""Model management API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.model_management import (
    ModelActionRequest,
    ModelHealthResponse,
    ModelManagementStatusResponse,
)
from app.services.model_manager import model_manager

router = APIRouter(prefix="/models", tags=["model-management"])


@router.get("/status", response_model=ModelManagementStatusResponse)
def get_model_status() -> dict:
    return model_manager.status()


@router.post("/load", response_model=ModelManagementStatusResponse)
def load_models(request: ModelActionRequest | None = None) -> dict:
    try:
        return model_manager.load(request.model_id if request else None)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/reload", response_model=ModelManagementStatusResponse)
def reload_models(request: ModelActionRequest | None = None) -> dict:
    try:
        return model_manager.load(request.model_id if request else None, reload=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/health", response_model=ModelHealthResponse)
def get_model_health() -> dict:
    return model_manager.health()
