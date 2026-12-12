"""Schemas for model registry and loading endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ModelLoadStatus = Literal["loaded", "not_loaded", "loading", "error"]


class ManagedModelStatus(BaseModel):
    id: str
    name: str
    description: str
    status: ModelLoadStatus
    artifact_path: str
    artifact_exists: bool
    model_version: str | None = None
    last_loaded_utc: str | None = None
    last_load_duration_ms: float | None = None
    last_inference_duration_ms: float | None = None
    inference_count: int = 0
    validation_status: str
    prediction_capability: str
    training_status: str
    training_message: str
    training_run_count: int = 0
    last_training_utc: str | None = None
    validation_strategy: str | None = None
    reason: str | None = None


class ModelManagementStatusResponse(BaseModel):
    status: str
    model_count: int
    loaded_count: int
    models: list[ManagedModelStatus] = Field(default_factory=list)
    message: str | None = None


class ModelActionRequest(BaseModel):
    model_id: str | None = None


class ModelHealthResponse(BaseModel):
    status: str
    backend_status: Literal["online"] = "online"
    registry_status: Literal["available"] = "available"
    model_count: int
    loaded_count: int
    artifact_count: int
    error_count: int
    checked_at_utc: str
