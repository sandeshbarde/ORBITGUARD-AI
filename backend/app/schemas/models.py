"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    dataset_available: bool
    models_available: bool
    database_ok: bool


class DatasetSummaryResponse(BaseModel):
    status: str
    available: bool = False
    dataset_name: str | None = None
    row_count: int = 0
    column_count: int = 0
    unique_events: int = 0
    total_rows: int = 0
    total_events: int = 0
    feature_count: int = 0
    high_risk_count: int = 0
    mean_log_risk: float | None = None
    min_miss_distance_m: float | None = None
    columns: list[str] = Field(default_factory=list)
    missing_summary: dict[str, int] = Field(default_factory=dict)
    risk_distribution: list[dict[str, Any]] = Field(default_factory=list)
    trend_series: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class DatasetValidationResponse(BaseModel):
    status: str
    available: bool = False
    valid: bool = False
    passed: bool = False
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checked_rows: int = 0
    checks: list[dict[str, Any]] = Field(default_factory=list)
    missingness_top: list[dict[str, Any]] = Field(default_factory=list)
    schema_columns: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class EventsListResponse(BaseModel):
    status: str
    page: int
    page_size: int
    total: int
    total_pages: int
    items: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class EventDetailResponse(BaseModel):
    status: str
    event_id: str
    record_count: int = 0
    records: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class PredictRequest(BaseModel):
    event_id: str | None = None
    features: dict[str, float] = Field(default_factory=dict)
    model_name: str | None = None


class PredictResponse(BaseModel):
    status: str
    event_id: str | None = None
    model_name: str | None = None
    predicted_risk: float | None = None
    risk_category: str | None = None
    message: str | None = None


class UncertaintyRequest(BaseModel):
    event_id: str | None = None
    features: dict[str, float] = Field(default_factory=dict)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)


class UncertaintyResponse(BaseModel):
    status: str
    event_id: str | None = None
    mean_prediction: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    aleatoric_std: float | None = None
    epistemic_std: float | None = None
    confidence_level: float = 0.95
    message: str | None = None


class OODDetectRequest(BaseModel):
    event_id: str | None = None
    features: dict[str, float] = Field(default_factory=dict)


class OODDetectResponse(BaseModel):
    status: str
    event_id: str | None = None
    is_ood: bool | None = None
    ood_score: float | None = None
    threshold: float | None = None
    detector_type: str | None = None
    message: str | None = None


class ModelsListResponse(BaseModel):
    status: str
    models: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class ExperimentsListResponse(BaseModel):
    status: str
    experiments: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class OrbitResponse(BaseModel):
    status: str
    event_id: str
    trajectory: list[dict[str, Any]] = Field(default_factory=list)
    geometry: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None


class ScenarioInput(BaseModel):
    name: str
    features: dict[str, float] = Field(default_factory=dict)


class ScenarioCompareRequest(BaseModel):
    scenarios: list[ScenarioInput] | None = Field(default=None, min_length=1, max_length=10)
    model_name: str | None = None
    event_id: str | None = None
    delta_v_mps: float | None = Field(default=None, ge=0)
    lead_time_hours: float | None = Field(default=None, gt=0)
    direction: Literal["prograde", "retrograde", "normal", "radial"] | None = None


class ScenarioCompareResponse(BaseModel):
    status: str
    results: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class ResearchMetricsResponse(BaseModel):
    status: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None
