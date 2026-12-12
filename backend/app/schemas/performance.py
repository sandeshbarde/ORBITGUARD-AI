"""Response schema for bounded runtime performance diagnostics."""

from __future__ import annotations

from pydantic import BaseModel


class EndpointPerformance(BaseModel):
    route: str
    request_count: int
    average_duration_ms: float
    max_duration_ms: float
    failure_rate_percent: float
    average_response_bytes: float | None = None


class ModelPerformance(BaseModel):
    id: str
    name: str
    status: str
    last_load_duration_ms: float | None = None
    last_inference_duration_ms: float | None = None
    inference_count: int = 0


class PerformanceResponse(BaseModel):
    generated_at_utc: str
    sample_count: int
    failed_request_count: int
    failure_rate_percent: float | None = None
    average_response_ms: float | None = None
    average_response_bytes: float | None = None
    active_requests: int
    slowest_endpoints: list[EndpointPerformance]
    process_cpu_percent: float | None = None
    process_memory_mb: float | None = None
    database_status: str
    models: list[ModelPerformance]
