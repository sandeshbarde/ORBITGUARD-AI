"""Typed contracts for the versioned mission-control API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


MissionDataStatus = Literal["LIVE", "CACHED", "HISTORICAL", "PROPAGATED", "SIMULATED", "UNAVAILABLE"]
OrbitCategory = Literal["LEO", "MEO", "GEO", "OTHER"]


class EarthLayer(BaseModel):
    name: str
    status: MissionDataStatus
    url_template: str
    attribution: str


class EarthResponse(BaseModel):
    coordinate_system: Literal["WGS84"]
    imagery_source: str
    layers: list[EarthLayer]
    attribution: str


class MissionSatellite(BaseModel):
    model_config = ConfigDict(frozen=True)

    norad_id: int = Field(ge=1, le=999999)
    name: str
    category: OrbitCategory
    period_minutes: float = Field(gt=0)
    epoch_utc: datetime
    line1: str = Field(min_length=69, max_length=69)
    line2: str = Field(min_length=69, max_length=69)


class TemeState(BaseModel):
    coordinate_frame: Literal["TEME"]
    position_km: tuple[float, float, float]
    velocity_km_s: tuple[float, float, float]
    propagated_at_utc: datetime
    data_status: Literal["PROPAGATED"]
    tle_age_hours: float


class MissionSatelliteState(MissionSatellite):
    source_status: Literal["LIVE", "CACHED"]
    source_fetched_at_utc: datetime
    state: TemeState | None = None
    propagation_error: str | None = None


class SatelliteListResponse(BaseModel):
    source: str
    source_status: Literal["LIVE", "CACHED"]
    source_fetched_at_utc: datetime
    propagated_at_utc: datetime
    total_available: int = Field(ge=0)
    returned: int = Field(ge=0)
    invalid_tle_count: int = Field(ge=0)
    message: str | None = None
    satellites: list[MissionSatelliteState]


class OrbitSample(BaseModel):
    time_utc: datetime
    position_km: tuple[float, float, float]
    velocity_km_s: tuple[float, float, float]
    coordinate_frame: Literal["TEME"] = "TEME"
    data_status: Literal["PROPAGATED"] = "PROPAGATED"


class OrbitResponse(BaseModel):
    norad_id: int
    object_name: str
    source_status: Literal["LIVE", "CACHED"]
    source_fetched_at_utc: datetime
    trajectory: list[OrbitSample]


class MissionConjunction(BaseModel):
    event_id: str
    time_to_tca_days: float | None = None
    miss_distance_m: float | None = None
    relative_speed_m_s: float | None = None
    dataset_risk_score: float | None = None
    relative_position_r_m: float | None = None
    relative_position_t_m: float | None = None
    relative_position_n_m: float | None = None
    relative_velocity_r_m_s: float | None = None
    relative_velocity_t_m_s: float | None = None
    relative_velocity_n_m_s: float | None = None


class ConjunctionListResponse(BaseModel):
    source: str
    data_status: Literal["HISTORICAL", "UNAVAILABLE"]
    meaning: str
    absolute_tca_available: bool
    object_norad_ids_available: bool
    total: int
    events: list[MissionConjunction]
    message: str | None = None


class TimelineResponse(BaseModel):
    current_time_utc: datetime
    time_scale: float = 1.0
    available_speeds: list[Literal[1, 10, 60, 100]]
    propagation_method: str
    source_status: Literal["LIVE", "CACHED", "UNAVAILABLE"]


class DataSource(BaseModel):
    name: str
    status: MissionDataStatus
    description: str
    fetched_at_utc: datetime | None = None


class DataSourcesResponse(BaseModel):
    sources: list[DataSource]
