"""Versioned mission-control API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.integrations.celestrak_client import CelestrakFeedError
from app.schemas.mission import (
    ConjunctionListResponse,
    DataSourcesResponse,
    EarthResponse,
    MissionSatelliteState,
    OrbitResponse,
    SatelliteListResponse,
    TimelineResponse,
)
from app.services.mission_service import mission_service
from app.services.orbitguard_service import orbitguard_service

router = APIRouter()


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _raise_feed_error(exc: CelestrakFeedError) -> None:
    raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/earth", response_model=EarthResponse)
def get_mission_earth() -> dict:
    return {
        "coordinate_system": "WGS84",
        "imagery_source": "NASA Global Imagery Browse Services (GIBS)",
        "layers": [
            {
                "name": "Blue Marble Next Generation",
                "status": "HISTORICAL",
                "url_template": (
                    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
                    "BlueMarble_NextGeneration/default/GoogleMapsCompatible_Level8/"
                    "{z}/{y}/{x}.jpeg"
                ),
                "attribution": "NASA Earth Observatory / NASA GIBS",
            },
            {
                "name": "VIIRS Black Marble 2012",
                "status": "HISTORICAL",
                "url_template": (
                    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
                    "VIIRS_CityLights_2012/default/GoogleMapsCompatible_Level8/"
                    "{z}/{y}/{x}.jpeg"
                ),
                "attribution": "NASA/NOAA VIIRS / NASA GIBS",
            },
        ],
        "attribution": "Imagery: NASA Earth Observatory and NASA GIBS; city lights: NASA/NOAA VIIRS.",
    }


@router.get("/satellites", response_model=SatelliteListResponse)
def get_mission_satellites(
    category: Literal["LEO", "MEO", "GEO", "OTHER"] | None = Query(default=None),
    search: str | None = Query(default=None, max_length=80),
    limit: int = Query(default=150, ge=1, le=300),
    at_utc: datetime | None = Query(default=None),
) -> dict:
    try:
        return mission_service.get_satellites(
            category=category,
            search=search,
            limit=limit,
            at_utc=at_utc or _now_utc(),
        )
    except CelestrakFeedError as exc:
        _raise_feed_error(exc)


@router.get("/satellites/{norad_id}", response_model=MissionSatelliteState)
def get_mission_satellite(
    norad_id: int,
    at_utc: datetime | None = Query(default=None),
) -> dict:
    if norad_id < 1 or norad_id > 999999:
        raise HTTPException(status_code=422, detail="norad_id must be between 1 and 999999.")
    try:
        satellite = mission_service.get_satellite(norad_id, at_utc or _now_utc())
    except CelestrakFeedError as exc:
        _raise_feed_error(exc)
    if satellite is None:
        raise HTTPException(status_code=404, detail=f"NORAD catalog ID {norad_id} was not found.")
    return satellite


@router.get("/orbits", response_model=OrbitResponse)
def get_mission_orbit(
    norad_id: int = Query(ge=1, le=999999),
    start_utc: datetime | None = Query(default=None),
    duration_minutes: int = Query(default=96, ge=1, le=360),
    sample_count: int = Query(default=48, ge=2, le=180),
) -> dict:
    try:
        orbit = mission_service.get_orbit(
            norad_id,
            start_utc=start_utc or _now_utc(),
            duration_minutes=duration_minutes,
            sample_count=sample_count,
        )
    except CelestrakFeedError as exc:
        _raise_feed_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if orbit is None:
        raise HTTPException(status_code=404, detail=f"NORAD catalog ID {norad_id} was not found.")
    return orbit


@router.get("/conjunctions", response_model=ConjunctionListResponse)
def get_mission_conjunctions(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
) -> dict:
    result = orbitguard_service.list_events(page=page, page_size=page_size)
    events = []
    for record in result.get("items", []):
        events.append(
            {
                "event_id": str(record.get("event_id", "")),
                "time_to_tca_days": record.get("time_to_tca"),
                "miss_distance_m": record.get("miss_distance"),
                "relative_speed_m_s": record.get("relative_speed"),
                "dataset_risk_score": record.get("risk"),
                "relative_position_r_m": record.get("relative_position_r"),
                "relative_position_t_m": record.get("relative_position_t"),
                "relative_position_n_m": record.get("relative_position_n"),
                "relative_velocity_r_m_s": record.get("relative_velocity_r"),
                "relative_velocity_t_m_s": record.get("relative_velocity_t"),
                "relative_velocity_n_m_s": record.get("relative_velocity_n"),
            }
        )
    available = result.get("status") == "ok"
    return {
        "source": "ORBITGUARD historical ESA conjunction research dataset",
        "data_status": "HISTORICAL" if available else "UNAVAILABLE",
        "meaning": (
            "Research/training records only. time_to_tca is relative in days; this dataset does not "
            "provide absolute UTC TCA or NORAD object IDs. dataset_risk_score is not a physical "
            "collision probability."
        ),
        "absolute_tca_available": False,
        "object_norad_ids_available": False,
        "total": result.get("total", 0),
        "events": events,
        "message": result.get("message"),
    }


@router.get("/timeline", response_model=TimelineResponse)
def get_mission_timeline() -> dict:
    status, _ = mission_service.source_status()
    return {
        "current_time_utc": _now_utc(),
        "available_speeds": [1, 10, 60, 100],
        "propagation_method": "SGP4 from CelesTrak GP/TLE; TEME coordinates; UTC input.",
        "source_status": status,
    }


@router.get("/data-sources", response_model=DataSourcesResponse)
def get_mission_data_sources() -> dict:
    return {"sources": mission_service.data_sources()}
