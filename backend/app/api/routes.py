"""REST API routes for ORBITGUARD AI."""

from __future__ import annotations

import json
from datetime import date
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.integrations.celestrak_client import CelestrakFeedError, fetch_iss_gp
from app.integrations.gfz_client import GfzFeedError, fetch_kp_data
from app.integrations.nasa_ssc_client import NasaSSCFeedError, fetch_observatories
from app.integrations.noaa_client import NoaaFeedError, fetch_planetary_k_index
from app.integrations.spacetrack_client import (
    SpaceTrackCredentialsError,
    SpaceTrackFeedError,
    fetch_boxscore,
    fetch_satellite_catalogue,
)
from app.schemas.models import (
    DatasetSummaryResponse,
    DatasetValidationResponse,
    EventDetailResponse,
    EventsListResponse,
    ExperimentsListResponse,
    HealthResponse,
    ModelsListResponse,
    OODDetectRequest,
    OODDetectResponse,
    OrbitResponse,
    PredictRequest,
    PredictResponse,
    ResearchMetricsResponse,
    ScenarioCompareRequest,
    ScenarioCompareResponse,
    UncertaintyRequest,
    UncertaintyResponse,
)
from app.services.orbitguard_service import orbitguard_service

router = APIRouter()


@router.get("/integrations/nasa-ssc/observatories")
def get_nasa_ssc_observatories() -> dict:
    try:
        data = fetch_observatories()
    except NasaSSCFeedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"status": "available", "source": "NASA SSCWeb", "data": data}


@router.get("/integrations/noaa/planetary-k-index")
def get_noaa_planetary_k_index() -> dict:
    try:
        records = fetch_planetary_k_index()
    except NoaaFeedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "status": "available",
        "source": "NOAA SWPC planetary K-index",
        "records": records,
    }


@router.get("/integrations/gfz/kpdata")
def get_gfz_kp_data(
    startdate: date = Query(default=date(2010, 1, 1)),
    enddate: date | None = Query(default=None),
    format: Literal["kp1", "kp2"] = Query(default="kp1"),
) -> dict:
    resolved_enddate = enddate or date.today()
    if startdate > resolved_enddate:
        raise HTTPException(status_code=400, detail="startdate must not be after enddate.")
    try:
        data = fetch_kp_data(startdate, resolved_enddate, format)
    except GfzFeedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "status": "available",
        "source": "GFZ Potsdam Kp index",
        "format": format,
        "startdate": startdate.isoformat(),
        "enddate": resolved_enddate.isoformat(),
        "record_count": sum(bool(line.strip()) for line in data.splitlines()),
        "data": data,
    }


@router.get("/integrations/celestrak/iss/gp")
def get_iss_gp() -> dict:
    try:
        records = fetch_iss_gp()
    except CelestrakFeedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "status": "available",
        "source": "CelesTrak GP",
        "norad_cat_id": 25544,
        "records": records,
    }


@router.get("/integrations/space-track/satcat")
def get_space_track_satcat() -> dict:
    try:
        catalogue = fetch_satellite_catalogue()
    except SpaceTrackCredentialsError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SpaceTrackFeedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    records = json.loads(catalogue.to_json(orient="records", date_format="iso"))
    return {
        "status": "available",
        "source": "Space-Track SATCAT",
        "count": len(records),
        "records": records,
    }


@router.get("/integrations/space-track/boxscore")
def get_space_track_boxscore() -> dict:
    try:
        data = fetch_boxscore()
    except SpaceTrackCredentialsError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SpaceTrackFeedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "status": "available",
        "source": "Space-Track boxscore",
        "data": data,
    }


@router.get("/health", response_model=HealthResponse)
def get_health() -> dict:
    return orbitguard_service.health()


@router.get("/dataset/summary", response_model=DatasetSummaryResponse)
def get_dataset_summary() -> dict:
    return orbitguard_service.dataset_summary()


@router.get("/dataset/validation", response_model=DatasetValidationResponse)
def get_dataset_validation() -> dict:
    return orbitguard_service.dataset_validation()


@router.get("/events", response_model=EventsListResponse)
def get_events(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    search: str | None = Query(default=None),
    sort_by: str | None = Query(default=None),
    sort_order: str = Query(default="asc", pattern="^(asc|desc)$"),
    mission_id: str | None = Query(default=None),
    min_risk: float | None = Query(default=None),
    max_risk: float | None = Query(default=None),
) -> dict:
    return orbitguard_service.list_events(
        page=page,
        page_size=page_size,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        mission_id=mission_id,
        min_risk=min_risk,
        max_risk=max_risk,
    )


@router.get("/events/{event_id}", response_model=EventDetailResponse)
def get_event_detail(event_id: str) -> dict:
    return orbitguard_service.get_event(event_id)


@router.post("/predict", response_model=PredictResponse)
def post_predict(req: PredictRequest) -> dict:
    return orbitguard_service.predict(req.event_id, req.features, req.model_name)


@router.post("/uncertainty", response_model=UncertaintyResponse)
def post_uncertainty(req: UncertaintyRequest) -> dict:
    return orbitguard_service.uncertainty(req.event_id, req.features, req.confidence_level)


@router.post("/ood/detect", response_model=OODDetectResponse)
def post_ood_detect(req: OODDetectRequest) -> dict:
    return orbitguard_service.ood_detect(req.event_id, req.features)


@router.get("/models", response_model=ModelsListResponse)
def get_models() -> dict:
    return orbitguard_service.list_models()


@router.get("/experiments", response_model=ExperimentsListResponse)
def get_experiments() -> dict:
    return orbitguard_service.list_experiments()


@router.get("/orbit/{event_id}", response_model=OrbitResponse)
def get_orbit(event_id: str) -> dict:
    return orbitguard_service.get_orbit(event_id)


@router.post("/scenarios/compare", response_model=ScenarioCompareResponse)
def post_scenarios_compare(req: ScenarioCompareRequest) -> dict:
    if req.scenarios is None:
        return {
            "status": "unavailable",
            "results": [],
            "message": (
                "Maneuver delta-v analysis requires validated orbit propagation; "
                "no scenario result was generated."
            ),
        }
    return orbitguard_service.compare_scenarios(
        [s.model_dump() for s in req.scenarios],
        req.model_name,
    )


@router.get("/research/metrics", response_model=ResearchMetricsResponse)
def get_research_metrics() -> dict:
    return orbitguard_service.research_metrics()
