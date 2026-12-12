from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import mission_routes
from app.services import mission_service as mission_service_module


SAMPLE_TLE = """CALSPHERE 1
1 00900U 64063C   26345.21283161  .00000554  00000+0  55211-3 0  9992
2 00900  90.2246  75.8937 0028118 117.5375 275.4996 13.76793592 95785
"""

ISS_TLE = """ISS (ZARYA)
1 25544U 98067A   26344.87284597  .00007686  00000+0  14332-3 0  9991
2 25544  51.6304 145.6523 0007214 116.1012 244.0720 15.49825926599141
"""


def test_tle_catalogue_parses_epoch_period_and_orbit_category() -> None:
    satellites, invalid_count = mission_service_module.parse_tle_catalogue(SAMPLE_TLE)

    assert invalid_count == 0
    assert len(satellites) == 1
    satellite = satellites[0]
    assert satellite.norad_id == 900
    assert satellite.category == "LEO"
    expected_epoch = datetime(2026, 12, 11, 5, 6, 28, 652640, tzinfo=timezone.utc)
    assert abs((satellite.epoch_utc - expected_epoch).total_seconds()) < 0.002


def test_sgp4_propagation_returns_teme_units_and_utc() -> None:
    satellites, _ = mission_service_module.parse_tle_catalogue(SAMPLE_TLE)
    propagated_at = satellites[0].epoch_utc + timedelta(minutes=10)

    state = mission_service_module.propagate_tle(satellites[0], propagated_at)

    assert state.coordinate_frame == "TEME"
    assert state.data_status == "PROPAGATED"
    assert state.propagated_at_utc == propagated_at
    assert len(state.position_km) == 3
    assert len(state.velocity_km_s) == 3
    assert state.tle_age_hours == 1 / 6


def test_mission_service_caches_catalogue_and_marks_propagated_states(
    monkeypatch: Any, tmp_path: Any,
) -> None:
    calls = 0

    def fake_fetch() -> str:
        nonlocal calls
        calls += 1
        return SAMPLE_TLE

    monkeypatch.setattr(mission_service_module, "fetch_active_gp_tle", fake_fetch)
    cache_path = tmp_path / "active.tle"
    monkeypatch.setattr(mission_service_module, "ACTIVE_TLE_CACHE_PATH", cache_path)
    service = mission_service_module.MissionService()
    at_utc = datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)

    first = service.get_satellites(category="LEO", search=None, limit=1, at_utc=at_utc)
    second = service.get_satellites(category="LEO", search=None, limit=1, at_utc=at_utc)

    assert calls == 1
    assert first["source_status"] == "LIVE"
    assert second["source_status"] == "CACHED"
    assert first["satellites"][0]["state"].data_status == "PROPAGATED"
    assert first["satellites"][0]["state"].coordinate_frame == "TEME"
    assert cache_path.read_text(encoding="utf-8") == SAMPLE_TLE.rstrip() + "\n"


def test_mission_service_uses_persisted_full_catalogue_before_iss_fallback(
    monkeypatch: Any, tmp_path: Any,
) -> None:
    cache_path = tmp_path / "active.tle"
    cache_path.write_text(SAMPLE_TLE, encoding="utf-8")

    def fail_active_feed() -> str:
        raise mission_service_module.CelestrakFeedError("CelesTrak active feed is throttled.")

    def fail_iss_fallback() -> str:
        raise AssertionError("A persisted active catalogue should take precedence over ISS fallback.")

    monkeypatch.setattr(mission_service_module, "ACTIVE_TLE_CACHE_PATH", cache_path)
    monkeypatch.setattr(mission_service_module, "fetch_active_gp_tle", fail_active_feed)
    monkeypatch.setattr(mission_service_module, "fetch_iss_gp_tle", fail_iss_fallback)
    service = mission_service_module.MissionService()

    response = service.get_satellites(
        category=None,
        search=None,
        limit=10,
        at_utc=datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc),
    )

    assert response["source"] == "CelesTrak active GP TLE (persistent cache)"
    assert response["source_status"] == "CACHED"
    assert response["total_available"] == 1
    assert "cached full active-group catalogue" in response["message"]
    assert response["satellites"][0]["norad_id"] == 900


def test_failed_catalogue_refresh_backs_off_and_keeps_full_cached_feed(
    monkeypatch: Any, tmp_path: Any,
) -> None:
    satellites, invalid_count = mission_service_module.parse_tle_catalogue(SAMPLE_TLE)
    assert invalid_count == 0
    active_feed_calls = 0

    def fail_active_feed() -> str:
        nonlocal active_feed_calls
        active_feed_calls += 1
        raise mission_service_module.CelestrakFeedError("CelesTrak request timed out.")

    monkeypatch.setattr(mission_service_module, "fetch_active_gp_tle", fail_active_feed)
    monkeypatch.setattr(
        mission_service_module,
        "ACTIVE_TLE_CACHE_PATH",
        tmp_path / "active.tle",
    )
    service = mission_service_module.MissionService()
    fetched_at = datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)
    service._snapshot = mission_service_module.CatalogueSnapshot(
        satellites=tuple(satellites),
        fetched_at_utc=fetched_at,
        expires_at_monotonic=mission_service_module.time.monotonic() - 1,
        source_name="CelesTrak active GP TLE",
        message=None,
    )

    first = service.get_satellites(
        category=None,
        search=None,
        limit=1,
        at_utc=fetched_at,
    )
    second = service.get_satellites(
        category=None,
        search=None,
        limit=1,
        at_utc=fetched_at,
    )

    assert active_feed_calls == 1
    assert first["source_status"] == second["source_status"] == "CACHED"
    assert first["source_fetched_at_utc"] == fetched_at
    assert "refresh failed" in second["message"]
    assert second["total_available"] == 1


def test_mission_service_uses_labeled_iss_fallback_when_active_feed_fails(
    monkeypatch: Any, tmp_path: Any,
) -> None:
    def fail_active_feed() -> str:
        raise mission_service_module.CelestrakFeedError("Active feed is throttled.")

    monkeypatch.setattr(
        mission_service_module, "ACTIVE_TLE_CACHE_PATH", tmp_path / "missing-active.tle"
    )
    monkeypatch.setattr(mission_service_module, "fetch_active_gp_tle", fail_active_feed)
    monkeypatch.setattr(mission_service_module, "fetch_iss_gp_tle", lambda: ISS_TLE)
    service = mission_service_module.MissionService()

    response = service.get_satellites(
        category=None,
        search=None,
        limit=10,
        at_utc=datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc),
    )

    assert response["source"] == "CelesTrak ISS GP TLE (limited fallback)"
    assert response["source_status"] == "LIVE"
    assert response["total_available"] == 1
    assert "only current ISS data" in response["message"]
    assert response["satellites"][0]["norad_id"] == 25544


def test_mission_service_returns_explicit_unavailable_when_no_feed_or_cache(
    monkeypatch: Any, tmp_path: Any,
) -> None:
    def fail_active_feed() -> str:
        raise mission_service_module.CelestrakFeedError("Active feed timed out.")

    def fail_iss_fallback() -> str:
        raise mission_service_module.CelestrakFeedError("ISS feed timed out.")

    monkeypatch.setattr(
        mission_service_module, "ACTIVE_TLE_CACHE_PATH", tmp_path / "missing-active.tle"
    )
    monkeypatch.setattr(mission_service_module, "fetch_active_gp_tle", fail_active_feed)
    monkeypatch.setattr(mission_service_module, "fetch_iss_gp_tle", fail_iss_fallback)
    service = mission_service_module.MissionService()

    response = service.get_satellites(
        category=None,
        search=None,
        limit=10,
        at_utc=datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc),
    )

    assert response["source_status"] == "UNAVAILABLE"
    assert response["total_available"] == 0
    assert response["returned"] == 0
    assert response["satellites"] == []
    assert "ISS-only fallback also failed" in response["message"]


def test_conjunction_api_labels_historical_dataset_without_inventing_tca(
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(
        mission_routes.orbitguard_service,
        "list_events",
        lambda **_: {
            "status": "ok",
            "total": 1,
            "items": [
                {
                    "event_id": 12,
                    "time_to_tca": 0.5,
                    "miss_distance": 1200.0,
                    "relative_speed": 7300.0,
                    "risk": -5.0,
                }
            ],
        },
    )
    app = FastAPI()
    app.include_router(mission_routes.router, prefix="/api/v1/mission")

    with TestClient(app) as client:
        response = client.get("/api/v1/mission/conjunctions")

    assert response.status_code == 200
    payload = response.json()
    assert payload["data_status"] == "HISTORICAL"
    assert payload["absolute_tca_available"] is False
    assert payload["object_norad_ids_available"] is False
    assert payload["events"][0]["dataset_risk_score"] == -5.0
    assert "collision probability" in payload["meaning"]


def test_earth_api_uses_nasa_gibs_and_wgs84() -> None:
    app = FastAPI()
    app.include_router(mission_routes.router, prefix="/api/v1/mission")

    with TestClient(app) as client:
        response = client.get("/api/v1/mission/earth")

    assert response.status_code == 200
    payload = response.json()
    assert payload["coordinate_system"] == "WGS84"
    assert len(payload["layers"]) == 2
    assert all(layer["status"] == "HISTORICAL" for layer in payload["layers"])
