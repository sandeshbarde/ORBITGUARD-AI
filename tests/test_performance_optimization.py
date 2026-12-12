from __future__ import annotations

from pathlib import Path

from app.main import app
from app.services import orbitguard_service as orbitguard_service_module
from app.services.orbitguard_service import OrbitGuardService
from app.services.request_metrics import RequestMetrics
from fastapi.testclient import TestClient


def test_dataset_dataframe_cache_reuses_and_invalidates_changed_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_path = tmp_path / "events.csv"
    dataset_path.write_text("event_id,risk\n1,-5\n", encoding="utf-8")
    service = OrbitGuardService()
    monkeypatch.setattr(service, "_dataset_path", lambda: dataset_path)
    original_read_csv = orbitguard_service_module.pd.read_csv
    reads = 0

    def tracked_read_csv(path: Path):
        nonlocal reads
        reads += 1
        return original_read_csv(path)

    monkeypatch.setattr(orbitguard_service_module.pd, "read_csv", tracked_read_csv)

    first = service._load_dataframe()
    second = service._load_dataframe()
    assert first is second
    assert reads == 1

    dataset_path.write_text("event_id,risk\n1,-500\n", encoding="utf-8")
    changed = service._load_dataframe()
    assert changed is not None
    assert changed.loc[0, "risk"] == -500
    assert reads == 2


def test_request_metrics_aggregates_recent_failures_and_sizes() -> None:
    metrics = RequestMetrics(sample_limit=2)
    metrics.begin()
    metrics.finish("/api/events", 200, 12.5, 120)
    metrics.begin()
    metrics.finish("/api/events", 503, 25.0, 80)

    snapshot = metrics.snapshot()
    assert snapshot["sample_count"] == 2
    assert snapshot["failed_request_count"] == 1
    assert snapshot["failure_rate_percent"] == 50.0
    assert snapshot["slowest_endpoints"][0]["average_duration_ms"] == 18.75
    assert snapshot["slowest_endpoints"][0]["average_response_bytes"] == 100.0


def test_performance_endpoint_reports_request_id_and_runtime_status() -> None:
    with TestClient(app) as client:
        response = client.get(
            "/api/v1/performance",
            headers={"X-Request-ID": "performance-test-1"},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "performance-test-1"
    payload = response.json()
    assert payload["database_status"] in {"available", "unavailable"}
    assert isinstance(payload["models"], list)
    assert "slowest_endpoints" in payload


def test_mission_websocket_acknowledges_application_heartbeat() -> None:
    with (
        TestClient(app) as client,
        client.websocket_connect("/api/v1/mission/live") as websocket,
    ):
        initial_update = websocket.receive_json()
        websocket.send_json({"type": "ping"})
        heartbeat = websocket.receive_json()

    assert "satellite_source_status" in initial_update
    assert heartbeat == {"type": "pong"}
