from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from app.api import model_routes
from app.main import app
from app.services import orbitguard_service as orbitguard_service_module
from app.services.model_manager import ModelManager
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _write_registry(
    root: Path,
    entries: list[dict[str, Any]],
) -> Path:
    config_path = root / "configs" / "model_registry.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump({"models": entries}), encoding="utf-8")
    return config_path


def _model_entry(
    model_id: str,
    artifact_path: str,
    *,
    training_experiments: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": model_id,
        "name": model_id.replace("-", " ").title(),
        "description": "Test registered model.",
        "artifact_path": artifact_path,
        "training_experiments": training_experiments or [],
        "inference_methods": ["predict"],
    }


def _client_for_manager(
    monkeypatch: Any,
    manager: ModelManager,
) -> TestClient:
    monkeypatch.setattr(model_routes, "model_manager", manager)
    app = FastAPI()
    app.include_router(model_routes.router, prefix="/api/v1")
    return TestClient(app)


def test_model_api_discovers_pipeline_loads_and_reloads(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    artifact = tmp_path / "models" / "collision" / "model.joblib"
    artifact.parent.mkdir(parents=True)
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("regressor", DummyRegressor(strategy="mean")),
        ]
    )
    pipeline.fit(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 2.0, 3.0]))
    joblib.dump(pipeline, artifact)
    (artifact.parent / "metadata.json").write_text(
        json.dumps({"version": "2.1.0", "validation_status": "Artifact metadata reviewed"}),
        encoding="utf-8",
    )

    experiment_dir = tmp_path / "experiments" / "results"
    experiment_dir.mkdir(parents=True)
    (experiment_dir / "exp_baseline_random_forest_test.json").write_text(
        json.dumps(
            {
                "experiment_name": "baseline_random_forest",
                "training_date": "2026-12-08T18:20:36+00:00",
                "validation_strategy": "event_grouped_70_15_15",
            }
        ),
        encoding="utf-8",
    )
    registry_path = _write_registry(
        tmp_path,
        [
            _model_entry(
                "collision-risk",
                "models/collision/model.joblib",
                training_experiments=["baseline_random_forest"],
            )
        ],
    )
    manager = ModelManager(project_root=tmp_path, registry_path=registry_path)
    monkeypatch.setattr(orbitguard_service_module, "model_manager", manager)

    with _client_for_manager(monkeypatch, manager) as client:
        before = client.get("/api/v1/models/status")
        assert before.status_code == 200
        initial_model = before.json()["models"][0]
        assert initial_model["artifact_exists"] is True
        assert initial_model["status"] == "not_loaded"
        assert initial_model["training_status"] == "Recorded"
        assert initial_model["training_run_count"] == 1
        assert initial_model["validation_strategy"] == "event_grouped_70_15_15"

        health = client.get("/api/v1/models/health")
        assert health.status_code == 200
        assert health.json()["backend_status"] == "online"
        assert health.json()["artifact_count"] == 1
        assert health.json()["loaded_count"] == 0

        loaded = client.post(
            "/api/v1/models/load",
            json={"model_id": "collision-risk"},
        )
        assert loaded.status_code == 200
        loaded_model = loaded.json()["models"][0]
        assert loaded_model["status"] == "loaded"
        assert loaded_model["prediction_capability"] == "predict()"
        assert loaded_model["model_version"] == "2.1.0"
        assert loaded_model["last_loaded_utc"]
        assert loaded_model["last_load_duration_ms"] is not None
        assert isinstance(manager.get_loaded_model("collision-risk"), Pipeline)
        manager.record_inference_duration("collision-risk", 2.5)
        model_metrics = manager.performance_metrics()[0]
        assert model_metrics["last_inference_duration_ms"] == 2.5
        assert model_metrics["inference_count"] == 1
        predictor, predictor_name = (
            orbitguard_service_module.orbitguard_service._load_model_artifact()
        )
        assert predictor is manager.get_loaded_model("collision-risk")
        assert predictor_name == "collision_risk_prediction"

        reloaded = client.post(
            "/api/v1/models/reload",
            json={"model_id": "collision-risk"},
        )
        assert reloaded.status_code == 200
        assert reloaded.json()["models"][0]["status"] == "loaded"

        artifact.unlink()
        after_removal = client.get("/api/v1/models/status")
        assert after_removal.json()["models"][0]["status"] == "error"
        assert after_removal.json()["loaded_count"] == 0
        assert manager.get_loaded_model("collision-risk") is None


def test_missing_and_invalid_artifacts_report_exact_load_failures(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    invalid_artifact = tmp_path / "models" / "invalid" / "model.joblib"
    invalid_artifact.parent.mkdir(parents=True)
    invalid_artifact.write_bytes(b"not a serialized model")
    registry_path = _write_registry(
        tmp_path,
        [
            _model_entry("missing-model", "models/missing/model.joblib"),
            _model_entry("invalid-model", "models/invalid/model.joblib"),
        ],
    )
    manager = ModelManager(project_root=tmp_path, registry_path=registry_path)

    with _client_for_manager(monkeypatch, manager) as client:
        response = client.post("/api/v1/models/load")

    assert response.status_code == 200
    models = {model["id"]: model for model in response.json()["models"]}
    assert models["missing-model"]["status"] == "not_loaded"
    assert "Expected model file not found: models/missing/model.joblib" in models["missing-model"]["reason"]
    assert models["invalid-model"]["status"] == "error"
    assert "Model load failed:" in models["invalid-model"]["reason"]
    assert response.json()["loaded_count"] == 0


def test_model_api_rejects_unknown_registry_ids(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    registry_path = _write_registry(
        tmp_path,
        [_model_entry("collision-risk", "models/collision/model.joblib")],
    )
    manager = ModelManager(project_root=tmp_path, registry_path=registry_path)

    with _client_for_manager(monkeypatch, manager) as client:
        response = client.post("/api/v1/models/load", json={"model_id": "unknown"})

    assert response.status_code == 404
    assert "Unknown model id" in response.json()["detail"]


def test_project_registry_registers_all_four_model_roles() -> None:
    status = ModelManager().status()

    assert {model["id"] for model in status["models"]} == {
        "collision-risk",
        "bayesian-uncertainty",
        "risk-calibration",
        "ood-detection",
    }


def test_main_app_registers_versioned_model_management_endpoints() -> None:
    paths = set(app.openapi()["paths"])

    assert {
        "/api/v1/models/status",
        "/api/v1/models/load",
        "/api/v1/models/reload",
        "/api/v1/models/health",
    }.issubset(paths)
    with TestClient(app) as client:
        status_response = client.get("/api/v1/models/status")
        health_response = client.get("/api/v1/models/health")

    assert status_response.status_code == 200
    assert status_response.json()["model_count"] == 4
    assert health_response.status_code == 200
    assert health_response.json()["backend_status"] == "online"
