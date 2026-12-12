"""Configuration-backed discovery and loading for registered model artifacts."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from app.core.config import get_project_root

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_SUFFIXES = {".joblib", ".pkl"}
EXPERIMENTS_DIR = Path("experiments") / "results"


class ModelManager:
    """Discovers configured artifacts and tracks their loaded runtime state."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root or get_project_root()).resolve()
        self.registry_path = Path(
            registry_path or self.project_root / "configs" / "model_registry.yaml"
        )
        self._definitions = self._load_definitions()
        self._states: dict[str, dict[str, Any]] = {
            definition["id"]: {
                "status": "not_loaded",
                "model": None,
                "metadata": {},
                "error": None,
                "last_loaded_utc": None,
                "last_load_duration_ms": None,
                "last_inference_duration_ms": None,
                "inference_count": 0,
                "prediction_capability": "Unknown until loaded",
            }
            for definition in self._definitions
        }
        self._lock = threading.RLock()

    def _load_definitions(self) -> list[dict[str, Any]]:
        if not self.registry_path.is_file():
            raise FileNotFoundError(f"Model registry configuration not found: {self.registry_path}")

        try:
            config = yaml.safe_load(self.registry_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Could not parse model registry: {exc}") from exc

        if not isinstance(config, dict) or not isinstance(config.get("models"), list):
            raise TypeError("Model registry must contain a 'models' list.")

        definitions: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for item in config["models"]:
            if not isinstance(item, dict):
                raise TypeError("Every model registry entry must be a mapping.")
            model_id = item.get("id")
            name = item.get("name")
            artifact_path = item.get("artifact_path")
            if not all(isinstance(value, str) and value.strip() for value in (model_id, name, artifact_path)):
                raise ValueError("Each model needs a non-empty id, name, and artifact_path.")
            if model_id in seen_ids:
                raise ValueError(f"Duplicate model id in registry: {model_id}")
            relative_path = Path(artifact_path)
            resolved_path = (self.project_root / relative_path).resolve()
            if relative_path.is_absolute() or not resolved_path.is_relative_to(self.project_root):
                raise ValueError(f"Model artifact path must stay inside the project: {artifact_path}")

            methods = item.get("inference_methods", [])
            experiments = item.get("training_experiments", [])
            if not isinstance(methods, list) or not all(isinstance(method, str) for method in methods):
                raise ValueError(f"Invalid inference_methods for model '{model_id}'.")
            if not isinstance(experiments, list) or not all(
                isinstance(experiment, str) for experiment in experiments
            ):
                raise ValueError(f"Invalid training_experiments for model '{model_id}'.")

            definition = dict(item)
            definition["artifact"] = resolved_path
            definition["artifact_path"] = relative_path.as_posix()
            definitions.append(definition)
            seen_ids.add(model_id)
        return definitions

    def _training_record(self, definition: dict[str, Any]) -> dict[str, Any]:
        results_dir = self.project_root / EXPERIMENTS_DIR
        records: list[dict[str, Any]] = []
        read_errors: list[str] = []
        if results_dir.is_dir():
            for experiment_name in definition.get("training_experiments", []):
                for path in sorted(results_dir.glob(f"exp_{experiment_name}_*.json")):
                    try:
                        result = json.loads(path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        read_errors.append(f"{path.name}: {exc}")
                        logger.warning("Unable to read model training record %s: %s", path, exc)
                        continue
                    if (
                        isinstance(result, dict)
                        and result.get("experiment_name") == experiment_name
                    ):
                        records.append(result)

        records.sort(key=lambda result: str(result.get("training_date", "")))
        latest = records[-1] if records else {}
        strategies = sorted(
            {
                str(record["validation_strategy"])
                for record in records
                if record.get("validation_strategy")
            }
        )
        metadata_error = f" Training record read error: {'; '.join(read_errors)}" if read_errors else ""
        if records:
            training_status = "Recorded"
            training_message = (
                f"{len(records)} linked experiment run(s) recorded; the serving artifact is "
                f"{'present' if definition['artifact'].is_file() else 'not saved'}."
            )
        elif read_errors:
            training_status = "Error"
            training_message = f"No readable linked training record.{metadata_error}"
        else:
            training_status = "Unknown"
            training_message = "No linked training record was found."

        validation_strategy = ", ".join(strategies) if strategies else None
        if validation_strategy and not definition["artifact"].is_file():
            validation_status = (
                f"Training evaluation recorded ({validation_strategy}); "
                "serving artifact not available for validation."
            )
        elif validation_strategy:
            validation_status = f"Training evaluation recorded ({validation_strategy})."
        else:
            validation_status = "Not validated"

        return {
            "training_status": training_status,
            "training_message": training_message,
            "training_run_count": len(records),
            "last_training_utc": latest.get("training_date"),
            "validation_strategy": validation_strategy,
            "validation_status": validation_status,
        }

    def _model_status(self, definition: dict[str, Any]) -> dict[str, Any]:
        model_id = definition["id"]
        artifact: Path = definition["artifact"]
        artifact_exists = artifact.is_file()
        with self._lock:
            state = self._states[model_id]
            if not artifact_exists and state["model"] is not None:
                state.update(
                    status="error",
                    model=None,
                    metadata={},
                    error=f"Model artifact was removed after loading: {definition['artifact_path']}",
                    prediction_capability="Unavailable",
                )
            elif not artifact_exists and state["status"] == "loading":
                state.update(
                    status="not_loaded",
                    error=f"Expected model file not found: {definition['artifact_path']}",
                    prediction_capability="Unavailable",
                )
            elif state["status"] == "loaded" and artifact_exists:
                state["error"] = None

            current_status = state["status"]
            error = state["error"]
            metadata = dict(state["metadata"])
            last_loaded_utc = state["last_loaded_utc"]
            last_load_duration_ms = state["last_load_duration_ms"]
            last_inference_duration_ms = state["last_inference_duration_ms"]
            inference_count = state["inference_count"]
            capability = state["prediction_capability"]

        if current_status not in {"loaded", "loading", "error"}:
            error = (
                f"Expected model file not found: {definition['artifact_path']}"
                if not artifact_exists
                else f"Artifact exists but has not been loaded: {definition['artifact_path']}"
            )
            current_status = "not_loaded"

        training = self._training_record(definition)
        metadata_validation = metadata.get("validation_status")
        if metadata_validation:
            training["validation_status"] = str(metadata_validation)
        return {
            "id": model_id,
            "name": definition["name"],
            "description": definition.get("description", ""),
            "status": current_status,
            "artifact_path": definition["artifact_path"],
            "artifact_exists": artifact_exists,
            "model_version": (
                str(metadata["version"]) if metadata.get("version") is not None else None
            ),
            "last_loaded_utc": last_loaded_utc,
            "last_load_duration_ms": last_load_duration_ms,
            "last_inference_duration_ms": last_inference_duration_ms,
            "inference_count": inference_count,
            "validation_status": training["validation_status"],
            "prediction_capability": capability,
            "training_status": str(metadata.get("training_status", training["training_status"])),
            "training_message": training["training_message"],
            "training_run_count": training["training_run_count"],
            "last_training_utc": (
                str(metadata["trained_at_utc"])
                if metadata.get("trained_at_utc") is not None
                else training["last_training_utc"]
            ),
            "validation_strategy": training["validation_strategy"],
            "reason": error,
        }

    def status(self) -> dict[str, Any]:
        models = [self._model_status(definition) for definition in self._definitions]
        loaded_count = sum(model["status"] == "loaded" for model in models)
        return {
            "status": "ok" if loaded_count == len(models) else "degraded",
            "model_count": len(models),
            "loaded_count": loaded_count,
            "models": models,
            "message": None if loaded_count == len(models) else "Some registered models are not loaded.",
        }

    def health(self) -> dict[str, Any]:
        status = self.status()
        return {
            "status": "ok",
            "backend_status": "online",
            "registry_status": "available",
            "model_count": status["model_count"],
            "loaded_count": status["loaded_count"],
            "artifact_count": sum(model["artifact_exists"] for model in status["models"]),
            "error_count": sum(model["status"] == "error" for model in status["models"]),
            "checked_at_utc": datetime.now(UTC).isoformat(),
        }

    def _selected_definitions(self, model_id: str | None) -> list[dict[str, Any]]:
        if model_id is None:
            return self._definitions
        selected = [definition for definition in self._definitions if definition["id"] == model_id]
        if not selected:
            raise KeyError(f"Unknown model id: {model_id}")
        return selected

    def load(self, model_id: str | None = None, *, reload: bool = False) -> dict[str, Any]:
        selected_ids = {
            definition["id"] for definition in self._selected_definitions(model_id)
        }
        for definition in self._definitions:
            model_id = definition["id"]
            if model_id not in selected_ids:
                continue
            load_started = time.perf_counter()
            artifact: Path = definition["artifact"]
            with self._lock:
                state = self._states[model_id]
                if state["status"] == "loading":
                    continue
                if state["status"] == "loaded" and not reload and artifact.is_file():
                    continue
                state.update(status="loading", error=None)

            if not artifact.is_file():
                with self._lock:
                    state.update(
                        status="not_loaded",
                        model=None,
                        metadata={},
                        error=f"Expected model file not found: {definition['artifact_path']}",
                        prediction_capability="Unavailable",
                        last_load_duration_ms=round(
                            (time.perf_counter() - load_started) * 1000, 3
                        ),
                    )
                continue

            if artifact.suffix.lower() not in SUPPORTED_MODEL_SUFFIXES:
                with self._lock:
                    state.update(
                        status="error",
                        model=None,
                        metadata={},
                        error=(
                            f"Unsupported model format '{artifact.suffix}'. "
                            "Only joblib and pickle artifacts are enabled; PyTorch loading "
                            "is not configured in this project."
                        ),
                        prediction_capability="Unavailable",
                        last_load_duration_ms=round(
                            (time.perf_counter() - load_started) * 1000, 3
                        ),
                    )
                continue

            try:
                import joblib

                loaded_model = joblib.load(artifact)
                capability = next(
                    (
                        method
                        for method in definition.get("inference_methods", [])
                        if callable(getattr(loaded_model, method, None))
                    ),
                    None,
                )
                if capability is None:
                    expected = ", ".join(definition.get("inference_methods", []))
                    raise TypeError(
                        f"Loaded artifact does not provide a registered inference method "
                        f"({expected or 'none configured'})."
                    )
                if not artifact.is_file():
                    raise FileNotFoundError(
                        f"Model artifact disappeared during loading: {definition['artifact_path']}"
                    )

                metadata: dict[str, Any] = {}
                metadata_path = artifact.parent / "metadata.json"
                if metadata_path.is_file():
                    try:
                        loaded_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        logger.warning("Unable to read model metadata %s: %s", metadata_path, exc)
                        loaded_metadata = {}
                    if isinstance(loaded_metadata, dict):
                        metadata = loaded_metadata
                with self._lock:
                    state.update(
                        status="loaded",
                        model=loaded_model,
                        metadata=metadata,
                        error=None,
                        last_loaded_utc=datetime.now(UTC).isoformat(),
                        last_load_duration_ms=round(
                            (time.perf_counter() - load_started) * 1000, 3
                        ),
                        prediction_capability=f"{capability}()",
                    )
            except Exception as exc:
                logger.exception("Could not load registered model '%s'.", model_id)
                with self._lock:
                    state.update(
                        status="error",
                        model=None,
                        metadata={},
                        error=f"Model load failed: {type(exc).__name__}: {exc}",
                        last_load_duration_ms=round(
                            (time.perf_counter() - load_started) * 1000, 3
                        ),
                        prediction_capability="Unavailable",
                    )

        return self.status()

    def record_inference_duration(self, model_id: str, duration_ms: float) -> None:
        with self._lock:
            state = self._states[model_id]
            state["last_inference_duration_ms"] = round(duration_ms, 3)
            state["inference_count"] += 1

    def performance_metrics(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": definition["id"],
                    "name": definition["name"],
                    "status": self._states[definition["id"]]["status"],
                    "last_load_duration_ms": self._states[definition["id"]][
                        "last_load_duration_ms"
                    ],
                    "last_inference_duration_ms": self._states[definition["id"]][
                        "last_inference_duration_ms"
                    ],
                    "inference_count": self._states[definition["id"]]["inference_count"],
                }
                for definition in self._definitions
            ]

    def get_loaded_model(self, model_id: str) -> Any | None:
        definition = next(
            (item for item in self._definitions if item["id"] == model_id),
            None,
        )
        if definition is None or not definition["artifact"].is_file():
            return None
        with self._lock:
            state = self._states[model_id]
            return state["model"] if state["status"] == "loaded" else None


model_manager = ModelManager()
