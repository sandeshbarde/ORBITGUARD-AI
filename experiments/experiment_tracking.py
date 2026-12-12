"""Reproducible experiment tracking for ORBITGUARD AI.

Records Experiment ID, dataset version, feature config, model config,
random seed, training date, validation strategy, metrics, runtime,
and memory consumption without overwriting previous results.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import tracemalloc
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parents[1]


def load_experiment_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load experiment_config.yaml."""
    if config_path is None:
        path = Path(__file__).resolve().parent / "experiment_config.yaml"
    else:
        path = Path(config_path)
        if not path.is_absolute():
            path = get_project_root() / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seed(seed: int) -> None:
    """Set deterministic random seeds for Python and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def compute_dataset_version(dataset_path: str | Path, base_version: str = "v1") -> str:
    """Compute a deterministic dataset version tag from file size and mtime/hash."""
    path = Path(dataset_path)
    if not path.is_absolute():
        path = get_project_root() / path
    if not path.exists():
        return f"{base_version}_synthetic"
    stat = path.stat()
    sig = f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8")
    short_hash = hashlib.sha256(sig).hexdigest()[:8]
    return f"{base_version}_{short_hash}"


@dataclass
class ExperimentRecord:
    """Structured record of a single reproducible experiment run."""

    experiment_id: str
    experiment_name: str
    dataset_version: str
    feature_config: dict[str, Any]
    model_config: dict[str, Any]
    random_seed: int
    training_date: str
    validation_strategy: str
    metrics: dict[str, Any]
    runtime_seconds: float
    memory_consumption_mb: float
    notes: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)


class ExperimentTracker:
    """Context manager and logger for non-overwriting experiment tracking."""

    def __init__(
        self,
        experiment_name: str,
        dataset_version: str,
        feature_config: dict[str, Any],
        model_config: dict[str, Any],
        random_seed: int = 42,
        validation_strategy: str = "event_grouped_70_15_15",
        results_dir: str | Path = "experiments/results",
    ) -> None:
        self.experiment_name = experiment_name
        self.dataset_version = dataset_version
        self.feature_config = feature_config
        self.model_config = model_config
        self.random_seed = random_seed
        self.validation_strategy = validation_strategy

        res_path = Path(results_dir)
        if not res_path.is_absolute():
            res_path = get_project_root() / res_path
        self.results_dir = res_path
        self.results_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        short_uid = uuid.uuid4().hex[:6]
        self.experiment_id = f"exp_{experiment_name}_{ts}_{short_uid}"
        self.training_date = datetime.now(timezone.utc).isoformat()
        self._start_time: float = 0.0
        self._was_tracing: bool = False

    def __enter__(self) -> "ExperimentTracker":
        set_global_seed(self.random_seed)
        self._was_tracing = tracemalloc.is_tracing()
        if not self._was_tracing:
            tracemalloc.start()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if not self._was_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()

    def log_run(
        self,
        metrics: dict[str, Any],
        notes: str = "",
        artifacts: dict[str, str] | None = None,
    ) -> Path:
        """Persist the experiment record to a unique JSON file and append to registry."""
        runtime_seconds = round(time.perf_counter() - self._start_time, 4)
        _, peak_bytes = tracemalloc.get_traced_memory()
        memory_mb = round(peak_bytes / (1024 * 1024), 4)

        record = ExperimentRecord(
            experiment_id=self.experiment_id,
            experiment_name=self.experiment_name,
            dataset_version=self.dataset_version,
            feature_config=self.feature_config,
            model_config=self.model_config,
            random_seed=self.random_seed,
            training_date=self.training_date,
            validation_strategy=self.validation_strategy,
            metrics=metrics,
            runtime_seconds=runtime_seconds,
            memory_consumption_mb=memory_mb,
            notes=notes,
            artifacts=artifacts or {},
        )

        record_path = self.results_dir / f"{self.experiment_id}.json"
        if record_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment: {record_path}")

        with record_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(record), f, indent=2, default=str)

        registry_path = self.results_dir / "experiment_registry.jsonl"
        with registry_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), default=str) + "\n")

        return record_path
