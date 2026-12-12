"""Model registry for saving/loading ORBITGUARD AI models and metadata."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib


class ModelRegistry:
    """Filesystem-backed joblib model registry with JSON metadata."""

    def __init__(self, registry_dir: str | Path = "models") -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

    def save_model(
        self,
        model: Any,
        model_name: str,
        metadata: dict[str, Any] | None = None,
        ood_detector: Any | None = None,
    ) -> Path:
        """Save a fitted model (and optional OOD detector + metadata) to disk."""
        model_dir = self.registry_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / "model.joblib"
        joblib.dump(model, model_path, compress=3)

        if ood_detector is not None:
            joblib.dump(ood_detector, model_dir / "ood_detector.joblib", compress=3)

        meta = {
            "model_name": model_name,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            **(metadata or {}),
        }
        (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return model_path

    def load_model(self, model_name: str) -> tuple[Any, dict[str, Any], Any | None]:
        """Load model, metadata dict, and optional OOD detector."""
        model_dir = self.registry_dir / model_name
        model_path = model_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Model '{model_name}' not found at {model_path}")

        model = joblib.load(model_path)
        meta_path = model_dir / "metadata.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        ood_path = model_dir / "ood_detector.joblib"
        ood_detector = joblib.load(ood_path) if ood_path.exists() else None
        return model, metadata, ood_detector

    def list_models(self) -> list[str]:
        """List registered model names."""
        if not self.registry_dir.exists():
            return []
        return sorted(
            p.name for p in self.registry_dir.iterdir()
            if p.is_dir() and (p / "model.joblib").exists()
        )
