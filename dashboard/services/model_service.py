"""Model registry discovery and cached loading service for ORBITGUARD AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from dashboard.config import get_models_dir
from orbitguard.models.model_registry import ModelRegistry


def list_registered_models(registry_dir: str | Path | None = None) -> list[str]:
    """Return available registered model names, or empty list if none exist."""
    target_dir = Path(registry_dir) if registry_dir else get_models_dir()
    if not target_dir.exists():
        return []
    try:
        registry = ModelRegistry(registry_dir=target_dir)
        return registry.list_models()
    except Exception:
        return []


@st.cache_resource(show_spinner=False)
def _cached_load_model(model_name: str, registry_dir: str) -> dict[str, Any]:
    registry = ModelRegistry(registry_dir=registry_dir)
    model, metadata, ood_detector = registry.load_model(model_name)
    return {
        "model_name": model_name,
        "model": model,
        "metadata": metadata,
        "ood_detector": ood_detector,
    }


def load_model_bundle(
    model_name: str,
    registry_dir: str | Path | None = None,
    refresh: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load a registered model bundle with Streamlit caching and graceful fallback."""
    if refresh:
        _cached_load_model.clear()

    target_dir = Path(registry_dir) if registry_dir else get_models_dir()
    if not model_name:
        return None, "No model name provided."

    try:
        bundle = _cached_load_model(model_name, str(target_dir))
        return bundle, None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Failed to load model '{model_name}': {exc}"


def get_model_metadata(
    model_name: str,
    registry_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return metadata dictionary for a registered model, or empty dict if unavailable."""
    bundle, _ = load_model_bundle(model_name=model_name, registry_dir=registry_dir)
    if bundle is None:
        return {}
    return dict(bundle.get("metadata", {}))
