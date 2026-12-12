"""Configuration loading and path resolution for ORBITGUARD AI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """Return the project root directory (parent of `src/`)."""
    return Path(__file__).resolve().parents[2]


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file safely.

    Args:
        config_path: Path to YAML file (relative to project root or absolute).

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML file is empty or malformed.
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = get_project_root() / path

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML config {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping.")

    return data


def load_all_configs(
    config_dir: str | Path = "configs",
) -> dict[str, dict[str, Any]]:
    """Load master, feature, and model configurations.

    Args:
        config_dir: Directory containing config.yaml, features.yaml, model_config.yaml.

    Returns:
        Dictionary with keys 'config', 'features', and 'model_config'.
    """
    base = Path(config_dir)
    if not base.is_absolute():
        base = get_project_root() / base

    return {
        "config": load_yaml_config(base / "config.yaml"),
        "features": load_yaml_config(base / "features.yaml"),
        "model_config": load_yaml_config(base / "model_config.yaml"),
    }


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p
    return get_project_root() / p
