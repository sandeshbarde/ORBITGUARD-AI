"""Dashboard configuration, theme palette, and path constants for ORBITGUARD AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orbitguard.config import get_project_root, load_all_configs, resolve_path

PROJECT_ROOT: Path = get_project_root()
DASHBOARD_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = DASHBOARD_DIR / "assets"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"
LOGO_PATH: Path = ASSETS_DIR / "logo.png"

APP_TITLE: str = "ORBITGUARD AI"
APP_SUBTITLE: str = "Spacecraft Collision Risk & Uncertainty Mission Control"
APP_ICON: str = "🛰️"

CACHE_TTL_SECONDS: int = 300
DEFAULT_SAMPLE_ROWS: int = 5000

# Dark Navy Aerospace Color Palette
THEME: dict[str, str] = {
    "bg_primary": "#070B14",
    "bg_secondary": "#0F172A",
    "bg_card": "#111827",
    "border": "#1E293B",
    "border_accent": "#0EA5E9",
    "text_primary": "#F8FAFC",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
    "accent_cyan": "#06B6D4",
    "accent_blue": "#3B82F6",
    "status_nominal": "#10B981",
    "status_warning": "#F59E0B",
    "status_critical": "#EF4444",
}

PLOTLY_LAYOUT_DEFAULTS: dict[str, Any] = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(15,23,42,0.65)",
    "font": {"family": "Inter, Segoe UI, sans-serif", "color": "#F8FAFC"},
    "margin": {"l": 48, "r": 24, "t": 44, "b": 44},
}


def get_core_configs() -> dict[str, dict[str, Any]]:
    """Load core YAML configs from `configs/` safely, returning empty dict on failure."""
    try:
        return load_all_configs("configs")
    except Exception:
        return {}


def get_default_dataset_path() -> Path:
    """Return the resolved default dataset path from `configs/config.yaml` or fallback."""
    configs = get_core_configs()
    rel = configs.get("config", {}).get("paths", {}).get("default_dataset", "test_data.csv")
    return resolve_path(rel)


def get_models_dir() -> Path:
    """Return the resolved models registry directory."""
    configs = get_core_configs()
    rel = configs.get("config", {}).get("paths", {}).get("models_dir", "models")
    return resolve_path(rel)
