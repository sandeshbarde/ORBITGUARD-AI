"""Backend application settings."""

from __future__ import annotations

import sys
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_project_root() -> Path:
    """Return repository root directory."""
    return Path(__file__).resolve().parents[3]


# Ensure src/ is importable
_SRC_DIR = get_project_root() / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


class Settings(BaseSettings):
    """Application settings loaded from environment or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="ORBITGUARD_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "ORBITGUARD AI Backend"
    app_version: str = "0.1.0"
    api_prefix: str = "/api"
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://orbitguard-ai-frontend.vercel.app",
        "https://orbitguard-ai.onrender.com",
    ]
    sqlite_db_path: str = "backend/orbitguard_backend.db"
    default_dataset_rel: str = "test_data.csv"


settings = Settings()
