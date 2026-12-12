"""Security and sanitization helpers."""

from __future__ import annotations

import re
from pathlib import Path


_ABS_PATH_PATTERN = re.compile(r"([A-Za-z]:\\[^\s\"']+|/(?:Users|home|var|etc|opt|tmp|root)/[^\s\"']+)")


def sanitize_text(text: str) -> str:
    """Redact raw absolute filesystem paths from error or status messages."""
    return _ABS_PATH_PATTERN.sub("[REDACTED_PATH]", text)


def safe_relative_name(path: str | Path) -> str:
    """Return only the filename or safe relative label without exposing host paths."""
    return Path(path).name
