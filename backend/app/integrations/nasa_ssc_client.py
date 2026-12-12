"""NASA SSCWeb observatory metadata client."""

from __future__ import annotations

from typing import Any

import httpx


NASA_SSC_API_URL = "https://sscweb.gsfc.nasa.gov/WS/sscr/2/"


class NasaSSCFeedError(RuntimeError):
    """Raised when NASA SSCWeb cannot provide valid observatory data."""


def fetch_observatories() -> Any:
    """Fetch the observatory catalogue from SSCWeb REST API v2."""
    try:
        response = httpx.get(
            f"{NASA_SSC_API_URL}observatories",
            headers={"Accept": "application/json"},
            timeout=20.0,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise NasaSSCFeedError("NASA SSCWeb observatory request failed.") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise NasaSSCFeedError("NASA SSCWeb returned invalid JSON.") from exc

    if not isinstance(data, (dict, list)):
        raise NasaSSCFeedError("NASA SSCWeb returned an unexpected response.")
    return data