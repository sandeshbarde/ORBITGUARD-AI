"""NOAA Space Weather Prediction Center data client."""

from __future__ import annotations

from typing import Any

import httpx


NOAA_PLANETARY_K_INDEX_URL = (
    "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
)


class NoaaFeedError(RuntimeError):
    """Raised when NOAA SWPC cannot provide planetary K-index data."""


def fetch_planetary_k_index() -> list[dict[str, Any]]:
    """Fetch the current NOAA planetary K-index JSON records."""
    try:
        response = httpx.get(NOAA_PLANETARY_K_INDEX_URL, timeout=20.0)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise NoaaFeedError("NOAA planetary K-index request failed.") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise NoaaFeedError("NOAA returned invalid planetary K-index JSON.") from exc

    if not isinstance(data, list) or not all(isinstance(record, dict) for record in data):
        raise NoaaFeedError("NOAA returned an unexpected planetary K-index response.")
    return data
