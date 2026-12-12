"""CelesTrak GP data client."""

from __future__ import annotations

from typing import Any

import httpx


CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"


class CelestrakFeedError(RuntimeError):
    """Raised when the CelesTrak GP feed cannot provide valid data."""


def _fetch_tle(params: dict[str, int | str], feed_name: str, timeout: float) -> str:
    try:
        response = httpx.get(
            CELESTRAK_GP_URL,
            params=params,
            headers={"User-Agent": "ORBITGUARD-AI/1.0", "Accept": "*/*"},
            timeout=timeout,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = " ".join(exc.response.text.split())[:240]
        status = f" with HTTP {exc.response.status_code}"
        if detail:
            status = f"{status}: {detail}"
        raise CelestrakFeedError(f"{feed_name} request failed{status}.") from exc
    except httpx.HTTPError as exc:
        raise CelestrakFeedError(f"{feed_name} request failed: {exc}") from exc

    text = response.text.strip()
    if not text:
        raise CelestrakFeedError(f"CelesTrak returned an empty {feed_name} feed.")
    return text


def fetch_iss_gp() -> list[dict[str, Any]]:
    """Fetch the current GP element record for the ISS (NORAD 25544)."""
    try:
        response = httpx.get(
            CELESTRAK_GP_URL,
            params={"CATNR": 25544, "FORMAT": "JSON"},
            timeout=15.0,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise CelestrakFeedError("CelesTrak GP request failed.") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise CelestrakFeedError("CelesTrak returned invalid JSON.") from exc

    if not isinstance(data, list) or not data:
        raise CelestrakFeedError("CelesTrak returned no GP record for NORAD 25544.")
    if not all(isinstance(record, dict) for record in data):
        raise CelestrakFeedError("CelesTrak returned an unexpected GP response.")
    return data


def fetch_iss_gp_tle() -> str:
    """Fetch current GP TLE lines for the ISS (NORAD 25544)."""
    return _fetch_tle(
        {"CATNR": 25544, "FORMAT": "TLE"},
        "ISS GP",
        timeout=8.0,
    )


def fetch_active_gp_tle() -> str:
    """Fetch CelesTrak's active satellite group as three-line TLE records."""
    return _fetch_tle(
        {"GROUP": "active", "FORMAT": "TLE"},
        "active GP",
        timeout=8.0,
    )
