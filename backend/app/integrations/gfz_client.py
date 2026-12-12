"""GFZ Potsdam Kp index data client."""

from __future__ import annotations

from datetime import date
from typing import Literal

import httpx


GFZ_KP_DATA_URL = "https://kp.gfz.de/kpdata"
GfzKpFormat = Literal["kp1", "kp2"]


class GfzFeedError(RuntimeError):
    """Raised when GFZ cannot provide Kp index data."""


def fetch_kp_data(startdate: date, enddate: date, data_format: GfzKpFormat) -> str:
    """Fetch GFZ's original whitespace-delimited kp1 or kp2 data."""
    try:
        response = httpx.get(
            GFZ_KP_DATA_URL,
            params={
                "startdate": startdate.isoformat(),
                "enddate": enddate.isoformat(),
                "format": data_format,
            },
            timeout=30.0,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise GfzFeedError("GFZ Kp data request failed.") from exc

    if response.text.lstrip().startswith("<"):
        raise GfzFeedError("GFZ returned an HTML response instead of Kp data.")
    return response.text
