"""Space-Track SATCAT and boxscore clients."""

from __future__ import annotations

import os
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from httpx2 import HTTPError as SpaceTrackHTTPError
from spacetrack import SpaceTrackClient, operators as op
from spacetrack.base import AuthenticationError


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_PROJECT_ROOT / ".env", override=False)


class SpaceTrackCredentialsError(RuntimeError):
    """Raised when Space-Track credentials are not configured."""


class SpaceTrackFeedError(RuntimeError):
    """Raised when Space-Track cannot provide valid data."""


def _space_track_credentials() -> tuple[str, str]:
    username = os.getenv("SPACETRACK_USERNAME")
    password = os.getenv("SPACETRACK_PASSWORD")
    if not username or not password:
        raise SpaceTrackCredentialsError(
            "Space-Track credentials are missing. Set SPACETRACK_USERNAME and "
            "SPACETRACK_PASSWORD in the environment or project .env file."
        )
    return username, password


def fetch_satellite_catalogue() -> pd.DataFrame:
    """Fetch active SATCAT objects with orbital periods from 1430 to 1450 minutes."""
    username, password = _space_track_credentials()
    try:
        with SpaceTrackClient(identity=username, password=password) as client:
            result = client.satcat(
                period=op.inclusive_range(1430, 1450),
                current="Y",
                decay=None,
                orderby="norad_cat_id",
                format="csv",
            )
    except AuthenticationError as exc:
        raise SpaceTrackFeedError("Space-Track authentication failed; check credentials.") from exc
    except SpaceTrackHTTPError as exc:
        raise SpaceTrackFeedError("Space-Track SATCAT request failed.") from exc

    if not result.strip():
        return pd.DataFrame()
    try:
        return pd.read_csv(StringIO(result))
    except pd.errors.ParserError as exc:
        raise SpaceTrackFeedError("Space-Track returned invalid SATCAT CSV.") from exc


def fetch_boxscore() -> Any:
    """Fetch the Space-Track boxscore using its default parsed JSON response."""
    username, password = _space_track_credentials()
    try:
        with SpaceTrackClient(identity=username, password=password) as client:
            return client.boxscore()
    except AuthenticationError as exc:
        raise SpaceTrackFeedError("Space-Track authentication failed; check credentials.") from exc
    except SpaceTrackHTTPError as exc:
        raise SpaceTrackFeedError("Space-Track boxscore request failed.") from exc


if __name__ == "__main__":
    catalogue = fetch_satellite_catalogue()
    output_path = (
        _PROJECT_ROOT
        / "data"
        / "raw"
        / "spacetrack"
        / "satcat_geosynchronous_candidates.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    catalogue.to_csv(output_path, index=False)
    print(f"Records: {len(catalogue)}")
    print(catalogue.head().to_string(index=False))
