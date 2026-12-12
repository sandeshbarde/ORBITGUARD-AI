"""Mission-control data access, caching, and SGP4 propagation."""

from __future__ import annotations

import logging
import math
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sgp4.api import Satrec, jday

from app.core.config import get_project_root
from app.integrations.celestrak_client import (
    CelestrakFeedError,
    fetch_active_gp_tle,
    fetch_iss_gp_tle,
)
from app.schemas.mission import MissionSatellite, TemeState
from app.services.orbitguard_service import orbitguard_service

CATALOGUE_TTL_SECONDS = 900
MAX_RENDERED_SATELLITES = 300
ACTIVE_TLE_CACHE_PATH = get_project_root() / "data" / "cache" / "celestrak_active_gp.tle"
logger = logging.getLogger(__name__)


def _persist_active_feed(feed: str) -> None:
    cache_path = ACTIVE_TLE_CACHE_PATH
    temporary_path: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as cache_file:
            temporary_path = Path(cache_file.name)
            cache_file.write(feed.rstrip() + "\n")
        temporary_path.replace(cache_path)
    except OSError:
        logger.warning("Unable to persist the CelesTrak active TLE cache.", exc_info=True)
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Unable to remove a temporary TLE cache file.", exc_info=True)


def _read_active_feed_cache() -> tuple[str, datetime] | None:
    cache_path = ACTIVE_TLE_CACHE_PATH
    try:
        feed = cache_path.read_text(encoding="utf-8")
        fetched_at = datetime.fromtimestamp(cache_path.stat().st_mtime, timezone.utc)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError):
        logger.warning("Unable to read the CelesTrak active TLE cache.", exc_info=True)
        return None
    if not feed.strip():
        logger.warning("The persisted CelesTrak active TLE cache is empty.")
        return None
    return feed, fetched_at


@dataclass(frozen=True)
class CatalogueSnapshot:
    satellites: tuple[MissionSatellite, ...]
    fetched_at_utc: datetime
    expires_at_monotonic: float
    source_name: str
    message: str | None


def _utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _tle_epoch_utc(line1: str) -> datetime:
    year_short = int(line1[18:20])
    year = 1900 + year_short if year_short >= 57 else 2000 + year_short
    day_of_year = float(line1[20:32])
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day_of_year - 1)


def classify_orbit(period_minutes: float) -> str:
    if period_minutes < 128:
        return "LEO"
    if period_minutes < 1320:
        return "MEO"
    if period_minutes <= 1600:
        return "GEO"
    return "OTHER"


def parse_tle_catalogue(feed: str) -> tuple[list[MissionSatellite], int]:
    lines = [line.rstrip() for line in feed.splitlines() if line.strip()]
    satellites: list[MissionSatellite] = []
    invalid_count = 0
    index = 0
    while index + 2 < len(lines):
        name, line1, line2 = lines[index : index + 3]
        index += 3
        try:
            if not line1.startswith("1 ") or not line2.startswith("2 "):
                raise ValueError("Malformed TLE lines.")
            satrec = Satrec.twoline2rv(line1, line2)
            period_minutes = 2 * math.pi / satrec.no_kozai
            norad_id = int(line1[2:7])
            if not name.strip() or period_minutes <= 0:
                raise ValueError("Missing satellite identity or orbital period.")
            satellites.append(
                MissionSatellite(
                    norad_id=norad_id,
                    name=name.strip(),
                    category=classify_orbit(period_minutes),
                    period_minutes=period_minutes,
                    epoch_utc=_tle_epoch_utc(line1),
                    line1=line1,
                    line2=line2,
                )
            )
        except (ValueError, OverflowError):
            invalid_count += 1
    invalid_count += len(lines) % 3
    satellites.sort(key=lambda item: (item.category != "LEO", item.name.casefold()))
    return satellites, invalid_count


def propagate_tle(satellite: MissionSatellite, at_utc: datetime) -> TemeState:
    propagated_at = _utc_datetime(at_utc)
    satrec = Satrec.twoline2rv(satellite.line1, satellite.line2)
    jd, fraction = jday(
        propagated_at.year,
        propagated_at.month,
        propagated_at.day,
        propagated_at.hour,
        propagated_at.minute,
        propagated_at.second + propagated_at.microsecond / 1_000_000,
    )
    error_code, position, velocity = satrec.sgp4(jd, fraction)
    if error_code:
        raise ValueError(f"SGP4 propagation failed with code {error_code}.")
    return TemeState(
        coordinate_frame="TEME",
        position_km=tuple(float(value) for value in position),
        velocity_km_s=tuple(float(value) for value in velocity),
        propagated_at_utc=propagated_at,
        data_status="PROPAGATED",
        tle_age_hours=(propagated_at - satellite.epoch_utc).total_seconds() / 3600,
    )


class MissionService:
    def __init__(self) -> None:
        self._snapshot: CatalogueSnapshot | None = None
        self._lock = threading.Lock()

    def _catalogue(self) -> tuple[CatalogueSnapshot, str, int]:
        now_monotonic = time.monotonic()
        snapshot = self._snapshot
        if snapshot and now_monotonic < snapshot.expires_at_monotonic:
            return snapshot, "CACHED", 0

        with self._lock:
            snapshot = self._snapshot
            now_monotonic = time.monotonic()
            if snapshot and now_monotonic < snapshot.expires_at_monotonic:
                return snapshot, "CACHED", 0

            source_name = "CelesTrak active GP TLE"
            message = None
            try:
                feed = fetch_active_gp_tle()
                records, invalid_count = parse_tle_catalogue(feed)
                if not records:
                    raise CelestrakFeedError("CelesTrak active GP feed had no valid TLE records.")
                _persist_active_feed(feed)
            except CelestrakFeedError as active_feed_error:
                if snapshot:
                    if snapshot.source_name == "CelesTrak active GP TLE":
                        cached_feed = "\n".join(
                            line
                            for satellite in snapshot.satellites
                            for line in (satellite.name, satellite.line1, satellite.line2)
                        )
                        _persist_active_feed(cached_feed)
                    is_full_catalogue = "active" in snapshot.source_name.casefold()
                    catalogue_description = (
                        "the last successful full active-group catalogue"
                        if is_full_catalogue
                        else "the last successful limited satellite feed"
                    )
                    snapshot = CatalogueSnapshot(
                        satellites=snapshot.satellites,
                        fetched_at_utc=snapshot.fetched_at_utc,
                        expires_at_monotonic=time.monotonic() + CATALOGUE_TTL_SECONDS,
                        source_name=snapshot.source_name,
                        message=(
                            f"Live CelesTrak refresh failed: {active_feed_error} "
                            f"Showing {catalogue_description}."
                        ),
                    )
                    self._snapshot = snapshot
                    return snapshot, "CACHED", 0
                persisted_feed = _read_active_feed_cache()
                if persisted_feed:
                    cached_text, fetched_at = persisted_feed
                    records, invalid_count = parse_tle_catalogue(cached_text)
                    if records:
                        snapshot = CatalogueSnapshot(
                            satellites=tuple(records),
                            fetched_at_utc=fetched_at,
                            expires_at_monotonic=time.monotonic() + CATALOGUE_TTL_SECONDS,
                            source_name="CelesTrak active GP TLE (persistent cache)",
                            message=(
                                "The live CelesTrak refresh failed; showing the last cached "
                                "full active-group catalogue."
                            ),
                        )
                        self._snapshot = snapshot
                        return snapshot, "CACHED", invalid_count
                    logger.warning("The persisted CelesTrak active TLE cache has no valid records.")
                try:
                    fallback_feed = fetch_iss_gp_tle()
                    records, invalid_count = parse_tle_catalogue(fallback_feed)
                    if not records:
                        raise CelestrakFeedError("CelesTrak ISS GP feed had no valid TLE records.")
                except CelestrakFeedError as fallback_error:
                    unavailable_snapshot = CatalogueSnapshot(
                        satellites=tuple(),
                        fetched_at_utc=datetime.now(timezone.utc),
                        expires_at_monotonic=time.monotonic() + CATALOGUE_TTL_SECONDS,
                        source_name="CelesTrak satellite catalogue",
                        message=(
                            f"Satellite catalogue unavailable: {active_feed_error} "
                            f"ISS-only fallback also failed: {fallback_error}"
                        ),
                    )
                    self._snapshot = unavailable_snapshot
                    return unavailable_snapshot, "UNAVAILABLE", 0
                source_name = "CelesTrak ISS GP TLE (limited fallback)"
                message = (
                    "The full active-group feed was unavailable; only current ISS data "
                    "(NORAD 25544) is shown."
                )

            snapshot = CatalogueSnapshot(
                satellites=tuple(records),
                fetched_at_utc=datetime.now(timezone.utc),
                expires_at_monotonic=time.monotonic() + CATALOGUE_TTL_SECONDS,
                source_name=source_name,
                message=message,
            )
            self._snapshot = snapshot
            return snapshot, "LIVE", invalid_count

    def get_satellites(
        self,
        *,
        category: str | None,
        search: str | None,
        limit: int,
        at_utc: datetime,
    ) -> dict[str, Any]:
        snapshot, source_status, invalid_count = self._catalogue()
        records = list(snapshot.satellites)
        if category:
            records = [item for item in records if item.category == category]
        if search:
            normalized = search.casefold().strip()
            records = [
                item
                for item in records
                if normalized in item.name.casefold() or normalized in str(item.norad_id)
            ]
        selected = records[: min(limit, MAX_RENDERED_SATELLITES)]
        propagated_at = _utc_datetime(at_utc)
        result = []
        for satellite in selected:
            try:
                state = propagate_tle(satellite, propagated_at)
                propagation_error = None
            except ValueError as exc:
                state = None
                propagation_error = str(exc)
            result.append(
                {
                    **satellite.model_dump(),
                    "source_status": source_status,
                    "source_fetched_at_utc": snapshot.fetched_at_utc,
                    "state": state,
                    "propagation_error": propagation_error,
                }
            )
        return {
            "source": snapshot.source_name,
            "source_status": source_status,
            "source_fetched_at_utc": snapshot.fetched_at_utc,
            "propagated_at_utc": propagated_at,
            "total_available": len(records),
            "returned": len(result),
            "invalid_tle_count": invalid_count,
            "message": snapshot.message,
            "satellites": result,
        }

    def get_satellite(self, norad_id: int, at_utc: datetime) -> dict[str, Any] | None:
        snapshot, source_status, _ = self._catalogue()
        satellite = next((item for item in snapshot.satellites if item.norad_id == norad_id), None)
        if satellite is None:
            return None
        try:
            state = propagate_tle(satellite, at_utc)
            propagation_error = None
        except ValueError as exc:
            state = None
            propagation_error = str(exc)
        return {
            **satellite.model_dump(),
            "source_status": source_status,
            "source_fetched_at_utc": snapshot.fetched_at_utc,
            "state": state,
            "propagation_error": propagation_error,
        }

    def get_orbit(
        self,
        norad_id: int,
        *,
        start_utc: datetime,
        duration_minutes: int,
        sample_count: int,
    ) -> dict[str, Any] | None:
        snapshot, source_status, _ = self._catalogue()
        satellite = next((item for item in snapshot.satellites if item.norad_id == norad_id), None)
        if satellite is None:
            return None
        start = _utc_datetime(start_utc)
        trajectory = []
        for index in range(sample_count):
            at_utc = start + timedelta(minutes=duration_minutes * index / (sample_count - 1))
            state = propagate_tle(satellite, at_utc)
            trajectory.append(
                {
                    "time_utc": at_utc,
                    "position_km": state.position_km,
                    "velocity_km_s": state.velocity_km_s,
                }
            )
        return {
            "norad_id": satellite.norad_id,
            "object_name": satellite.name,
            "source_status": source_status,
            "source_fetched_at_utc": snapshot.fetched_at_utc,
            "trajectory": trajectory,
        }

    def source_status(self) -> tuple[str, datetime | None]:
        snapshot = self._snapshot
        if snapshot is None:
            return "UNAVAILABLE", None
        return "CACHED", snapshot.fetched_at_utc

    def data_sources(self) -> list[dict[str, Any]]:
        satellite_status, fetched_at = self.source_status()
        dataset_health = orbitguard_service.health()
        return [
            {
                "name": (
                    self._snapshot.source_name
                    if self._snapshot
                    else "CelesTrak active GP TLE"
                ),
                "status": satellite_status,
                "description": (
                    "TLE source; propagated states are TEME, not measured positions."
                ),
                "fetched_at_utc": fetched_at,
            },
            {
                "name": "ESA conjunction research dataset",
                "status": "HISTORICAL" if dataset_health["dataset_available"] else "UNAVAILABLE",
                "description": (
                    "Historical training records. Absolute TCA timestamps and NORAD IDs are not present "
                    "in this dataset; risk is a dataset score, not a physical collision probability."
                ),
                "fetched_at_utc": None,
            },
            {
                "name": "NASA GIBS Blue Marble imagery",
                "status": "HISTORICAL",
                "description": "NASA Blue Marble static Earth imagery delivered directly by GIBS.",
                "fetched_at_utc": None,
            },
            {
                "name": "NASA GIBS VIIRS Black Marble",
                "status": "HISTORICAL",
                "description": "NASA's 2012 city-light image layer delivered directly by GIBS.",
                "fetched_at_utc": None,
            },
        ]


mission_service = MissionService()
