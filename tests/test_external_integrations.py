from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest

from backend.app.integrations import (
    celestrak_client,
    gfz_client,
    nasa_ssc_client,
    noaa_client,
    spacetrack_client,
)


def test_fetch_iss_gp_requests_json_for_norad_25544(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = [{"NORAD_CAT_ID": 25544, "OBJECT_NAME": "ISS (ZARYA)"}]
    request = {}

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict[str, Any]]:
            return expected

    def fake_get(url: str, *, params: dict[str, Any], timeout: float) -> Response:
        request.update(url=url, params=params, timeout=timeout)
        return Response()

    monkeypatch.setattr(celestrak_client.httpx, "get", fake_get)

    assert celestrak_client.fetch_iss_gp() == expected
    assert request["params"] == {"CATNR": 25544, "FORMAT": "JSON"}


def test_fetch_iss_gp_tle_requests_tle_for_norad_25544(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = "ISS (ZARYA)\n1 25544U ...\n2 25544 ..."
    request: dict[str, Any] = {}

    class Response:
        text = expected

        def raise_for_status(self) -> None:
            return None

    def fake_get(url: str, **kwargs: Any) -> Response:
        request.update(url=url, **kwargs)
        return Response()

    monkeypatch.setattr(celestrak_client.httpx, "get", fake_get)

    assert celestrak_client.fetch_iss_gp_tle() == expected
    assert request["params"] == {"CATNR": 25544, "FORMAT": "TLE"}


def test_fetch_satellite_catalogue_uses_requested_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPACETRACK_USERNAME", "test-user")
    monkeypatch.setenv("SPACETRACK_PASSWORD", "test-password")
    request: dict[str, Any] = {}

    class FakeClient:
        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def satcat(self, **kwargs: Any) -> str:
            request.update(kwargs)
            return "NORAD_CAT_ID,OBJECT_NAME\n25544,ISS (ZARYA)\n"

    monkeypatch.setattr(spacetrack_client, "SpaceTrackClient", lambda **_: FakeClient())

    catalogue = spacetrack_client.fetch_satellite_catalogue()

    assert isinstance(catalogue, pd.DataFrame)
    assert catalogue.loc[0, "NORAD_CAT_ID"] == 25544
    assert str(request["period"]) == "1430--1450"
    assert request["current"] == "Y"
    assert request["decay"] is None
    assert request["orderby"] == "norad_cat_id"
    assert request["format"] == "csv"


def test_fetch_boxscore_returns_parsed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPACETRACK_USERNAME", "test-user")
    monkeypatch.setenv("SPACETRACK_PASSWORD", "test-password")
    expected = [{"OBJECT_TYPE": "PAYLOAD", "COUNT": "1"}]

    class FakeClient:
        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def boxscore(self) -> list[dict[str, str]]:
            return expected

    monkeypatch.setattr(spacetrack_client, "SpaceTrackClient", lambda **_: FakeClient())

    assert spacetrack_client.fetch_boxscore() == expected


def test_spacetrack_requires_both_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPACETRACK_USERNAME", "")
    monkeypatch.delenv("SPACETRACK_PASSWORD", raising=False)

    with pytest.raises(spacetrack_client.SpaceTrackCredentialsError):
        spacetrack_client.fetch_boxscore()


def test_fetch_nasa_ssc_observatories(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = {"observatories": [{"id": "iss", "name": "International Space Station"}]}

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return expected

    request = {}

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> Response:
        request.update(url=url, headers=headers, timeout=timeout)
        return Response()

    monkeypatch.setattr(nasa_ssc_client.httpx, "get", fake_get)

    assert nasa_ssc_client.fetch_observatories() == expected
    assert request["url"] == "https://sscweb.gsfc.nasa.gov/WS/sscr/2/observatories"
    assert request["headers"] == {"Accept": "application/json"}


def test_fetch_noaa_planetary_k_index(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = [{"time_tag": "2026-12-11T00:00:00", "Kp": 3.0}]

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict[str, Any]]:
            return expected

    monkeypatch.setattr(noaa_client.httpx, "get", lambda *_, **__: Response())

    assert noaa_client.fetch_planetary_k_index() == expected


def test_fetch_gfz_kpdata_passes_date_range_and_format(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_data = "2010 01 01 ...\n"
    request = {}

    class Response:
        text = expected_data

        def raise_for_status(self) -> None:
            return None

    def fake_get(url: str, *, params: dict[str, str], timeout: float) -> Response:
        request.update(url=url, params=params, timeout=timeout)
        return Response()

    monkeypatch.setattr(gfz_client.httpx, "get", fake_get)

    data = gfz_client.fetch_kp_data(date(2010, 1, 1), date(2026, 12, 11), "kp2")

    assert data == expected_data
    assert request["params"] == {
        "startdate": "2010-01-01",
        "enddate": "2026-12-11",
        "format": "kp2",
    }
