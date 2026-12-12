"""Unit tests for orbitguard.data.loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from orbitguard.data.loader import load_cdm_dataset
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_load_cdm_dataset_csv(tmp_path: Path) -> None:
    df = make_synthetic_cdm_df(n_events=5, cdms_per_event=3)
    csv_path = tmp_path / "synthetic_cdm.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_cdm_dataset(csv_path)
    assert isinstance(loaded, pd.DataFrame)
    assert len(loaded) == len(df)
    assert list(loaded.columns) == list(df.columns)


def test_load_cdm_dataset_nrows(tmp_path: Path) -> None:
    df = make_synthetic_cdm_df(n_events=5, cdms_per_event=4)
    csv_path = tmp_path / "synthetic_cdm.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_cdm_dataset(csv_path, nrows=6)
    assert len(loaded) == 6


def test_load_cdm_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cdm_dataset(tmp_path / "does_not_exist.csv")
