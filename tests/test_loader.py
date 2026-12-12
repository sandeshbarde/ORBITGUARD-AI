"""Unit tests for orbitguard.data.loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from orbitguard.data.loader import load_cdm_dataset


def test_load_cdm_dataset_from_synthetic_csv(tmp_path: Path) -> None:
    """Loading a valid synthetic CSV returns expected DataFrame."""
    csv_path = tmp_path / "synthetic_cdm.csv"
    df_in = pd.DataFrame(
        {
            "event_id": [1, 1, 2],
            "time_to_tca": [5.0, 3.0, 2.0],
            "miss_distance": [1000.0, 950.0, 500.0],
            "risk": [-6.5, -6.2, -5.0],
        }
    )
    df_in.to_csv(csv_path, index=False)

    df_out = load_cdm_dataset(csv_path)
    assert len(df_out) == 3
    assert list(df_out.columns) == ["event_id", "time_to_tca", "miss_distance", "risk"]


def test_load_cdm_dataset_nrows(tmp_path: Path) -> None:
    """nrows parameter limits the number of loaded rows."""
    csv_path = tmp_path / "multi_row.csv"
    pd.DataFrame({"event_id": range(10), "risk": [-5.0] * 10}).to_csv(csv_path, index=False)

    df_out = load_cdm_dataset(csv_path, nrows=4)
    assert len(df_out) == 4


def test_load_cdm_dataset_missing_file_raises(tmp_path: Path) -> None:
    """Nonexistent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_cdm_dataset(tmp_path / "does_not_exist.csv")


def test_load_cdm_dataset_empty_file_raises(tmp_path: Path) -> None:
    """Empty CSV file raises ValueError."""
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=["event_id", "risk"]).to_csv(empty_csv, index=False)

    with pytest.raises(ValueError, match="empty"):
        load_cdm_dataset(empty_csv)


def test_load_workspace_test_data_sample() -> None:
    """Workspace test_data.csv loads cleanly when present."""
    df = load_cdm_dataset("test_data.csv", nrows=10)
    assert len(df) == 10
    assert "event_id" in df.columns
    assert "risk" in df.columns
