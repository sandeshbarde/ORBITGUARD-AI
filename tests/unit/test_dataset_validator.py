"""Unit tests for orbitguard.data.validator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orbitguard.data.validator import REQUIRED_CORE_COLUMNS, ValidationResult, validate_cdm_dataframe
from tests.fixtures.synthetic_cdm import make_synthetic_cdm_df


def test_validate_cdm_dataframe_valid() -> None:
    df = make_synthetic_cdm_df(n_events=6, cdms_per_event=3)
    result = validate_cdm_dataframe(df)
    assert isinstance(result, ValidationResult)
    assert result.is_valid is True
    assert result.n_rows == 18
    assert result.n_unique_events == 6
    assert result.missing_required_columns == []
    assert result.errors == []


def test_validate_cdm_dataframe_missing_required_column() -> None:
    df = make_synthetic_cdm_df(n_events=4, cdms_per_event=2).drop(columns=["miss_distance"])
    result = validate_cdm_dataframe(df)
    assert result.is_valid is False
    assert "miss_distance" in result.missing_required_columns


def test_validate_cdm_dataframe_empty() -> None:
    empty_df = pd.DataFrame(columns=list(REQUIRED_CORE_COLUMNS))
    result = validate_cdm_dataframe(empty_df)
    assert result.is_valid is False
    assert result.n_rows == 0


def test_validate_cdm_dataframe_detects_nulls_and_inf() -> None:
    df = make_synthetic_cdm_df(n_events=4, cdms_per_event=2, include_nulls=True)
    df.loc[0, "relative_speed"] = np.inf
    result = validate_cdm_dataframe(df)
    assert result.is_valid is True
    assert "t_sigma_t" in result.columns_with_nulls
    assert "relative_speed" in result.columns_with_inf
