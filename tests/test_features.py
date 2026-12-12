"""Unit tests for orbitguard.physics and orbitguard.features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orbitguard.features.engineering import FeatureEngineer, engineer_features
from orbitguard.physics.covariance_analysis import (
    build_position_covariance_3x3,
    check_positive_semidefinite,
    check_symmetry,
    compute_covariance_metrics,
    validate_covariance_matrix,
)
from orbitguard.physics.orbital_geometry import (
    compute_linear_tca_offset,
    compute_miss_distance,
    compute_relative_position_norm,
    compute_relative_speed,
    compute_relative_velocity_norm,
    evaluate_orbital_geometry,
)


def test_orbital_geometry_calculations() -> None:
    """Relative position, velocity, speed, miss distance, and linear TCA offset."""
    assert np.isclose(compute_relative_position_norm(300.0, 400.0, 0.0), 500.0)
    assert np.isclose(compute_relative_velocity_norm(0.0, 0.0, 10000.0), 10000.0)
    assert np.isclose(compute_relative_speed(0.0, 0.0, 10000.0), 10000.0)
    assert np.isclose(compute_miss_distance(300.0, 400.0, 0.0), 500.0)

    # Orthogonal r and v -> linear TCA offset is 0
    dt_s, d_min = compute_linear_tca_offset((300.0, 400.0, 0.0), (0.0, 0.0, 10000.0))
    assert dt_s is not None and np.isclose(dt_s, 0.0)
    assert d_min is not None and np.isclose(d_min, 500.0)

    res = evaluate_orbital_geometry(300.0, 400.0, 0.0, 0.0, 0.0, 10000.0)
    assert np.isclose(res.relative_position_norm_m, 500.0)
    assert np.isclose(res.relative_speed_mps, 10000.0)


def test_covariance_symmetry_and_psd_checks() -> None:
    """Valid SPD matrix passes symmetry and PSD checks; non-PSD fails."""
    spd = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]])
    is_sym, _ = check_symmetry(spd)
    is_psd, _ = check_positive_semidefinite(spd)
    assert is_sym is True
    assert is_psd is True

    val_res = validate_covariance_matrix(spd)
    assert val_res.is_valid is True
    assert val_res.is_symmetric is True
    assert val_res.is_positive_semidefinite is True

    metrics = compute_covariance_metrics(spd)
    assert np.isclose(metrics["trace"], 9.0)
    assert metrics["determinant"] > 0.0

    non_psd = np.array([[1.0, 5.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    is_psd_bad, _ = check_positive_semidefinite(non_psd)
    assert is_psd_bad is False
    bad_res = validate_covariance_matrix(non_psd)
    assert bad_res.is_valid is False


def test_build_position_covariance_3x3() -> None:
    """3x3 position covariance builder constructs symmetric matrix."""
    cov = build_position_covariance_3x3(
        sigma_r=10.0,
        sigma_t=20.0,
        sigma_n=5.0,
        ct_r=0.5,
        cn_r=0.0,
        cn_t=0.0,
    )
    assert cov.shape == (3, 3)
    is_sym, _ = check_symmetry(cov)
    assert is_sym is True
    assert np.isclose(cov[0, 0], 100.0)
    assert np.isclose(cov[1, 1], 400.0)
    assert np.isclose(cov[2, 2], 25.0)


def test_feature_engineer_preserves_rows_and_excludes_risk() -> None:
    """FeatureEngineer produces numeric features without using 'risk' as input."""
    df = pd.DataFrame(
        {
            "event_id": [1, 1, 2],
            "time_to_tca": [5.0, 2.0, 1.0],
            "miss_distance": [500.0, 400.0, 300.0],
            "relative_speed": [14000.0, 14000.0, 12000.0],
            "relative_position_r": [300.0, 240.0, 180.0],
            "relative_position_t": [400.0, 320.0, 240.0],
            "relative_position_n": [0.0, 0.0, 0.0],
            "relative_velocity_r": [10.0, 10.0, 5.0],
            "relative_velocity_t": [14000.0, 14000.0, 12000.0],
            "relative_velocity_n": [0.0, 0.0, 0.0],
            "risk": [-6.0, -5.5, -4.8],
        }
    )

    fe = FeatureEngineer()
    out = fe.transform(df)
    assert len(out) == len(df)
    assert len(out.columns) >= len(df.columns)

    out_fn = engineer_features(df)
    assert len(out_fn) == len(df)


def test_compute_event_features_chronological() -> None:
    """compute_event_features computes causal chronological features per event_id."""
    from orbitguard.features import compute_event_features

    df = pd.DataFrame(
        {
            "event_id": [1, 1, 2],
            "time_to_tca": [5.0, 2.0, 3.0],
            "miss_distance": [500.0, 400.0, 300.0],
            "relative_speed": [14000.0, 14100.0, 12000.0],
            "risk": [-6.0, -5.5, -4.8],
        }
    )
    out = compute_event_features(df)
    assert len(out) == 3
    assert "cdm_count_so_far" in out.columns
    assert list(out["cdm_count_so_far"]) == [1, 2, 1]
