"""Tests for visualization data preparation, missing orbital info, and covariance validation."""

import numpy as np
import plotly.graph_objects as go

from orbitguard.visualization import (
    ConjunctionVisualizer,
    analyze_covariance,
    build_conjunction_figure,
    create_synthetic_conjunction_data,
    inspect_and_build_conjunction_data,
)


def test_missing_orbital_info_falls_back_to_synthetic():
    data = inspect_and_build_conjunction_data(None)
    assert data.is_synthetic is True
    assert data.availability.is_synthetic_fallback is True
    assert any("SYNTHETIC" in w.upper() for w in data.availability.warnings)

    # ESA CDM record without 3D state vectors
    cdm_only = {"event_id": 123, "miss_distance": 1500.0, "time_to_tca": 2.5}
    data2 = inspect_and_build_conjunction_data(cdm_only)
    assert data2.is_synthetic is True

    fig = build_conjunction_figure(cdm_only)
    assert isinstance(fig, go.Figure)
    assert "SYNTHETIC" in (fig.layout.title.text or "").upper()


def test_real_state_vectors_not_marked_synthetic():
    record = {
        "event_id": "EVT-42",
        "target_position": [6928.0, 0.0, 0.0],
        "target_velocity": [0.0, 7.58, 0.0],
        "chaser_position": [6929.0, 0.5, 0.0],
        "chaser_velocity": [0.0, 7.57, 0.1],
        "miss_distance_km": 1.118,
    }
    data = inspect_and_build_conjunction_data(record)
    assert data.is_synthetic is False
    assert data.target is not None
    assert data.chaser is not None
    assert data.availability.has_target_position is True
    assert data.availability.has_chaser_position is True

    viz = ConjunctionVisualizer(earth_resolution=18, orbit_points=40)
    fig = viz.build_figure(data)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0
    assert "SYNTHETIC" not in (fig.layout.title.text or "").upper()


def test_invalid_covariance_inputs():
    assert analyze_covariance(None) is None
    assert analyze_covariance(np.eye(2)) is None
    assert analyze_covariance(np.array([[np.nan, 0, 0], [0, 1, 0], [0, 0, 1]])) is None
    neg_analysis = analyze_covariance(np.diag([-1.0, 1.0, 1.0]))
    assert neg_analysis is not None
    assert neg_analysis.is_valid is False

    valid_cov = np.diag([0.04, 0.09, 0.01])
    analysis = analyze_covariance(valid_cov)
    assert analysis is not None
    assert analysis.is_valid is True
    assert np.allclose(sorted(analysis.eigenvalues), [0.01, 0.04, 0.09])
    assert np.allclose(sorted(analysis.sigma_axes_km), [0.1, 0.2, 0.3])


def test_synthetic_conjunction_data_explicit_label():
    synth = create_synthetic_conjunction_data(miss_distance_km=2.0, altitude_km=600.0)
    assert synth.is_synthetic is True
    assert synth.miss_distance_km == 2.0
