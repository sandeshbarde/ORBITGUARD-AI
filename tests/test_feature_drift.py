"""Unit tests for orbitguard.ood.feature_drift."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orbitguard.ood.feature_drift import compute_feature_drift_report, compute_ks_test, compute_psi


def test_psi_and_ks_test() -> None:
    """PSI and KS test detect distribution shift."""
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=200)
    same = rng.normal(loc=0.0, scale=1.0, size=200)
    shifted = rng.normal(loc=3.0, scale=1.0, size=200)

    assert compute_psi(ref, same) < compute_psi(ref, shifted)
    ks_stat, p_val = compute_ks_test(ref, shifted)
    assert ks_stat > 0.5
    assert p_val < 0.01


def test_compute_feature_drift_report() -> None:
    """compute_feature_drift_report returns per-feature drift DataFrame."""
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    cur_df = pd.DataFrame({"a": rng.normal(loc=2.0, size=100), "b": rng.normal(size=100)})

    report = compute_feature_drift_report(ref_df, cur_df)
    assert len(report) == 2
