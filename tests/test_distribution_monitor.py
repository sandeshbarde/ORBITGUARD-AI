"""Unit tests for orbitguard.ood.distribution_monitor."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orbitguard.ood.distribution_monitor import DistributionMonitor


def test_distribution_monitor() -> None:
    """DistributionMonitor fits on reference data and monitors new batches."""
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame({"f1": rng.normal(size=100), "f2": rng.normal(size=100)})
    cur_df = pd.DataFrame({"f1": rng.normal(loc=2.5, size=50), "f2": rng.normal(size=50)})

    monitor = DistributionMonitor()
    summary = monitor.evaluate_shift(ref_df, cur_df)
    assert isinstance(summary, dict)
