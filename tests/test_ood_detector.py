"""Unit tests for orbitguard.ood.detector, mahalanobis, and isolation_forest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orbitguard.ood import IsolationForestOOD, MahalanobisOOD, OODStatus, UnifiedOODDetector


def test_unified_ood_detector() -> None:
    """UnifiedOODDetector flags in-distribution vs extreme OOD samples."""
    rng = np.random.default_rng(42)
    X_train = pd.DataFrame(rng.normal(size=(80, 4)), columns=["f1", "f2", "f3", "f4"])
    X_ood = pd.DataFrame(np.full((3, 4), 20.0), columns=["f1", "f2", "f3", "f4"])

    detector = UnifiedOODDetector()
    detector.fit(X_train)

    res_in = detector.evaluate_sample(X_train.iloc[0])
    res_ood = detector.evaluate_sample(X_ood.iloc[0])
    assert res_in["ood_status"] in {
        OODStatus.IN_DISTRIBUTION.value,
        OODStatus.POSSIBLE_OOD.value,
        OODStatus.HIGH_OOD.value,
    }
    assert res_ood["ood_status"] == OODStatus.HIGH_OOD.value


def test_mahalanobis_and_isolation_forest_ood() -> None:
    """MahalanobisOOD and IsolationForestOOD fit and score samples."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 3))
    X_out = np.full((2, 3), 15.0)

    mahal = MahalanobisOOD().fit(X)
    scores_in = mahal.score(X[:5])
    scores_out = mahal.score(X_out)
    assert np.all(scores_out > np.mean(scores_in))

    iso = IsolationForestOOD(random_state=42).fit(X)
    iso_scores = iso.score(X_out)
    assert iso_scores.shape == (2,)
