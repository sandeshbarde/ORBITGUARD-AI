"""Unit tests for orbitguard.ood.detector."""

from __future__ import annotations

import numpy as np

from orbitguard.ood.detector import OODStatus, UnifiedOODDetector


def test_unified_ood_detector_flags_outlier() -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(80, 4))
    X_in = rng.normal(0.0, 0.5, size=(5, 4))
    X_out = np.full((3, 4), 25.0)

    detector = UnifiedOODDetector()
    detector.fit(X_train, feature_names=["f0", "f1", "f2", "f3"])
    assert detector.is_fitted is True

    res_in = detector.evaluate_sample(X_in[0])
    res_out = detector.evaluate_sample(X_out[0])
    assert res_in["ood_status"] in {OODStatus.IN_DISTRIBUTION.value, OODStatus.POSSIBLE_OOD.value}
    assert res_out["ood_status"] == OODStatus.HIGH_OOD.value
