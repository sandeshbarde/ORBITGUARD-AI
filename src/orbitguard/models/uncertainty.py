"""Predictive uncertainty estimation for ORBITGUARD AI.

Separates total predictive uncertainty into:
- **Aleatoric uncertainty** (data/inherent noise): expected entropy across
  ensemble members ``E_m[H(p_m(y|x))]``.
- **Epistemic uncertainty** (model/knowledge uncertainty): mutual information /
  Jensen-Shannon divergence ``H(E_m[p_m(y|x)]) - E_m[H(p_m(y|x))]``, plus
  probability variance across members.

For single-point models (without member distributions), only total predictive
entropy is available; epistemic uncertainty is explicitly marked ``None`` rather
than fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


_EPS = 1e-12


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy (in nats) for binary probabilities ``p``."""
    p_clipped = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return -(p_clipped * np.log(p_clipped) + (1.0 - p_clipped) * np.log(1.0 - p_clipped))


@dataclass
class UncertaintyEstimate:
    """Container for per-sample predictive uncertainty estimates."""

    mean_proba: np.ndarray
    total_entropy: np.ndarray
    aleatoric_entropy: np.ndarray | None
    epistemic_mi: np.ndarray | None
    epistemic_std: np.ndarray | None

    def to_dict(self) -> dict[str, np.ndarray | None]:
        return {
            "mean_proba": self.mean_proba,
            "total_entropy": self.total_entropy,
            "aleatoric_entropy": self.aleatoric_entropy,
            "epistemic_mi": self.epistemic_mi,
            "epistemic_std": self.epistemic_std,
        }


def decompose_ensemble_uncertainty(member_probas: np.ndarray) -> UncertaintyEstimate:
    """Decompose ensemble member probabilities of shape (M, N) into aleatoric & epistemic.

    Args:
        member_probas: Array of shape ``(n_members, n_samples)`` containing
            positive-class probabilities ``P_m(y=1 | x)``.
    """
    probs = np.asarray(member_probas, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D array (n_members, n_samples), got {probs.shape}")

    mean_p = np.mean(probs, axis=0)
    total_ent = binary_entropy(mean_p)
    member_ents = binary_entropy(probs)
    aleatoric_ent = np.mean(member_ents, axis=0)
    epistemic_mi = np.maximum(0.0, total_ent - aleatoric_ent)
    epistemic_std = np.std(probs, axis=0)

    return UncertaintyEstimate(
        mean_proba=mean_p,
        total_entropy=total_ent,
        aleatoric_entropy=aleatoric_ent,
        epistemic_mi=epistemic_mi,
        epistemic_std=epistemic_std,
    )


def estimate_uncertainty(model: Any, X: np.ndarray) -> UncertaintyEstimate:
    """Estimate predictive uncertainty for any ORBITGUARD model.

    If ``model`` exposes ``predict_member_probas(X)`` (e.g., ``DeepEnsembleClassifier``),
    returns full aleatoric/epistemic decomposition. Otherwise, returns total
    predictive entropy only, with ``aleatoric_entropy=None`` and ``epistemic_mi=None``.
    """
    if hasattr(model, "predict_member_probas"):
        member_p = model.predict_member_probas(X)
        return decompose_ensemble_uncertainty(member_p)

    p1 = np.asarray(model.predict_positive_proba(X), dtype=np.float64)
    return UncertaintyEstimate(
        mean_proba=p1,
        total_entropy=binary_entropy(p1),
        aleatoric_entropy=None,
        epistemic_mi=None,
        epistemic_std=None,
    )
