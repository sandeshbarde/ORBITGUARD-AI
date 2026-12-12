"""Epistemic (model) uncertainty estimation utilities."""

from __future__ import annotations

import numpy as np


def compute_ensemble_epistemic_std(member_predictions: np.ndarray) -> np.ndarray:
    """Compute epistemic standard deviation across ensemble members (M, N)."""
    preds = np.asarray(member_predictions, dtype=np.float64)
    if preds.ndim != 2:
        raise ValueError(f"Expected 2D array (n_members, n_samples), got {preds.shape}")
    return np.std(preds, axis=0)


def compute_bayesian_epistemic_std(
    total_std: np.ndarray, aleatoric_std: float | np.ndarray
) -> np.ndarray:
    """Compute epistemic std from total and aleatoric std: sqrt(max(0, total^2 - aleatoric^2))."""
    tot_var = np.asarray(total_std, dtype=np.float64) ** 2
    alea_var = np.asarray(aleatoric_std, dtype=np.float64) ** 2
    return np.sqrt(np.maximum(0.0, tot_var - alea_var))
