"""Covariance matrix validation and analysis for ESA Conjunction Data Messages.

Supports constructing 3x3 RTN position covariance matrices from ESA CDM
standard deviations (sigma_r, sigma_t, sigma_n) and correlation coefficients
(ct_r, cn_r, cn_t), and validating symmetry, positive-semidefiniteness (PSD),
and numerical conditioning.

Important Scope Notes:
    - ESA CDMs provide 3x3 position covariance components (sigmas + correlations)
      for target (`t_*`) and chaser (`c_*`), plus `t_position_covariance_det`
      and `c_position_covariance_det`.
    - Combining target and chaser covariances into a joint 3x3 collision
      covariance C_comb = C_t + C_c requires both covariances to be expressed
      in the SAME reference frame (e.g., inertial J2000 or a common encounter
      frame). In ESA CDMs, `t_*` and `c_*` are in each object's own RTN frame;
      therefore, direct summation C_t + C_c without frame rotation is an
      approximation and is explicitly documented as such.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CovarianceValidationResult:
    """Validation result for a covariance matrix.

    Attributes:
        is_valid: True if matrix is finite, square, symmetric, and PSD.
        is_finite: True if all entries are finite.
        is_symmetric: True if ||C - C^T||_max <= sym_tol.
        is_positive_semidefinite: True if min_eigenvalue >= -psd_tol.
        min_eigenvalue: Minimum eigenvalue of the symmetrized matrix.
        max_eigenvalue: Maximum eigenvalue of the symmetrized matrix.
        determinant: Matrix determinant.
        condition_number: Ratio max_eig / max(min_eig, eps) if PSD, else inf.
        message: Human-readable diagnostic message.
    """

    is_valid: bool
    is_finite: bool
    is_symmetric: bool
    is_positive_semidefinite: bool
    min_eigenvalue: float
    max_eigenvalue: float
    determinant: float
    condition_number: float
    message: str


def build_position_covariance_3x3(
    sigma_r: float,
    sigma_t: float,
    sigma_n: float,
    ct_r: float = 0.0,
    cn_r: float = 0.0,
    cn_t: float = 0.0,
) -> np.ndarray:
    """Construct a 3x3 RTN position covariance matrix from sigmas and correlations.

    Args:
        sigma_r: Radial position standard deviation (m), must be >= 0.
        sigma_t: Transverse position standard deviation (m), must be >= 0.
        sigma_n: Normal position standard deviation (m), must be >= 0.
        ct_r: Correlation coefficient between T and R in [-1, 1].
        cn_r: Correlation coefficient between N and R in [-1, 1].
        cn_t: Correlation coefficient between N and T in [-1, 1].

    Returns:
        3x3 numpy float64 symmetric covariance matrix.

    Raises:
        ValueError: If any input is non-finite, any sigma < 0, or any
            correlation is outside [-1, 1].
    """
    vals = np.array([sigma_r, sigma_t, sigma_n, ct_r, cn_r, cn_t], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError("Covariance inputs must all be finite.")
    if sigma_r < 0.0 or sigma_t < 0.0 or sigma_n < 0.0:
        raise ValueError("Standard deviations (sigma_r, sigma_t, sigma_n) must be >= 0.")
    for name, corr in (("ct_r", ct_r), ("cn_r", cn_r), ("cn_t", cn_t)):
        if corr < -1.0 or corr > 1.0:
            raise ValueError(f"Correlation {name}={corr} must be in [-1, 1].")

    cov_rt = ct_r * sigma_r * sigma_t
    cov_rn = cn_r * sigma_r * sigma_n
    cov_tn = cn_t * sigma_t * sigma_n

    cov = np.array(
        [
            [sigma_r ** 2, cov_rt, cov_rn],
            [cov_rt, sigma_t ** 2, cov_tn],
            [cov_rn, cov_tn, sigma_n ** 2],
        ],
        dtype=np.float64,
    )
    return cov


def check_symmetry(matrix: np.ndarray, tol: float = 1e-8) -> Tuple[bool, float]:
    """Check whether a square matrix is symmetric within tolerance.

    Args:
        matrix: 2D square numpy array.
        tol: Maximum allowed absolute asymmetry |C_ij - C_ji|.

    Returns:
        Tuple of (is_symmetric, max_asymmetry).

    Raises:
        ValueError: If matrix is not 2D square.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected 2D square matrix, got shape {arr.shape}.")
    max_asym = float(np.max(np.abs(arr - arr.T)))
    return max_asym <= tol, max_asym


def check_positive_semidefinite(
    matrix: np.ndarray,
    tol: float = 1e-10,
) -> Tuple[bool, np.ndarray]:
    """Check whether a symmetric matrix is positive-semidefinite (PSD).

    Uses `np.linalg.eigvalsh` on the symmetrized matrix 0.5 * (C + C^T).

    Args:
        matrix: 2D square numpy array.
        tol: Eigenvalue tolerance; eigenvalues >= -tol are treated as PSD.

    Returns:
        Tuple of (is_psd, sorted_eigenvalues_ascending).

    Raises:
        ValueError: If matrix is not 2D square or contains non-finite values.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected 2D square matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix contains non-finite values.")

    sym = 0.5 * (arr + arr.T)
    eigs = np.linalg.eigvalsh(sym)
    is_psd = bool(np.min(eigs) >= -tol)
    return is_psd, eigs


def validate_covariance_matrix(
    matrix: np.ndarray,
    sym_tol: float = 1e-8,
    psd_tol: float = 1e-10,
) -> CovarianceValidationResult:
    """Validate a covariance matrix for finiteness, symmetry, and PSD.

    Args:
        matrix: 2D square covariance matrix.
        sym_tol: Symmetry tolerance.
        psd_tol: Positive-semidefinite eigenvalue tolerance.

    Returns:
        CovarianceValidationResult with full diagnostics.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return CovarianceValidationResult(
            is_valid=False,
            is_finite=False,
            is_symmetric=False,
            is_positive_semidefinite=False,
            min_eigenvalue=float("nan"),
            max_eigenvalue=float("nan"),
            determinant=float("nan"),
            condition_number=float("inf"),
            message=f"Matrix is not square: shape={arr.shape}",
        )

    is_finite = bool(np.all(np.isfinite(arr)))
    if not is_finite:
        return CovarianceValidationResult(
            is_valid=False,
            is_finite=False,
            is_symmetric=False,
            is_positive_semidefinite=False,
            min_eigenvalue=float("nan"),
            max_eigenvalue=float("nan"),
            determinant=float("nan"),
            condition_number=float("inf"),
            message="Matrix contains NaN or Inf values.",
        )

    is_sym, max_asym = check_symmetry(arr, tol=sym_tol)
    is_psd, eigs = check_positive_semidefinite(arr, tol=psd_tol)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    det = float(np.linalg.det(0.5 * (arr + arr.T)))

    if is_psd and max_eig > 0.0:
        cond = float(max_eig / max(min_eig, 1e-15))
    else:
        cond = float("inf")

    is_valid = is_finite and is_sym and is_psd
    if is_valid:
        msg = "Valid symmetric positive-semidefinite covariance matrix."
    else:
        reasons = []
        if not is_sym:
            reasons.append(f"asymmetric (max_diff={max_asym:.3e})")
        if not is_psd:
            reasons.append(f"not PSD (min_eig={min_eig:.3e})")
        msg = "Invalid covariance matrix: " + ", ".join(reasons)

    return CovarianceValidationResult(
        is_valid=is_valid,
        is_finite=is_finite,
        is_symmetric=is_sym,
        is_positive_semidefinite=is_psd,
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        determinant=det,
        condition_number=cond,
        message=msg,
    )


def compute_covariance_metrics(
    matrix: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute scalar summary metrics for a 3x3 covariance matrix.

    Args:
        matrix: 2D square covariance matrix.
        eps: Small floor for safe log-determinant and condition number.

    Returns:
        Dictionary with trace, determinant, log_det, min_eigenvalue,
        max_eigenvalue, condition_number, and anisotropy_ratio.
    """
    val = validate_covariance_matrix(matrix)
    sym = 0.5 * (np.asarray(matrix, dtype=np.float64) + np.asarray(matrix, dtype=np.float64).T)
    trace = float(np.trace(sym))
    log_det = float(np.log(max(val.determinant, eps)))
    anisotropy = float(val.max_eigenvalue / max(val.min_eigenvalue, eps)) if val.max_eigenvalue > 0 else 0.0

    return {
        "trace": trace,
        "determinant": val.determinant,
        "log_det": log_det,
        "min_eigenvalue": val.min_eigenvalue,
        "max_eigenvalue": val.max_eigenvalue,
        "condition_number": val.condition_number,
        "anisotropy_ratio": anisotropy,
    }
