"""3D covariance uncertainty ellipsoid and principal-axis eigenvalue visualization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import plotly.graph_objects as go


@dataclass(frozen=True)
class CovarianceAnalysis:
    """Eigenvalue decomposition of a 3x3 position covariance matrix."""

    eigenvalues: np.ndarray  # shape (3,), sorted descending
    eigenvectors: np.ndarray  # shape (3, 3), columns are unit eigenvectors
    sigma_axes_km: np.ndarray  # shape (3,), 1-sigma semi-axes in km
    is_valid: bool


def analyze_covariance(cov_km2: np.ndarray) -> Optional[CovarianceAnalysis]:
    """Validate a 3x3 covariance matrix and compute eigenvalues/eigenvectors."""
    if cov_km2 is None:
        return None
    cov = np.asarray(cov_km2, dtype=np.float64)
    if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
        return None

    cov_sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)

    # Sort descending
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Must be positive semi-definite (allow tiny numerical noise)
    if np.any(eigvals < -1e-12):
        return CovarianceAnalysis(
            eigenvalues=eigvals,
            eigenvectors=eigvecs,
            sigma_axes_km=np.zeros(3, dtype=np.float64),
            is_valid=False,
        )

    eigvals_clipped = np.maximum(eigvals, 0.0)
    return CovarianceAnalysis(
        eigenvalues=eigvals_clipped,
        eigenvectors=eigvecs,
        sigma_axes_km=np.sqrt(eigvals_clipped),
        is_valid=True,
    )


def create_covariance_ellipsoid_trace(
    center_km: np.ndarray,
    cov_km2: np.ndarray,
    name: str = "Uncertainty Ellipsoid",
    n_sigma: float = 3.0,
    visual_scale: float = 1.0,
    color: str = "#f59e0b",
    opacity: float = 0.28,
    resolution: int = 20,
) -> Optional[go.Surface]:
    """Create a 3D Plotly Surface trace for a n-sigma covariance ellipsoid."""
    analysis = analyze_covariance(cov_km2)
    if analysis is None or not analysis.is_valid:
        return None

    radii = analysis.sigma_axes_km * float(n_sigma) * float(visual_scale)
    if np.all(radii <= 0.0):
        return None

    u = np.linspace(0.0, 2.0 * np.pi, resolution)
    v = np.linspace(0.0, np.pi, max(10, resolution // 2))
    uu, vv = np.meshgrid(u, v)

    # Unit sphere points
    sx = np.cos(uu) * np.sin(vv)
    sy = np.sin(uu) * np.sin(vv)
    sz = np.cos(vv)

    # Scale by semi-axes and rotate by eigenvectors
    local = np.stack((radii[0] * sx, radii[1] * sy, radii[2] * sz), axis=0)  # (3, H, W)
    rotated = np.einsum("ij,jhw->ihw", analysis.eigenvectors, local)

    c = np.asarray(center_km, dtype=np.float64).reshape(3)
    x = rotated[0] + c[0]
    y = rotated[1] + c[1]
    z = rotated[2] + c[2]

    scale_note = f" (visual x{visual_scale:.0f})" if visual_scale != 1.0 else ""
    return go.Surface(
        x=x,
        y=y,
        z=z,
        colorscale=[[0.0, color], [1.0, color]],
        showscale=False,
        opacity=opacity,
        name=f"{name} ({n_sigma:.0f}σ{scale_note})",
        hoverinfo="name",
    )


def create_principal_axes_traces(
    center_km: np.ndarray,
    cov_km2: np.ndarray,
    name: str = "Principal Axes",
    n_sigma: float = 3.0,
    visual_scale: float = 1.0,
    color: str = "#fbbf24",
) -> List[go.Scatter3d]:
    """Create 3D line traces for the 3 principal axes of the covariance ellipsoid."""
    analysis = analyze_covariance(cov_km2)
    if analysis is None or not analysis.is_valid:
        return []

    c = np.asarray(center_km, dtype=np.float64).reshape(3)
    radii = analysis.sigma_axes_km * float(n_sigma) * float(visual_scale)
    traces: List[go.Scatter3d] = []
    for i in range(3):
        if radii[i] <= 0.0:
            continue
        vec = analysis.eigenvectors[:, i] * radii[i]
        p0 = c - vec
        p1 = c + vec
        traces.append(
            go.Scatter3d(
                x=[p0[0], p1[0]],
                y=[p0[1], p1[1]],
                z=[p0[2], p1[2]],
                mode="lines",
                line=dict(color=color, width=2),
                name=f"{name} λ{i+1}",
                showlegend=(i == 0),
                hoverinfo="name",
            )
        )
    return traces
