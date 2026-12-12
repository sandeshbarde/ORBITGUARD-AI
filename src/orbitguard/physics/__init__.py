"""Physics-based orbital geometry and covariance analysis for ORBITGUARD AI."""

from orbitguard.physics.covariance_analysis import (
    CovarianceValidationResult,
    build_position_covariance_3x3,
    check_positive_semidefinite,
    check_symmetry,
    compute_covariance_metrics,
    validate_covariance_matrix,
)
from orbitguard.physics.orbital_geometry import (
    OrbitalGeometryResult,
    compute_linear_tca_offset,
    compute_miss_distance,
    compute_relative_position_norm,
    compute_relative_speed,
    compute_relative_velocity_norm,
    evaluate_orbital_geometry,
)

__all__ = [
    "CovarianceValidationResult",
    "OrbitalGeometryResult",
    "build_position_covariance_3x3",
    "check_positive_semidefinite",
    "check_symmetry",
    "compute_covariance_metrics",
    "compute_linear_tca_offset",
    "compute_miss_distance",
    "compute_relative_position_norm",
    "compute_relative_speed",
    "compute_relative_velocity_norm",
    "evaluate_orbital_geometry",
    "validate_covariance_matrix",
]
