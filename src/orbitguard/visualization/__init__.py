"""OrbitGuard AI 3D Satellite Orbit & Conjunction Visualization Engine."""

from .conjunction_visualizer import ConjunctionVisualizer, build_conjunction_figure
from .coordinate_transforms import (
    HAS_ASTROPY,
    MU_EARTH_KM3_S2,
    keplerian_to_eci,
    km_to_meters,
    meters_to_km,
    rtn_to_eci_rotation,
)
from .earth_model import (
    EARTH_RADIUS_KM,
    create_coordinate_axes_traces,
    create_earth_surface_trace,
    create_equatorial_plane_trace,
)
from .orbit_renderer import create_orbit_trace
from .satellite_renderer import create_satellite_marker_trace, create_velocity_vector_trace
from .trajectory import PropagatedTrajectory, estimate_orbital_period_s, propagate_two_body
from .uncertainty_visualizer import (
    CovarianceAnalysis,
    analyze_covariance,
    create_covariance_ellipsoid_trace,
    create_principal_axes_traces,
)
from .visualization_data import (
    ConjunctionVisualizationData,
    DataAvailabilityReport,
    DistanceUnit,
    OrbitalState,
    ReferenceFrame,
    create_synthetic_conjunction_data,
    inspect_and_build_conjunction_data,
)

__all__ = [
    "ConjunctionVisualizer",
    "build_conjunction_figure",
    "HAS_ASTROPY",
    "MU_EARTH_KM3_S2",
    "keplerian_to_eci",
    "km_to_meters",
    "meters_to_km",
    "rtn_to_eci_rotation",
    "EARTH_RADIUS_KM",
    "create_coordinate_axes_traces",
    "create_earth_surface_trace",
    "create_equatorial_plane_trace",
    "create_orbit_trace",
    "create_satellite_marker_trace",
    "create_velocity_vector_trace",
    "PropagatedTrajectory",
    "estimate_orbital_period_s",
    "propagate_two_body",
    "CovarianceAnalysis",
    "analyze_covariance",
    "create_covariance_ellipsoid_trace",
    "create_principal_axes_traces",
    "ConjunctionVisualizationData",
    "DataAvailabilityReport",
    "DistanceUnit",
    "OrbitalState",
    "ReferenceFrame",
    "create_synthetic_conjunction_data",
    "inspect_and_build_conjunction_data",
]
