# 3D Orbit & Conjunction Visualization

ORBITGUARD AI includes a Plotly-based 3D orbital and conjunction visualization engine in `src/orbitguard/visualization/`.

## Implemented Modules

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `earth_model.py` | `create_earth_surface_trace`, `create_equatorial_plane_trace`, `create_coordinate_axes_traces` | Renders 3D Earth sphere, equatorial reference plane, and ECI coordinate axes. |
| `coordinate_transforms.py` | `meters_to_km`, `km_to_meters`, `rtn_to_eci_rotation`, `keplerian_to_eci` | Unit conversions and RTN-to-ECI / Keplerian-to-ECI frame transformations. |
| `trajectory.py` | `PropagatedTrajectory`, `estimate_orbital_period_s`, `propagate_two_body` | Two-body orbital propagation for target and chaser trajectories. |
| `orbit_renderer.py` | `create_orbit_trace` | Renders 3D orbital paths. |
| `satellite_renderer.py` | `create_satellite_marker_trace`, `create_velocity_vector_trace` | Renders target/chaser markers and velocity vectors. |
| `uncertainty_visualizer.py` | `CovarianceAnalysis`, `analyze_covariance`, `create_covariance_ellipsoid_trace`, `create_principal_axes_traces` | Renders 3D position covariance ellipsoids and principal axes. |
| `visualization_data.py` | `ConjunctionVisualizationData`, `inspect_and_build_conjunction_data`, `create_synthetic_conjunction_data` | Validates orbital state availability and builds visualization payloads. |
| `conjunction_visualizer.py` | `ConjunctionVisualizer`, `build_conjunction_figure` | Assembles the complete interactive 3D Plotly figure. |

## Safety & Data Integrity

When full 3D orbital state vectors are unavailable in a CDM, `inspect_and_build_conjunction_data()` reports missing fields explicitly via `DataAvailabilityReport` rather than silently fabricating orbital elements.
