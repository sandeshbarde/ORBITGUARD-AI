"""Interactive 3D satellite orbit & conjunction visualization engine."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Union
import numpy as np
import plotly.graph_objects as go

from .earth_model import (
    EARTH_RADIUS_KM,
    create_coordinate_axes_traces,
    create_earth_surface_trace,
    create_equatorial_plane_trace,
)
from .orbit_renderer import create_orbit_trace
from .satellite_renderer import create_satellite_marker_trace, create_velocity_vector_trace
from .trajectory import propagate_two_body
from .uncertainty_visualizer import (
    create_covariance_ellipsoid_trace,
    create_principal_axes_traces,
)
from .visualization_data import (
    ConjunctionVisualizationData,
    inspect_and_build_conjunction_data,
)


class ConjunctionVisualizer:
    """Builds interactive 3D Plotly conjunction figures from validated orbital data."""

    def __init__(
        self,
        earth_resolution: int = 36,
        orbit_points: int = 180,
        covariance_sigma: float = 3.0,
        covariance_visual_scale: float = 200.0,
    ) -> None:
        self.earth_resolution = earth_resolution
        self.orbit_points = orbit_points
        self.covariance_sigma = covariance_sigma
        self.covariance_visual_scale = covariance_visual_scale

    def build_figure(
        self,
        data: ConjunctionVisualizationData,
        show_earth: bool = True,
        show_equatorial_plane: bool = True,
        show_axes: bool = True,
        show_orbits: bool = True,
        show_velocity_vectors: bool = True,
        show_covariance: bool = True,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Assemble the complete 3D Plotly figure for a conjunction event."""
        fig = go.Figure()

        r_t = data.target.position_km
        r_c = data.chaser.position_km
        max_r = max(
            EARTH_RADIUS_KM * 1.35,
            float(np.linalg.norm(r_t)) * 1.2,
            float(np.linalg.norm(r_c)) * 1.2,
        )

        if show_earth:
            fig.add_trace(create_earth_surface_trace(resolution=self.earth_resolution))

        if show_equatorial_plane:
            fig.add_trace(create_equatorial_plane_trace(max_radius_km=max_r))

        if show_axes:
            for ax_trace in create_coordinate_axes_traces(
                axis_length_km=max_r, frame_label=data.target.frame.value
            ):
                fig.add_trace(ax_trace)

        if show_orbits:
            if data.target.velocity_km_s is not None:
                traj_t = propagate_two_body(
                    r_t, data.target.velocity_km_s, num_points=self.orbit_points
                )
                fig.add_trace(
                    create_orbit_trace(traj_t, data.target.name, color="#38bdf8", dash="solid")
                )
            if data.chaser.velocity_km_s is not None:
                traj_c = propagate_two_body(
                    r_c, data.chaser.velocity_km_s, num_points=self.orbit_points
                )
                fig.add_trace(
                    create_orbit_trace(traj_c, data.chaser.name, color="#f43f5e", dash="solid")
                )

        # Satellite markers
        fig.add_trace(
            create_satellite_marker_trace(data.target, color="#38bdf8", symbol="circle", size=7)
        )
        fig.add_trace(
            create_satellite_marker_trace(data.chaser, color="#f43f5e", symbol="diamond", size=7)
        )

        # Velocity vectors
        if show_velocity_vectors:
            vt_trace = create_velocity_vector_trace(data.target, color="#7dd3fc")
            if vt_trace is not None:
                fig.add_trace(vt_trace)
            vc_trace = create_velocity_vector_trace(data.chaser, color="#fda4af")
            if vc_trace is not None:
                fig.add_trace(vc_trace)

        # Miss-distance line & TCA / Closest Approach marker
        fig.add_trace(
            go.Scatter3d(
                x=[r_t[0], r_c[0]],
                y=[r_t[1], r_c[1]],
                z=[r_t[2], r_c[2]],
                mode="lines",
                line=dict(color="#facc15", width=5),
                name=f"Miss Distance ({data.miss_distance_km:.3f} km)"
                if data.miss_distance_km is not None
                else "Miss Distance",
                hoverinfo="name",
            )
        )

        tca_mid = 0.5 * (r_t + r_c)
        tca_label = f"TCA ({data.tca_utc})" if data.tca_utc else "TCA / Closest Approach"
        fig.add_trace(
            go.Scatter3d(
                x=[tca_mid[0]],
                y=[tca_mid[1]],
                z=[tca_mid[2]],
                mode="markers+text",
                marker=dict(size=6, color="#facc15", symbol="x"),
                text=["TCA"],
                textposition="bottom center",
                textfont=dict(size=10, color="#facc15"),
                name=tca_label,
                hoverinfo="name",
            )
        )

        # Relative velocity vector at TCA midpoint
        if data.target.velocity_km_s is not None and data.chaser.velocity_km_s is not None:
            v_rel = data.chaser.velocity_km_s - data.target.velocity_km_s
            v_rel_end = tca_mid + v_rel * 80.0
            rel_speed = float(np.linalg.norm(v_rel))
            fig.add_trace(
                go.Scatter3d(
                    x=[tca_mid[0], v_rel_end[0]],
                    y=[tca_mid[1], v_rel_end[1]],
                    z=[tca_mid[2], v_rel_end[2]],
                    mode="lines",
                    line=dict(color="#a855f7", width=4, dash="dot"),
                    name=f"Relative Velocity ({rel_speed:.2f} km/s)",
                    hoverinfo="name",
                )
            )

        # Covariance uncertainty ellipsoids & principal axes
        if show_covariance:
            for sat_state, ell_color, ax_color in (
                (data.target, "#38bdf8", "#bae6fd"),
                (data.chaser, "#f59e0b", "#fde68a"),
            ):
                if sat_state.covariance_km2 is not None:
                    ell = create_covariance_ellipsoid_trace(
                        sat_state.position_km,
                        sat_state.covariance_km2,
                        name=f"{sat_state.name} Uncertainty",
                        n_sigma=self.covariance_sigma,
                        visual_scale=self.covariance_visual_scale,
                        color=ell_color,
                    )
                    if ell is not None:
                        fig.add_trace(ell)
                    for ax in create_principal_axes_traces(
                        sat_state.position_km,
                        sat_state.covariance_km2,
                        name=f"{sat_state.name} Principal Axes",
                        n_sigma=self.covariance_sigma,
                        visual_scale=self.covariance_visual_scale,
                        color=ax_color,
                    ):
                        fig.add_trace(ax)

        # Title & synthetic data badge
        if title is None:
            prefix = "[SYNTHETIC ILLUSTRATIVE DATA] " if data.is_synthetic else ""
            title = f"{prefix}3D Conjunction Geometry ({data.target.frame.value})"

        fig.update_layout(
            title=dict(text=title, font=dict(color="#f8fafc", size=15)),
            paper_bgcolor="#020617",
            plot_bgcolor="#020617",
            font=dict(color="#e2e8f0"),
            legend=dict(
                bgcolor="rgba(15, 23, 42, 0.75)",
                bordercolor="rgba(148, 163, 184, 0.25)",
                borderwidth=1,
            ),
            scene=dict(
                xaxis=dict(
                    title="X (km)",
                    backgroundcolor="#020617",
                    gridcolor="rgba(148,163,184,0.15)",
                    zerolinecolor="rgba(148,163,184,0.3)",
                ),
                yaxis=dict(
                    title="Y (km)",
                    backgroundcolor="#020617",
                    gridcolor="rgba(148,163,184,0.15)",
                    zerolinecolor="rgba(148,163,184,0.3)",
                ),
                zaxis=dict(
                    title="Z (km)",
                    backgroundcolor="#020617",
                    gridcolor="rgba(148,163,184,0.15)",
                    zerolinecolor="rgba(148,163,184,0.3)",
                ),
                aspectmode="data",
            ),
            margin=dict(l=0, r=0, t=48, b=0),
        )
        return fig


def build_conjunction_figure(
    record_or_data: Union[Mapping[str, Any], ConjunctionVisualizationData, None] = None,
    **kwargs: Any,
) -> go.Figure:
    """Convenience function to inspect input data and build a 3D conjunction figure."""
    if isinstance(record_or_data, ConjunctionVisualizationData):
        data = record_or_data
    else:
        data = inspect_and_build_conjunction_data(record_or_data)
    return ConjunctionVisualizer().build_figure(data, **kwargs)
