"""Sidebar components for the ORBITGUARD AI dashboard."""

from __future__ import annotations

from pathlib import Path

import streamlit as st


def render_sidebar_branding(
    title: str = "ORBITGUARD AI",
    subtitle: str = "Space Situational Awareness",
    logo_path: str | Path | None = None,
) -> None:
    """Render sidebar branding and optional aerospace logo."""
    with st.sidebar:
        if logo_path is not None and Path(logo_path).exists():
            st.image(str(logo_path), use_container_width=True)
        st.markdown(
            f"""
            <div style="padding: 4px 0 8px 0;">
                <div style="color: #38BDF8; font-size: 1.25rem; font-weight: 700; letter-spacing: 0.03em;">
                    🛰️ {title}
                </div>
                <div style="color: #94A3B8; font-size: 0.82rem; margin-top: 2px;">
                    {subtitle}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()


def render_system_status_sidebar(
    dataset_status: str = "Unknown",
    model_status: str = "Not Loaded",
    ood_status: str = "N/A",
    extra_items: dict[str, str] | None = None,
) -> None:
    """Render live system status indicators in the sidebar."""
    with st.sidebar:
        st.markdown("**System Status**")
        st.caption(f"• Dataset: `{dataset_status}`")
        st.caption(f"• Model: `{model_status}`")
        st.caption(f"• OOD Monitor: `{ood_status}`")
        if extra_items:
            for key, val in extra_items.items():
                st.caption(f"• {key}: `{val}`")
        st.divider()
        st.caption(
            "Advisory decision support only. Never auto-executes maneuvers."
        )


def render_refresh_controls(key_prefix: str = "sidebar") -> bool:
    """Render a cache/data refresh button in the sidebar. Returns True if clicked."""
    with st.sidebar:
        return st.button(
            "🔄 Refresh Data & Models",
            key=f"{key_prefix}_refresh_btn",
            use_container_width=True,
        )
