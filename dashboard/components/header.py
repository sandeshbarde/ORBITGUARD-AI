"""Header components for the ORBITGUARD AI dashboard."""

from __future__ import annotations

import streamlit as st


def render_top_status_bar(
    title: str = "Mission Overview",
    subtitle: str = "Real-time satellite conjunction analysis & AI-driven collision-risk intelligence",
    esa_connected: bool = True,
    model_online: bool = True,
    system_health: str = "99.6%",
) -> None:
    """Render the aerospace top status bar matching the desktop UI."""
    from datetime import datetime, timezone

    now_utc = datetime.now(timezone.utc).strftime("%H:%M:%S")
    now_date = datetime.now(timezone.utc).strftime("%a, %d %b %Y")
    esa_dot = "og-dot-green" if esa_connected else "og-dot-red"
    esa_txt = "Connected" if esa_connected else "Offline"
    mod_dot = "og-dot-green" if model_online else "og-dot-red"
    mod_txt = "Online" if model_online else "Offline"

    st.markdown(
        f"""
        <div class="og-topbar">
            <div>
                <div style="font-size: 1.25rem; font-weight: 700; color: #F8FAFC; line-height: 1.2;">
                    {title}
                </div>
                <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 2px;">
                    {subtitle}
                </div>
            </div>
            <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
                <span class="og-pill"><span class="{esa_dot}"></span> ESA Data: <b style="color:#10B981;">{esa_txt}</b></span>
                <span class="og-pill"><span class="{mod_dot}"></span> Model: <b style="color:#38BDF8;">{mod_txt}</b></span>
                <span class="og-pill">⚡ System Health: <b style="color:#38BDF8;">{system_health}</b></span>
                <div style="text-align: right; padding: 0 8px; border-left: 1px solid rgba(56,189,248,0.2);">
                    <div style="font-size: 0.78rem; font-weight: 600; color: #F8FAFC; font-family: 'JetBrains Mono', monospace;">UTC {now_utc}</div>
                    <div style="font-size: 0.68rem; color: #94A3B8;">{now_date}</div>
                </div>
                <div style="display: flex; align-items: center; gap: 8px; background: rgba(15,29,62,0.85); border: 1px solid rgba(56,189,248,0.28); border-radius: 999px; padding: 4px 12px 4px 6px;">
                    <div style="width: 26px; height: 26px; border-radius: 50%; background: linear-gradient(135deg, #0284C7, #7C3AED); display: flex; align-items: center; justify-content: center; font-size: 0.72rem; font-weight: 700; color: #fff;">SB</div>
                    <div style="line-height: 1.1;">
                        <div style="font-size: 0.75rem; font-weight: 600; color: #F8FAFC;">Sandesh Barde</div>
                        <div style="font-size: 0.65rem; color: #94A3B8;">Researcher</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str = "",
    badge: str | None = None,
    badge_color: str = "#38BDF8",
) -> None:
    """Render a dark-navy aerospace page header with optional status badge."""
    badge_html = ""
    if badge:
        badge_html = (
            f'<span style="background-color: rgba(56, 189, 248, 0.14); '
            f"color: {badge_color}; border: 1px solid {badge_color}; "
            f"border-radius: 999px; padding: 3px 10px; font-size: 0.78rem; "
            f'font-weight: 600; letter-spacing: 0.04em; margin-left: 10px;">'
            f"{badge}</span>"
        )

    subtitle_html = (
        f'<p style="color: #94A3B8; margin: 4px 0 0 0; font-size: 0.95rem;">{subtitle}</p>'
        if subtitle
        else ""
    )

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #0F172A 0%, #111827 100%);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-left: 4px solid #38BDF8;
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 18px;
        ">
            <div style="display: flex; align-items: center; flex-wrap: wrap;">
                <h2 style="color: #F8FAFC; margin: 0; font-size: 1.55rem; font-weight: 700;">
                    {title}
                </h2>
                {badge_html}
            </div>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, description: str = "") -> None:
    """Render a clean section header with subtle cyan underline."""
    desc_html = (
        f'<p style="color: #94A3B8; margin: 2px 0 0 0; font-size: 0.88rem;">{description}</p>'
        if description
        else ""
    )
    st.markdown(
        f"""
        <div style="
            border-bottom: 1px solid rgba(56, 189, 248, 0.2);
            padding-bottom: 6px;
            margin: 18px 0 12px 0;
        ">
            <h4 style="color: #E2E8F0; margin: 0; font-size: 1.08rem; font-weight: 600;">
                {title}
            </h4>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
