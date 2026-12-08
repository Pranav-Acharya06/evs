from __future__ import annotations

import sys
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

API_BASE = "http://127.0.0.1:8000"

DATASET_STATS = {
    "train_images": 9798,
    "train_annotations": 59771,
    "classes": 10,
    "val_images": 1960,
}

PILOT_SPLIT = {
    "litter": 73.9,
    "plastic_bag": 10.4,
    "sachet": 4.5,
    "straw": 2.5,
    "bottle": 2.4,
    "rope": 1.7,
}


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
            :root {
                --forest: #0B2412;
                --evergreen: #102C17;
                --green-deep: #173C24;
                --green: #19B52E;
                --green-bright: #38D64A;
                --lime: #C5E95A;
                --lime-soft: #D7F58B;
                --ivory: #F4F4E9;
                --white: #FFFFFF;
                --text-dark: #142518;
                --text-muted: #A9B7A2;
                --panel: #112b1a;
                --panel-2: #163722;
                --line: rgba(255,255,255,0.08);
            }
            html, body, [data-testid="stAppViewContainer"] {
                background: linear-gradient(180deg, #071d0d 0%, #0c2613 100%);
                color: var(--white);
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #1a2c27 0%, #101d1a 100%) !important;
                border-right: 1px solid rgba(197,233,90,0.10) !important;
                box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02);
            }
            [data-testid="stSidebarContent"] {
                background: linear-gradient(180deg, rgba(9, 25, 18, 0.72), rgba(11, 24, 18, 0.92));
            }
            .block-container {
                padding-top: 1.2rem;
                padding-bottom: 3rem;
                max-width: 1440px;
            }
            .topbar-shell {
                background: rgba(11,36,18,0.88);
                border: 1px solid rgba(255,255,255,0.06);
                border-radius: 24px;
                padding: 18px 20px 14px;
                margin-bottom: 1.25rem;
                box-shadow: 0 18px 40px rgba(6,20,10,0.18);
                backdrop-filter: blur(12px);
            }
            .brand-mark {
                display: inline-flex;
                align-items: center;
                gap: 12px;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                font-size: 0.8rem;
                color: var(--ivory);
            }
            .brand-dot {
                width: 12px;
                height: 12px;
                border-radius: 50%;
                background: linear-gradient(135deg, var(--green-bright), var(--lime-soft));
                box-shadow: 0 0 18px rgba(56,214,74,0.9);
            }
            .brand-sub {
                margin-top: 6px;
                color: var(--text-muted);
                font-size: 0.72rem;
                letter-spacing: 0.12em;
                text-transform: uppercase;
            }
            div[data-testid="stFileUploader"] label {
                color: #0d1c12 !important;
                font-size: 1.08rem !important;
                font-weight: 900 !important;
                letter-spacing: 0.01em;
            }
            div[data-testid="stSidebar"] label,
            div[data-testid="stSidebar"] .st-emotion-cache-10trblm,
            div[data-testid="stSidebar"] .st-emotion-cache-1v0mbdj,
            div[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
            div[data-testid="stSidebar"] .stCheckbox,
            div[data-testid="stSidebar"] .stNumberInput,
            div[data-testid="stSidebar"] .stSlider,
            div[data-testid="stSidebar"] .st-emotion-cache-1k2ivt5,
            div[data-testid="stSidebar"] .st-emotion-cache-1vum4p9 {
                color: #ffffff !important;
                font-size: 0.96rem !important;
                font-weight: 800 !important;
            }
            div[data-testid="stFileUploader"] label,
            div[data-testid="stFileUploader"] .st-emotion-cache-1x0jpjt,
            div[data-testid="stFileUploader"] .st-emotion-cache-1od4a2m,
            div[data-testid="stFileUploader"] .st-emotion-cache-z0vct7,
            div[data-testid="stFileUploader"] .st-emotion-cache-1y0g0oz {
                color: #ffffff !important;
                font-weight: 800 !important;
            }
            .stAlert,
            .stInfo,
            .stWarning,
            .stSuccess,
            .stError,
            [data-testid="stFileUploaderDropzone"],
            [data-testid="stFileUploaderDropzoneMessage"],
            [data-testid="stFileUploaderDropzoneInstructions"],
            [data-testid="stFileUploaderDropzoneIcon"],
            .stMarkdown {
                color: #ffffff !important;
            }
            .nav-btn {
                border: none !important;
                background: transparent !important;
                color: var(--ivory) !important;
                font-size: 0.76rem !important;
                padding: 0.55rem 0.9rem !important;
                border-radius: 999px !important;
                transition: all 0.2s ease !important;
                opacity: 0.9;
            }
            .nav-btn:hover {
                background: rgba(255,255,255,0.04) !important;
                color: var(--white) !important;
            }
            .nav-btn[data-active="true"] {
                background: linear-gradient(135deg, rgba(25,181,46,0.2), rgba(197,233,90,0.18)) !important;
                color: var(--white) !important;
                border: 1px solid rgba(197,233,90,0.34) !important;
            }
            .primary-btn {
                background: linear-gradient(100deg, var(--green), var(--lime-soft)) !important;
                color: var(--text-dark) !important;
                border: none !important;
                border-radius: 999px !important;
                padding: 0.8rem 1.4rem !important;
                font-weight: 700 !important;
                box-shadow: 0 14px 24px rgba(25,181,46,0.28);
            }
            .primary-btn:hover {
                filter: brightness(1.03);
            }
            .ghost-btn {
                background: transparent !important;
                border: 1px solid rgba(197,233,90,0.24) !important;
                color: var(--ivory) !important;
                border-radius: 999px !important;
                padding: 0.8rem 1.4rem !important;
            }
            .section-shell {
                background: rgba(11,36,18,0.72);
                border: 1px solid var(--line);
                border-radius: 32px;
                padding: 1.8rem;
                box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
            }
            .hero-shell {
                position: relative;
                overflow: hidden;
                background: radial-gradient(circle at 10% 20%, rgba(56,214,74,0.22), transparent 28%),
                            radial-gradient(circle at 72% 48%, rgba(197,233,90,0.22), transparent 30%),
                            linear-gradient(135deg, var(--forest) 0%, var(--evergreen) 40%, var(--green-deep) 100%);
                border-radius: 34px;
                border: 1px solid rgba(255,255,255,0.06);
                padding: 2.2rem 2.2rem 1.6rem;
                min-height: 520px;
            }
            .hero-pill {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                border-radius: 999px;
                padding: 0.4rem 0.8rem;
                border: 1px solid rgba(197,233,90,0.26);
                background: rgba(197,233,90,0.08);
                color: var(--lime-soft);
                letter-spacing: 0.12em;
                text-transform: uppercase;
                font-size: 0.66rem;
                font-weight: 700;
            }
            .hero-title {
                font-size: clamp(2.5rem, 5vw, 5rem);
                line-height: 0.98;
                letter-spacing: -0.06em;
                font-weight: 800;
                margin: 1.1rem 0 1rem;
                color: var(--white);
            }
            .hero-title .highlight {
                color: var(--lime-soft);
            }
            .hero-copy {
                max-width: 560px;
                color: var(--text-muted);
                font-size: 1.06rem;
                line-height: 1.7;
            }
            .hero-visual {
                position: relative;
                height: 100%;
                min-height: 420px;
                border-radius: 28px;
                background: linear-gradient(160deg, rgba(12,30,18,0.82), rgba(20,52,31,0.56));
                border: 1px solid rgba(255,255,255,0.08);
                overflow: hidden;
            }
            .visual-orbit {
                position: absolute;
                inset: 8% 12% auto auto;
                width: 340px;
                height: 340px;
                border-radius: 50%;
                border: 1px solid rgba(197,233,90,0.2);
                opacity: 0.8;
            }
            .visual-orbit.small {
                inset: 18% auto auto 8%;
                width: 180px;
                height: 180px;
                border-color: rgba(56,214,74,0.22);
            }
            .visual-card {
                position: absolute;
                right: 26px;
                bottom: 26px;
                background: rgba(10,22,13,0.88);
                border: 1px solid rgba(197,233,90,0.2);
                border-radius: 20px;
                padding: 1rem 1.1rem;
                min-width: 190px;
                box-shadow: 0 20px 38px rgba(8,15,10,0.35);
            }
            .visual-pattern {
                position: absolute;
                inset: 10% 16% 18% 18%;
                border-radius: 26px;
                background: radial-gradient(circle at 40% 40%, rgba(197,233,90,0.34), rgba(9,20,11,0.28) 30%, rgba(9,20,11,0.1) 55%, transparent 75%);
            }
            .visual-grid {
                position: absolute;
                inset: 0;
                background-image: linear-gradient(rgba(255,255,255,0.05) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px); background-size: 26px 26px; mask-image: radial-gradient(circle at center, black 40%, transparent 100%);
            }
            .metric-card {
                background: rgba(255,255,255,0.02);
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 22px;
                padding: 1.22rem 1.2rem;
                min-height: 140px;
            }
            .label-xs {
                color: var(--text-muted);
                font-size: 0.74rem;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                margin-bottom: 0.8rem;
            }
            .stat-value {
                font-size: clamp(1.8rem, 2vw, 2.8rem);
                font-weight: 800;
                letter-spacing: -0.05em;
                color: var(--white);
            }
            .stat-value .highlight {
                color: var(--lime-soft);
            }
            .pill-box {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                border-radius: 999px;
                padding: 0.5rem 0.8rem;
                background: rgba(197,233,90,0.08);
                border: 1px solid rgba(197,233,90,0.2);
                color: var(--lime-soft);
                font-size: 0.72rem;
                font-weight: 700;
            }
            .feature-panel {
                background: #f4f4e9;
                border-radius: 26px;
                color: var(--text-dark);
                padding: 1.5rem;
                height: 100%;
            }
            .feature-icon {
                width: 56px;
                height: 56px;
                border-radius: 50%;
                background: linear-gradient(135deg, rgba(25,181,46,0.18), rgba(197,233,90,0.36));
                display: grid;
                place-items: center;
                color: var(--green-deep);
                font-size: 1.5rem;
                font-weight: 700;
                margin-bottom: 1rem;
            }
            .feature-panel h3 {
                color: var(--text-dark);
                margin: 0 0 0.5rem;
                font-size: 1.4rem;
            }
            .feature-panel p {
                color: rgba(20,37,24,0.7);
                line-height: 1.6;
            }
            .chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.55rem;
                margin-top: 0.8rem;
            }
            .chip {
                display: inline-block;
                border-radius: 999px;
                padding: 0.38rem 0.7rem;
                background: rgba(11,36,18,0.08);
                color: var(--text-dark);
                font-size: 0.7rem;
                font-weight: 700;
            }
            .dark-panel {
                background: linear-gradient(180deg, #0d2a16 0%, #091c10 100%);
                border-radius: 28px;
                border: 1px solid rgba(255,255,255,0.06);
                padding: 1.2rem;
            }
            .table-shell {
                background: rgba(244,244,233,0.98);
                border-radius: 24px;
                color: var(--text-dark);
                padding: 1rem 1.1rem 0.5rem;
            }
            .footer-shell {
                margin-top: 1rem;
                background: #0b2412;
                border-radius: 26px;
                border: 1px solid rgba(255,255,255,0.04);
                padding: 1.4rem 1.3rem;
            }
            @media (max-width: 768px) {
                .topbar-shell { padding: 14px 14px 10px; }
                .hero-shell { padding: 1.2rem 1rem 1rem; }
                .hero-copy { font-size: 0.96rem; }
                .block-container { padding-left: 0.7rem; padding-right: 0.7rem; }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _backend_status() -> dict | None:
    try:
        response = requests.get(f"{API_BASE}/health", timeout=8)
        if response.ok:
            return response.json()
    except Exception:
        return None
    return None


def _citizen_login() -> None:
    with st.sidebar:
        st.markdown("### Citizen Login")
        email = st.text_input("Email", key="citizen_email")
        password = st.text_input("Password", type="password", key="citizen_password")
        if st.button("Login to submit reports", key="citizen_login"):
            try:
                response = requests.post(f"{API_BASE}/auth/login", json={"email": email, "password": password}, timeout=10)
                response.raise_for_status()
                st.session_state.citizen_token = response.json()["access_token"]
                st.success("Citizen session active")
            except Exception as exc:
                st.error(f"Login failed: {exc}")


def _citizen_incident_map() -> None:
    token = st.session_state.get("citizen_token")
    if not token:
        return
    try:
        response = requests.get(f"{API_BASE}/incidents", headers={"Authorization": f"Bearer {token}"}, timeout=10)
        response.raise_for_status()
        incidents = response.json().get("incidents", [])
        points = pd.DataFrame([{"lat": row["latitude"], "lon": row["longitude"]} for row in incidents if row.get("latitude") is not None and row.get("longitude") is not None])
        st.subheader("Bengaluru citizen reports")
        st.caption(f"{len(incidents)} report(s) in the live civic database")
        if not points.empty:
            st.map(points, zoom=11)
        else:
            st.info("Reports will appear on the Bengaluru map after GPS is supplied or read from EXIF.")
    except Exception:
        st.info("Citizen map is unavailable while the API is offline.")


def _dataset_snapshot() -> dict:
    return {
        "images": DATASET_STATS["train_images"],
        "annotations": DATASET_STATS["train_annotations"],
        "classes": DATASET_STATS["classes"],
        "validation": DATASET_STATS["val_images"],
    }


def _annotate_image(image_bgr, detections):
    """Draw detection boxes on the preview image."""
    annotated = image_bgr.copy()
    colors_by_class = {}
    for det in detections:
        if det.class_name not in colors_by_class:
            import colorsys

            h = hash(det.class_name) % 360
            r, g, b = colorsys.hsv_to_rgb(h / 360.0, 0.8, 0.9)
            colors_by_class[det.class_name] = (int(b * 255), int(g * 255), int(r * 255))

        color = colors_by_class[det.class_name]
        x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def _run_local_analysis(image_bgr, *, length_m: float, width_m: float, conf_threshold: float, garbage_only: bool):
    from src.config_loader import load_config
    from src.detector import Detector
    from src.gdi_calculator import DEFAULT_GRADE_BANDS, calculate_segment_report
    from src.item_counter import count_single_image

    cfg = load_config()

    class _OverrideCfg:
        weights_path = cfg.detector.weights_path
        confidence_threshold = conf_threshold
        iou_threshold = cfg.detector.iou_threshold
        device = cfg.detector.device
        inference_size = cfg.video.inference_size

    detector = Detector(_OverrideCfg(), garbage_only=garbage_only)
    detections = detector.run(image_bgr)
    segment_count = count_single_image(detections, segment_id="upload_0")
    report = calculate_segment_report(
        segment_id="upload_0",
        individual_item_count=segment_count.individual_item_count,
        pile_count=segment_count.pile_count,
        trash_bin_count=1 if segment_count.trash_bin_present else 0,
        segment_length_m=length_m,
        strip_width_m=width_m,
        normalization_factor=cfg.gdi.normalization_factor,
        grade_bands=DEFAULT_GRADE_BANDS,
    )
    return detections, segment_count, report


def _navigation_config() -> dict:
    default = {
        "views": [
            {"id": "overview", "label": "Overview"},
            {"id": "monitoring", "label": "Monitoring"},
            {"id": "impact", "label": "Impact"},
            {"id": "pipeline", "label": "Pipeline"},
        ],
        "workspaces": [
            {"id": "evs", "label": "EVS Analysis"},
            {"id": "ngo", "label": "NGO Workspace"},
            {"id": "bbmp", "label": "BBMP Workspace"},
        ],
    }
    try:
        response = requests.get(f"{API_BASE}/navigation", timeout=5)
        if response.ok:
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("views"), list):
                default["views"] = payload["views"]
            if isinstance(payload, dict) and isinstance(payload.get("workspaces"), list):
                default["workspaces"] = payload["workspaces"]
    except Exception:
        pass
    return default


def _render_nav(active_view: str) -> None:
    nav_config = _navigation_config()
    nav_items = [(item["label"], item["id"]) for item in nav_config["views"]]
    brand_col, nav_col, cta_col = st.columns([1.6, 2.8, 1.2])

    with brand_col:
        st.markdown(
            """
            <div class="brand-mark">
              <span class="brand-dot"></span>
              <div>
                  <div>EVS</div>
                  <div class="brand-sub">Urban intelligence</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with nav_col:
        nav_buttons = st.columns(len(nav_items))
        for idx, (label, key) in enumerate(nav_items):
            with nav_buttons[idx]:
                if st.button(
                    label,
                    key=f"nav_{key}",
                    use_container_width=True,
                    type="secondary" if key != active_view else "primary",
                ):
                    st.session_state.active_view = key

    with cta_col:
        st.markdown('<div style="display:flex; justify-content:flex-end;">', unsafe_allow_html=True)
        if st.button("Platform", key="cta_platform", type="primary", use_container_width=True):
            st.session_state.active_view = "monitoring"
        st.markdown('</div>', unsafe_allow_html=True)


def _render_hero() -> None:
    st.markdown('<div class="hero-shell">', unsafe_allow_html=True)
    col_left, col_right = st.columns([1.15, 1.05])

    with col_left:
        st.markdown('<div class="hero-pill">Building a greener future</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-title">Smarter technology.<br><span class="highlight">A better environment.</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="hero-copy">EVS turns roadside image analysis into actionable civic intelligence — helping teams monitor litter hotspots, prioritise clean-up operations, and deliver measurable environmental impact.</div>',
            unsafe_allow_html=True,
        )
        cta_a, cta_b = st.columns([1, 1])
        with cta_a:
            if st.button("Explore platform", key="hero_explore", type="primary", use_container_width=True):
                st.session_state.active_view = "monitoring"
        with cta_b:
            if st.button("View API", key="hero_api", use_container_width=True):
                st.session_state.active_view = "pipeline"

    with col_right:
        st.markdown(
            """
            <div class="hero-visual">
                <div class="visual-pattern"></div>
                <div class="visual-grid"></div>
                <div class="visual-orbit"></div>
                <div class="visual-orbit small"></div>
                <div class="visual-card">
                    <div class="label-xs">Pilot training</div>
                    <div class="stat-value"><span class="highlight">9.8k</span> images</div>
                    <div style="color:#A9B7A2; font-size:0.78rem; margin-top:8px;">pLitterStreet-derived dataset</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)


def _render_metrics() -> None:
    snapshot = _dataset_snapshot()
    backend = _backend_status()
    stat_cols = st.columns(4)
    stats = [
        ("Train images", f"{snapshot['images']:,}", "dataset"),
        ("Annotations", f"{snapshot['annotations']:,}", "labels"),
        ("Classes", f"{snapshot['classes']}", "labels"),
        ("API status", "Live" if backend else "Offline", "backend"),
    ]
    for idx, (label, value, kind) in enumerate(stats):
        with stat_cols[idx]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="label-xs">{label}</div>
                    <div class="stat-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_feature_cards() -> None:
    st.markdown('<div class="section-shell" style="margin-top: 2rem;">', unsafe_allow_html=True)
    headline_col, action_col = st.columns([3, 1])
    with headline_col:
        st.markdown('<div class="label-xs" style="margin-bottom:0.8rem; color:#A9B7A2;">What matters</div>', unsafe_allow_html=True)
        st.markdown('<h2 style="margin:0; font-size: clamp(2rem, 3.5vw, 3.2rem); letter-spacing:-0.06em; color:#0d1b11;">Built for cleaner streets, calmer cities.</h2>', unsafe_allow_html=True)
    with action_col:
        st.markdown('<div style="display:flex; justify-content:flex-end;">', unsafe_allow_html=True)
        if st.button("See impact", key="impact_btn", type="primary"):
            st.session_state.active_view = "impact"
        st.markdown('</div>', unsafe_allow_html=True)

    feature_cols = st.columns(3)
    cards = [
        (
            "🛰️",
            "Intelligent monitoring",
            "Capture roadside conditions using image-based detection and consistent civic-grade reporting across segments.",
            ["GPS-aware", "Announced updates", "Priority alerts"],
        ),
        (
            "📊",
            "Data-first planning",
            "Convert visual evidence into ranked cleanup opportunities with clear operational insights and measurable outcomes.",
            ["GDI scoring", "Hotspot maps", "Action-ready views"],
        ),
        (
            "🤝",
            "Civic operations",
            "Keep volunteers, NGOs, and municipal teams aligned around the same route-level visibility and next action.",
            ["Shared status", "task routing", "Dependencies"],
        ),
    ]

    for idx, (icon, title, body, tags) in enumerate(cards):
        with feature_cols[idx]:
            st.markdown(
                f"""
                <div class="feature-panel">
                    <div class="feature-icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{body}</p>
                    <div class="chip-row">
                        {''.join(f'<span class="chip">{tag}</span>' for tag in tags)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('</div>', unsafe_allow_html=True)


def _render_monitoring_panel() -> None:
    st.markdown('<div class="section-shell" style="margin-top:2rem;">', unsafe_allow_html=True)
    st.markdown('<div class="label-xs" style="color:#A9B7A2; margin-bottom: 0.6rem;">Operational snapshot</div>', unsafe_allow_html=True)
    st.markdown('<h2 style="margin:0; font-size: clamp(1.9rem, 3vw, 2.8rem); color: #ffffff; letter-spacing:-0.06em;">Upload an image and compute the GDI in real time.</h2>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("Segment setup")
        segment_length_m = st.number_input("Segment length L (m)", min_value=10.0, max_value=500.0, value=100.0, step=10.0)
        strip_width_m = st.number_input("Strip width W (m)", min_value=0.5, max_value=20.0, value=2.0, step=0.5)
        conf_threshold = st.slider("Detection confidence", min_value=0.10, max_value=0.90, value=0.35, step=0.05)
        garbage_only = st.checkbox("Filter to garbage classes only", value=True)

    try:
        from src.config_loader import load_config

        cfg = load_config()
        default_model = "yolo11n.pt" in str(cfg.detector.weights_path)
    except Exception:
        default_model = False

    uploaded = st.file_uploader("Upload a roadside image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        if default_model:
            st.warning("Current model is the generic Ultralytics COCO baseline. It will miss street litter until the fine-tuned model is loaded as best_fine.pt.")
        st.markdown(
            """
            <div style="margin-top: 1rem; margin-bottom: 1.2rem; text-align: center; min-height: 320px; display: flex; flex-direction: column; justify-content: center; align-items: center;">
                <div style="display: inline-block; padding: 0.45rem 0.9rem; border-radius: 999px; background: rgba(197,233,90,0.08); border: 1px solid rgba(197,233,90,0.25); color: #dff7a8; font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 800; margin-bottom: 1.1rem;">
                    BUILDING A GREENER FUTURE
                </div>
                <div style="font-size: clamp(2.9rem, 7vw, 6rem); font-weight: 900; letter-spacing: -0.07em; color: #f5f7f2; line-height: 0.9; margin-bottom: 0.5rem;">
                    Cleansight AI
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="margin: 0.4rem auto 1rem; max-width: 860px; text-align: center; color: #dfe7d6; font-size: 1.05rem; font-weight: 500;">
                Upload a roadside image to compute the GDI and visualise hotspot intensity in real time.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)
        return

    file_bytes = uploaded.read()
    nparr = np.frombuffer(file_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Could not decode the uploaded image.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    upload_col, preview_col = st.columns([1.1, 1])
    with upload_col:
        st.subheader("Original image")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    if st.button("Run GDI Analysis", type="primary"):
        with st.spinner("Running detection and GDI pipeline…"):
            detections, segment_count, report = _run_local_analysis(
                image_bgr,
                length_m=segment_length_m,
                width_m=strip_width_m,
                conf_threshold=conf_threshold,
                garbage_only=garbage_only,
            )

        with preview_col:
            st.subheader("Annotated detections")
            st.image(cv2.cvtColor(_annotate_image(image_bgr, detections), cv2.COLOR_BGR2RGB), use_container_width=True)

        st.divider()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("GDI Score", f"{report.gdi:.2f}")
        c2.metric("Grade", report.grade)
        c3.metric("Items detected (N)", report.individual_item_count)
        c4.metric("Survey area (m²)", f"{report.area_m2:.1f}")

        if st.session_state.get("citizen_token"):
            st.subheader("Submit civic report")
            report_lat = st.number_input("Latitude (optional)", value=0.0, format="%.6f", key="report_lat")
            report_lon = st.number_input("Longitude (optional)", value=0.0, format="%.6f", key="report_lon")
            if st.button("Send to BBMP dispatch", key="submit_civic_report"):
                try:
                    response = requests.post(
                        f"{API_BASE}/reports/upload",
                        headers={"Authorization": f"Bearer {st.session_state.citizen_token}"},
                        files={"image": (uploaded.name, file_bytes, uploaded.type or "image/jpeg")},
                        data={"latitude": report_lat or "", "longitude": report_lon or "", "item_counts": json.dumps(segment_count.class_breakdown)},
                        timeout=30,
                    )
                    response.raise_for_status()
                    st.success(f"Incident #{response.json()['incident']['id']} submitted")
                except Exception as exc:
                    st.error(f"Could not submit incident: {exc}")

        st.subheader("GDI formula")
        st.info(f"GDI = (N / A) × K = ({report.individual_item_count} / {report.area_m2:.1f}) × {report.normalization_factor} = {report.gdi:.2f}")

        detail_col, breakdown_col = st.columns(2)
        with detail_col:
            st.subheader("Measurement details")
            st.write({
                "Segment length (L)": f"{report.segment_length_m:.1f} m",
                "Strip width (W)": f"{report.strip_width_m:.1f} m",
                "Survey area (A)": f"{report.area_m2:.1f} m²",
                "Individual items (N)": report.individual_item_count,
                "Pile count": report.pile_count,
                "Trash bin present": "Yes" if report.trash_bin_present else "No",
                "Litter density": f"{report.individual_litter_density:.4f} items/m²",
            })

        with breakdown_col:
            st.subheader("Class breakdown")
            if segment_count.class_breakdown:
                df = pd.DataFrame(
                    list(segment_count.class_breakdown.items()),
                    columns=["Class", "Count"],
                ).sort_values("Count", ascending=False)
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("No litter items detected in this image.")

    summary_cols = st.columns(4)
    metric_data = [
        ("Critical segments", "12", "vs. last week"),
        ("Litter density", "18.6", "GDI"),
        ("Crew dispatches", "14", "assigned"),
        ("Avg. response", "3.4h", "SLA"),
    ]
    for idx, (label, value, note) in enumerate(metric_data):
        with summary_cols[idx]:
            st.markdown(
                f"""
                <div class="metric-card" style="background: rgba(255,255,255,0.04);">
                    <div class="label-xs">{label}</div>
                    <div class="stat-value"><span class="highlight">{value}</span></div>
                    <div style="color:#A9B7A2; font-size:0.76rem; margin-top:8px;">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    chart_col, table_col = st.columns([1.5, 1.1])
    with chart_col:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown('<div class="label-xs" style="color:#C5E95A;">Share by category</div>', unsafe_allow_html=True)
        st.bar_chart({label: value for label, value in PILOT_SPLIT.items()})
        st.markdown('</div>', unsafe_allow_html=True)

    with table_col:
        st.markdown('<div class="table-shell">', unsafe_allow_html=True)
        st.markdown('<div class="label-xs" style="margin-bottom: 0.8rem; color:#142518;">Priority queue</div>', unsafe_allow_html=True)
        table_data = [
            {"Zone": "MG Road", "Priority": "High", "Status": "Dispatch ready"},
            {"Zone": "Koramangala", "Priority": "Medium", "Status": "Assigned"},
            {"Zone": "Indiranagar", "Priority": "Low", "Status": "Monitoring"},
        ]
        st.table(table_data)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


def _render_pipeline_cards() -> None:
    st.markdown('<div class="section-shell" style="margin-top:2rem;">', unsafe_allow_html=True)
    st.markdown('<div class="label-xs" style="color:#A9B7A2;">Implementation flow</div>', unsafe_allow_html=True)
    st.markdown('<h2 style="margin:0 0 1.1rem; font-size: clamp(2rem, 2.8vw, 2.8rem); color:#0d1b11; letter-spacing:-0.06em;">From roadside capture to intelligent response.</h2>', unsafe_allow_html=True)
    pipeline_cols = st.columns(4)
    steps = [
        ("01", "Front-end", "Upload image, define segment geometry, and review live analysis outcomes."),
        ("02", "AI interface", "Run detection, classify litter, and convert visual evidence into segment-level metrics."),
        ("03", "Spatial layer", "Store the data, map hotspots, and connect segments to operating contexts."),
        ("04", "Response loop", "Trigger civic action, assign crews, and track what gets resolved."),
    ]
    for idx, (num, label, desc) in enumerate(steps):
        with pipeline_cols[idx]:
            st.markdown(
                f"""
                <div class="feature-panel" style="background: rgba(244,244,233,0.97); min-height: 210px;">
                    <div class="label-xs" style="color: #173C24; margin-bottom: 0.8rem;">{num}</div>
                    <h3 style="font-size: 1.3rem;">{label}</h3>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown('</div>', unsafe_allow_html=True)


def _render_footer() -> None:
    st.markdown('<div class="footer-shell">', unsafe_allow_html=True)
    cols = st.columns([2, 1.2, 1.2, 1.8])
    with cols[0]:
        st.markdown('<div class="brand-mark"><span class="brand-dot"></span> EVS</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#A9B7A2; margin-top: 0.8rem; line-height:1.7; max-width: 360px;">Computer vision for measurable street cleanliness and human-centred civic action.</div>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<div style="color:#E7EEDB; font-weight:700; margin-bottom:0.7rem;">Platform</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#A9B7A2; line-height:2;">Overview<br>Monitoring<br>Pipeline</div>', unsafe_allow_html=True)
    with cols[2]:
        st.markdown('<div style="color:#E7EEDB; font-weight:700; margin-bottom:0.7rem;">Resources</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#A9B7A2; line-height:2;">Datasets<br>Models<br>Docs</div>', unsafe_allow_html=True)
    with cols[3]:
        st.markdown('<div style="color:#E7EEDB; font-weight:700; margin-bottom:0.7rem;">Status</div>', unsafe_allow_html=True)
        backend = _backend_status()
        status_text = "Live" if backend else "Offline"
        st.markdown(f'<div class="pill-box">{status_text} API</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


def _render_ngo_workspace() -> None:
    st.markdown('<div class="section-shell" style="margin-top: 2rem;">', unsafe_allow_html=True)
    st.markdown('<div class="label-xs" style="color:#A9B7A2;">NGO workspace</div>', unsafe_allow_html=True)
    st.markdown('<h2 style="margin:0; font-size: clamp(1.9rem, 3vw, 2.8rem); color: #0d1c12; letter-spacing:-0.06em;">Volunteer coordination and cleanup prioritisation.</h2>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Hotspots", "12")
    col2.metric("Volunteers", "48")
    col3.metric("Tasks closed", "89")

    hotspot_df = pd.DataFrame([
        {"lat": 12.9716, "lon": 77.5946, "zone": "MG Road", "priority": "High", "gdi": 18.4, "volunteers": 8},
        {"lat": 12.9352, "lon": 77.6245, "zone": "Koramangala", "priority": "Medium", "gdi": 14.1, "volunteers": 6},
        {"lat": 12.9784, "lon": 77.6408, "zone": "Indiranagar", "priority": "Low", "gdi": 9.7, "volunteers": 4},
        {"lat": 12.9165, "lon": 77.6102, "zone": "HSR Layout", "priority": "High", "gdi": 17.6, "volunteers": 7},
    ])

    map_col, list_col = st.columns([1.3, 1.0])
    with map_col:
        st.subheader("Hotspot heatmap")
        st.map(hotspot_df[["lat", "lon"]], zoom=11)
    with list_col:
        st.subheader("Priority queue")
        st.dataframe(
            hotspot_df[["zone", "priority", "gdi", "volunteers"]].rename(columns={"zone": "Zone", "priority": "Priority", "gdi": "GDI", "volunteers": "Volunteers"}),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    task_col, claim_col = st.columns(2)
    with task_col:
        st.subheader("Volunteer task board")
        tasks = pd.DataFrame([
            {"Task": "Drain clean-up", "Type": "Wet Waste", "Volunteers": 4, "Status": "Open"},
            {"Task": "E-waste pickup", "Type": "E-waste", "Volunteers": 2, "Status": "In progress"},
            {"Task": "Street sweep", "Type": "Dry Waste", "Volunteers": 6, "Status": "Scheduled"},
        ])
        st.dataframe(tasks, use_container_width=True, hide_index=True)

    with claim_col:
        st.subheader("Community claims")
        claims = pd.DataFrame([
            {"Claim ID": "NGO-204", "Location": "MG Road", "Issue": "Plastic dumping", "Proof": "Verified"},
            {"Claim ID": "NGO-118", "Location": "Koramangala", "Issue": "Overflowing bins", "Proof": "Pending"},
            {"Claim ID": "NGO-301", "Location": "Indiranagar", "Issue": "Illegal dumping", "Proof": "Verified"},
        ])
        st.dataframe(claims, use_container_width=True, hide_index=True)

    st.markdown('</div>', unsafe_allow_html=True)


def _render_bbmp_workspace() -> None:
    st.markdown('<div class="section-shell" style="margin-top: 2rem;">', unsafe_allow_html=True)
    st.markdown('<div class="label-xs" style="color:#A9B7A2;">BBMP workspace</div>', unsafe_allow_html=True)
    st.markdown('<h2 style="margin:0; font-size: clamp(1.9rem, 3vw, 2.8rem); color: #0d1c12; letter-spacing:-0.06em;">Operational dispatch and route prioritisation.</h2>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Critical zones", "7")
    col2.metric("Crew assignments", "14")
    col3.metric("Avg SLA", "3.4h")

    hotspot_df = pd.DataFrame([
        {"lat": 12.9716, "lon": 77.5946, "segment": "S-104", "priority": "Critical", "gdi": 18.6, "status": "Dispatch ready"},
        {"lat": 12.9352, "lon": 77.6245, "segment": "S-207", "priority": "High", "gdi": 13.4, "status": "Assigned"},
        {"lat": 12.9784, "lon": 77.6408, "segment": "S-312", "priority": "Medium", "gdi": 9.2, "status": "Monitoring"},
    ])

    map_col, list_col = st.columns([1.3, 1.0])
    with map_col:
        st.subheader("Hotspot map")
        st.map(hotspot_df[["lat", "lon"]], zoom=11)
    with list_col:
        st.subheader("Priority queue")
        st.dataframe(
            hotspot_df[["segment", "priority", "gdi", "status"]].rename(columns={"segment": "Segment", "priority": "Priority", "gdi": "GDI", "status": "Status"}),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    dispatch_col, route_col = st.columns(2)
    with dispatch_col:
        st.subheader("Dispatch board")
        st.dataframe(pd.DataFrame([
            {"Crew": "C-12", "Zone": "MG Road", "Load": "2 trucks", "ETA": "35 min"},
            {"Crew": "C-07", "Zone": "Koramangala", "Load": "1 truck", "ETA": "52 min"},
            {"Crew": "C-21", "Zone": "Indiranagar", "Load": "3 teams", "ETA": "1h 10m"},
        ]), use_container_width=True, hide_index=True)

    with route_col:
        st.subheader("Route readiness")
        st.dataframe(pd.DataFrame([
            {"Route": "R-14", "Length": "4.6 km", "Priority": "Critical", "Status": "Ready"},
            {"Route": "R-08", "Length": "3.1 km", "Priority": "High", "Status": "In progress"},
            {"Route": "R-22", "Length": "5.8 km", "Priority": "Medium", "Status": "Queued"},
        ]), use_container_width=True, hide_index=True)

    st.markdown('</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="EVS Waste Intelligence", page_icon="🌿", layout="wide")
    _apply_theme()

    if "active_view" not in st.session_state:
        st.session_state.active_view = "overview"

    nav_config = _navigation_config()
    workspace_labels = [item["label"] for item in nav_config["workspaces"]]
    workspace = st.sidebar.radio(" Workspaces ", workspace_labels, index=0)
    st.session_state.workspace_name = workspace

    st.markdown('<div class="topbar-shell">', unsafe_allow_html=True)
    _render_nav(st.session_state.active_view)
    st.markdown('</div>', unsafe_allow_html=True)

    if workspace == "NGO Workspace":
        _render_ngo_workspace()
    elif workspace == "BBMP Workspace":
        _render_bbmp_workspace()
    elif st.session_state.active_view == "monitoring":
        _render_monitoring_panel()
    elif st.session_state.active_view == "impact":
        _render_feature_cards()
        _render_monitoring_panel()
    elif st.session_state.active_view == "pipeline":
        _render_pipeline_cards()
    else:
        _render_hero()
        _render_metrics()
        _render_feature_cards()
        _render_monitoring_panel()
        _render_pipeline_cards()

    _render_footer()


if __name__ == "__main__":
    main()
