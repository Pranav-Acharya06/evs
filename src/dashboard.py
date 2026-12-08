"""
dashboard.py
============
Module 11 — Streamlit interactive dashboard for the GDI pipeline.

Provides a web UI where the user can:
  1. Upload an image (or select one from disk)
  2. Enter segment geometry (length L, width W)
  3. Run YOLO detection and see annotated results
  4. See the GDI score, grade, and detected-item breakdown

Run with:
    streamlit run src/dashboard.py

Or from project root:
    python -m streamlit run src/dashboard.py

Design constraints
------------------
- Runs entirely on CPU (no GPU).
- Model is cached across reruns with @st.cache_resource.
- Uses pathlib.Path throughout.
"""

from __future__ import annotations

import sys
import tempfile
import logging
from pathlib import Path

# Ensure src/ is importable regardless of working directory
sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Grade colour map (CSS colours)
# ---------------------------------------------------------------------------
_GRADE_COLORS: dict[str, str] = {
    "Very Clean": "#2ecc71",
    "Clean":      "#a8e063",
    "Moderate":   "#f39c12",
    "Dirty":      "#e74c3c",
    "Very Dirty": "#8e44ad",
    "Unknown":    "#95a5a6",
}

_GRADE_EMOJIS: dict[str, str] = {
    "Very Clean": "✨",
    "Clean":      "🟢",
    "Moderate":   "🟡",
    "Dirty":      "🔴",
    "Very Dirty": "🟣",
    "Unknown":    "⚪",
}


# ---------------------------------------------------------------------------
# Cached resource loader
# ---------------------------------------------------------------------------

def _get_streamlit():
    try:
        import streamlit as st
        return st
    except ImportError:
        raise ImportError("streamlit is not installed. Run: pip install streamlit")


def _load_config_cached(st):
    @st.cache_resource(show_spinner="Loading configuration…")
    def _load():
        from src.config_loader import load_config
        return load_config()
    return _load()


def _load_detector_cached(st, cfg):
    @st.cache_resource(show_spinner="Loading YOLO model (first run may download weights)…")
    def _load(_cfg):
        from src.detector import Detector
        det = Detector(_cfg.detector)
        det.warm_up()
        return det
    return _load(cfg)


# ---------------------------------------------------------------------------
# Annotation helper
# ---------------------------------------------------------------------------

def _annotate_image(image_bgr, detections):
    """Draw bounding boxes on a BGR image. Returns annotated BGR array."""
    import cv2
    import numpy as np

    annotated = image_bgr.copy()
    colors_by_class: dict[str, tuple] = {}

    for det in detections:
        # Assign a stable colour per class
        if det.class_name not in colors_by_class:
            h = hash(det.class_name) % 360
            import colorsys
            r, g, b = colorsys.hsv_to_rgb(h / 360.0, 0.8, 0.9)
            colors_by_class[det.class_name] = (int(b * 255), int(g * 255), int(r * 255))

        color = colors_by_class[det.class_name]
        x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

def main():
    st = _get_streamlit()
    import cv2
    import numpy as np

    st.set_page_config(
        page_title="GDI Pipeline — Roadside Garbage Density",
        page_icon="🗺️",
        layout="wide",
    )

    # ── Header ───────────────────────────────────────────────────────────
    st.markdown("""
    <style>
      .main-header { font-size: 2rem; font-weight: 700; color: #2c3e50; }
      .sub-header  { color: #7f8c8d; margin-top: -8px; margin-bottom: 24px; }
      .gdi-score   { font-size: 3rem; font-weight: 800; text-align: center; }
      .grade-box   { border-radius: 12px; padding: 16px 24px; text-align: center;
                     color: white; font-size: 1.4rem; font-weight: 700; }
      .metric-card { background: #f8fafc; border-radius: 8px; padding: 16px;
                     border: 1px solid #e2e8f0; }
      .disclaimer  { background: #fff3cd; border: 1px solid #ffc107;
                     border-radius: 6px; padding: 10px 14px;
                     font-size: 0.82rem; color: #856404; }
    </style>
    <div class="main-header">🗺️ Roadside Garbage Density Index (GDI)</div>
    <div class="sub-header">Upload an image → detect litter → compute GDI score</div>
    """, unsafe_allow_html=True)

    # ── Load config & model ───────────────────────────────────────────────
    try:
        cfg = _load_config_cached(st)
    except Exception as e:
        st.error(f"❌ Config load failed: {e}")
        st.stop()

    # ── Sidebar — inputs ─────────────────────────────────────────────────
    with st.sidebar:
        st.header("📐 Segment Geometry")
        survey_mode = st.radio(
            "Survey mode",
            ["Single Photo (5 m)", "Road Segment (100 m)"],
            index=0,
            help="Use Single Photo (~5 m footprint) for individual images, or Road Segment (100 m) for full street surveys.",
        )
        default_len = 5.0 if survey_mode.startswith("Single Photo") else float(cfg.segments.default_length_m)
        length_m = st.number_input(
            "Segment length L (m)",
            min_value=1.0,
            max_value=float(cfg.segments.max_length_m),
            value=default_len,
            step=1.0 if survey_mode.startswith("Single Photo") else 10.0,
            help="Length of the surveyed road area in metres (~5 m for a single camera frame).",
        )
        width_m = st.number_input(
            "Strip width W (m)",
            min_value=0.5,
            max_value=20.0,
            value=float(cfg.gdi.strip_width_m),
            step=0.5,
            help="Width of the roadside strip covered by the camera. Calibrate for your setup.",
        )

        st.divider()
        st.header("🔧 Model Settings")
        conf_thresh = st.slider(
            "Confidence threshold",
            min_value=0.10, max_value=0.90,
            value=float(cfg.detector.confidence_threshold),
            step=0.05,
        )
        garbage_only = st.checkbox(
            "Filter to garbage classes only",
            value=True,
            help="Uncheck to show all YOLO detections (including people, vehicles…)",
        )

        st.divider()
        weights_label = Path(cfg.detector.weights_path).name
        is_coco_weights = weights_label.startswith("yolo11")
        if is_coco_weights:
            st.markdown("""
            <div class="disclaimer">
            ⚠️ <b>Provisional model:</b> Using COCO pretrained weights as a proxy.
            Garbage-class detections are approximate until domain-specific weights
            are trained.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="disclaimer">
            ✅ <b>Trained waste model active:</b> <code>{cfg.detector.weights_path}</code>
            </div>
            """, unsafe_allow_html=True)

    # ── Image upload ──────────────────────────────────────────────────────
    col_upload, col_result = st.columns([1, 1.2], gap="large")

    with col_upload:
        st.subheader("📷 Input Image")
        uploaded = st.file_uploader(
            "Upload a roadside image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
        )

        if uploaded is None:
            st.info("👆 Upload a JPG/PNG image to begin.")
            st.stop()

        # Decode image
        file_bytes = uploaded.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image_bgr is None:
            st.error("❌ Could not decode the uploaded image.")
            st.stop()

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        st.image(image_rgb, caption="Original image", width="stretch")

    # ── Run pipeline ──────────────────────────────────────────────────────
    run_button = st.button("🚀 Run GDI Analysis", type="primary", use_container_width=True)

    if not run_button:
        st.stop()

    with st.spinner("Running YOLO detection…"):
        try:
            from src.detector import Detector
            # Create a temporary DetectorConfig-like object with sidebar overrides
            class _OverrideCfg:
                weights_path = cfg.detector.weights_path
                confidence_threshold = conf_thresh
                iou_threshold = cfg.detector.iou_threshold
                device = cfg.detector.device
                inference_size = cfg.video.inference_size

            detector = Detector(_OverrideCfg(), garbage_only=garbage_only)
            detections = detector.run(image_bgr)
        except Exception as e:
            st.error(f"❌ Detection failed: {e}")
            st.stop()

    with st.spinner("Computing GDI…"):
        from src.item_counter import count_single_image
        from src.gdi_calculator import calculate_segment_report

        segment_count = count_single_image(detections, segment_id="upload_0")

        report = calculate_segment_report(
            segment_id="upload_0",
            individual_item_count=segment_count.individual_item_count,
            pile_count=segment_count.pile_count,
            trash_bin_count=1 if segment_count.trash_bin_present else 0,
            segment_length_m=length_m,
            strip_width_m=width_m,
        )

    # ── Results ───────────────────────────────────────────────────────────
    with col_result:
        st.subheader("🔍 Annotated Detections")
        annotated_bgr = _annotate_image(image_bgr, detections)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption=f"{len(detections)} detections", width="stretch")

    st.divider()

    # GDI score cards
    c1, c2, c3, c4 = st.columns(4)
    grade_color = _GRADE_COLORS.get(report.grade, "#95a5a6")
    grade_emoji = _GRADE_EMOJIS.get(report.grade, "⚪")

    with c1:
        st.metric("GDI Score", f"{report.gdi:.2f}")
    with c2:
        st.markdown(
            f'<div class="grade-box" style="background:{grade_color}">'
            f'{grade_emoji} {report.grade}</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.metric("Items detected (N)", report.individual_item_count)
    with c4:
        st.metric("Survey area (m²)", f"{report.area_m2:.1f}")

    st.divider()

    # Worker dispatch (Phase 7 demo)
    from src.alert_engine import evaluate_worker_alerts, load_civic_config

    civic = load_civic_config()
    worker_alerts = evaluate_worker_alerts([report], civic=civic)

    st.subheader("🚨 Worker dispatch (demo)")
    if worker_alerts:
        st.markdown(
            "<p>Pipeline triggered notifications for Bengaluru crews and volunteers "
            "(simulation — nothing sent outside this app).</p>",
            unsafe_allow_html=True,
        )
        auth = [a for a in worker_alerts if a.channel == "authority"]
        vol = [a for a in worker_alerts if a.channel == "volunteer"]
        if auth:
            st.markdown("**Authority alerts (BSWML / BBMP / BDA)**")
            for a in auth:
                st.error(f"**{a.recipient_label}** — {a.message}")
        if vol:
            st.markdown("**Volunteer tasks (NSS / open signup)**")
            for a in vol:
                st.info(f"**{a.recipient_label}** — {a.message}")
    else:
        st.success(
            "No dispatch needed — GDI/grade is below civic alert thresholds "
            f"(authority ≥ {civic.authority_min_gdi} or Dirty+; "
            f"volunteer ≥ {civic.volunteer_min_gdi} or Moderate+)."
        )

    st.divider()

    # Detailed breakdown
    col_detail, col_classes = st.columns(2)
    with col_detail:
        st.subheader("📋 Measurement Details")
        details = {
            "Segment length (L)": f"{report.segment_length_m:.1f} m",
            "Strip width (W)":    f"{report.strip_width_m:.1f} m",
            "Survey area (A)":    f"{report.area_m2:.1f} m²",
            "Individual items (N)": report.individual_item_count,
            "Piles detected":     report.pile_count,
            "Trash bin present":  "Yes" if report.trash_bin_present else "No",
            "Litter density":     f"{report.individual_litter_density:.4f} items/m²",
            "GDI formula":        f"({report.individual_item_count} / {report.area_m2:.1f}) × {report.normalization_factor} = {report.gdi:.2f}",
        }
        for k, v in details.items():
            col_k, col_v = st.columns([1.2, 1])
            col_k.markdown(f"**{k}**")
            col_v.markdown(str(v))

    with col_classes:
        st.subheader("🗑️ Class Breakdown")
        if segment_count.class_breakdown:
            import pandas as pd
            df = pd.DataFrame(
                list(segment_count.class_breakdown.items()),
                columns=["Class", "Count"],
            ).sort_values("Count", ascending=False)
            st.dataframe(df, hide_index=True, use_container_width=True)
        else:
            st.info("No litter items detected in this image.")

    st.divider()
    st.subheader("♻️ Waste category impacts")
    from src.waste_analytics import WasteType, build_waste_summary
    from src.cri_calculator import calculate_cri

    waste_summary = build_waste_summary(
        item_counts=dict(segment_count.class_breakdown or {}),
        segment_length_m=length_m,
        strip_width_m=width_m,
        normalization_factor=20.0,
    )

    cri = calculate_cri(dict(segment_count.class_breakdown or {}), waste_summary.area_m2)
    cri_col1, cri_col2, cri_col3 = st.columns(3)
    cri_col1.metric("CRI", f"{cri.cri:.2f}")
    cri_col2.metric("CRI band", cri.band)
    cri_col3.metric("Degradable / non-degradable", f"{cri.degradable_count} / {cri.non_degradable_count}")

    if waste_summary.total_items > 0:
        category_rows = [
            {
                "Waste Type": w.value.replace('_', ' ').title(),
                "Count": score.count,
                "Share %": score.share_percent,
                "Priority": score.priority_score,
                "Criticality": score.criticality,
            }
            for w, score in waste_summary.category_breakdown.items()
        ]
        import pandas as pd
        waste_df = pd.DataFrame(category_rows)
        st.dataframe(waste_df, use_container_width=True, hide_index=True)

        top_type = max(waste_summary.category_breakdown.items(), key=lambda item: item[1].priority_score)[0]
        top_score = waste_summary.category_breakdown[top_type]
        st.info(
            f"Highest-priority category: **{top_type.value.replace('_', ' ').title()}** "
            f"({top_score.priority_score:.2f} priority, {top_score.criticality})"
        )
    else:
        st.info("No waste categories were detected, so there is no category-level priority distribution to show.")

    # Disclaimer
    st.markdown("""
    <div class="disclaimer" style="margin-top:16px">
    ⚠️ <b>Provisional result:</b> Grade thresholds are adapted from the Clean Coast Index
    and have not been validated for Indian urban roads.  Treat all grades as
    indicative until the validation procedure in <code>docs/validation_plan.md</code>
    is completed.  Detection uses COCO pretrained proxy weights — accuracy will improve
    after domain-specific training.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
