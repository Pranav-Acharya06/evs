from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

API_URL = "http://127.0.0.1:8000/analyze"


def _build_payload(item_counts: dict[str, int], segment_length_m: float, strip_width_m: float) -> dict:
    return {
        "item_counts": {k: int(v) for k, v in item_counts.items() if int(v) > 0},
        "segment_length_m": float(segment_length_m),
        "strip_width_m": float(strip_width_m),
    }


def _render_backend_summary(data: dict) -> None:
    categories = data.get("categories", [])
    if not categories:
        st.info("No waste categories returned by the backend.")
        return

    for item in categories:
        st.metric(
            label=item["waste_type"].replace("_", " ").title(),
            value=f"{item['share_percent']:.2f}%",
            delta=f"Priority {item['priority_score']:.2f}",
        )

    st.subheader("Category allocation")
    st.bar_chart({
        item["waste_type"].replace("_", " ").title(): item["share_percent"]
        for item in categories
    })

    st.subheader("Priority list")
    st.dataframe(
        [{
            "Waste Type": item["waste_type"].replace("_", " ").title(),
            "Count": item["count"],
            "Share %": item["share_percent"],
            "Priority Score": item["priority_score"],
            "Criticality": item["criticality"],
        } for item in categories],
        use_container_width=True,
    )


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


def main() -> None:
    st.set_page_config(page_title="EVS Waste Intelligence", layout="wide")
    st.title("🗺️ EVS Waste Intelligence")
    st.caption("Front-end → API → AI interface pipeline for roadside litter analysis")

    with st.sidebar:
        st.header("Segment setup")
        segment_length_m = st.number_input("Segment length L (m)", min_value=10.0, max_value=500.0, value=100.0, step=10.0)
        strip_width_m = st.number_input("Strip width W (m)", min_value=0.5, max_value=20.0, value=2.0, step=0.5)
        confidence_threshold = st.slider("Detection confidence", min_value=0.10, max_value=0.90, value=0.35, step=0.05)
        garbage_only = st.checkbox("Filter to garbage classes only", value=True)

    uploaded = st.file_uploader("Upload a roadside image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        st.info("Upload a photo to run the EVS pipeline from the front-end into the backend summary service.")
        st.stop()

    file_bytes = uploaded.read()
    nparr = np.frombuffer(file_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Could not decode the uploaded image.")
        st.stop()

    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    if st.button("Run EVS analysis", type="primary"):
        with st.spinner("Running detection and GDI pipeline…"):
            detections, segment_count, report = _run_local_analysis(
                image_bgr,
                length_m=segment_length_m,
                width_m=strip_width_m,
                conf_threshold=confidence_threshold,
                garbage_only=garbage_only,
            )

        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Detections", len(detections))
        col_b.metric("Items in segment", segment_count.individual_item_count)
        col_c.metric("GDI", f"{report.gdi:.2f}")
        col_d.metric("Grade", report.grade)

        if segment_count.class_breakdown:
            st.subheader("Detected classes")
            st.bar_chart({k.replace("_", " ").title(): v for k, v in segment_count.class_breakdown.items()})

        payload = _build_payload(segment_count.class_breakdown, segment_length_m=segment_length_m, strip_width_m=strip_width_m)

        try:
            response = requests.post(API_URL, json=payload, timeout=10)
            response.raise_for_status()
            data = response.json()
            st.subheader("Backend summary")
            _render_backend_summary(data)
        except Exception as exc:
            st.warning(f"Backend unavailable ({exc}); showing local fallback summary.")
            from src.waste_analytics import WasteType, summarize_waste_distribution

            category_counts = {
                WasteType.DRY_WASTE: max(segment_count.individual_item_count, 0),
                WasteType.WET_WASTE: 0,
                WasteType.E_WASTE: 0,
            }
            summary = summarize_waste_distribution(category_counts)
            for waste_type, score in summary.items():
                st.metric(
                    label=waste_type.value.replace("_", " ").title(),
                    value=f"{score.share_percent:.2f}%",
                    delta=f"Priority {score.priority_score:.2f}",
                )


if __name__ == "__main__":
    main()
