"""
map_generator.py
================
Module 10 — Folium interactive heatmap/choropleth generation.

Takes a list of Segments (with GPS coordinates) and their GDI scores and
produces a Folium HTML map with colour-coded segment markers/polylines.

When a segment has no GPS coordinates (image-only mode), it is listed in a
summary table overlay but not plotted on the map.

Usage
-----
    from src.map_generator import MapGenerator
    from src.config_loader import load_config

    cfg = load_config()
    gen = MapGenerator(cfg)
    out_path = gen.generate(segments, segment_reports, output_path="output/gdi_map.html")

Dependencies
------------
    pip install folium

Design constraints
------------------
- No imports from modules 1–9 (except gps_processor and gdi_calculator data structures).
- Uses pathlib.Path throughout.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)

# Grade → HEX colour (consistent with reporter.py)
_GRADE_COLORS: dict[str, str] = {
    "Very Clean": "#2ecc71",
    "Clean":      "#a8e063",
    "Moderate":   "#f39c12",
    "Dirty":      "#e74c3c",
    "Very Dirty": "#8e44ad",
    "Unknown":    "#95a5a6",
}

_GRADE_FILL_OPACITY = 0.7
_GRADE_LINE_WEIGHT = 5


# ---------------------------------------------------------------------------
# MapGenerator
# ---------------------------------------------------------------------------

class MapGenerator:
    """
    Build a Folium interactive HTML map from GDI results.

    Parameters
    ----------
    cfg : Config
        Full project config (uses output section for default path).
    """

    def __init__(self, cfg) -> None:
        self._cfg = cfg

    def generate(
        self,
        segments: List,
        segment_reports: List,
        *,
        output_path: Optional[Union[str, Path]] = None,
        worker_alerts: Optional[List] = None,
    ) -> Path:
        """
        Produce a Folium map with colour-coded GDI segments.

        Parameters
        ----------
        segments : List[Segment]
            GPS-tagged segment geometries from gps_processor.
        segment_reports : List[SegmentReport]
            GDI results from gdi_calculator (must have matching segment_id).
        output_path : str | Path, optional
            Destination HTML file.  Defaults to cfg.output.map_html.

        Returns
        -------
        Path
            Absolute path to the written HTML file.

        Raises
        ------
        ImportError
            If folium is not installed.
        """
        try:
            import folium
        except ImportError as e:
            raise ImportError(
                "folium is required for map generation.  Run: pip install folium"
            ) from e

        try:
            dest = Path(output_path or self._cfg.output.map_html)
        except AttributeError:
            dest = Path(output_path or "output/gdi_map.html")

        dest.parent.mkdir(parents=True, exist_ok=True)

        # Index reports by segment_id for fast lookup
        report_index: Dict[str, object] = {r.segment_id: r for r in segment_reports}

        alerts_by_segment: Dict[str, List] = {}
        for alert in worker_alerts or []:
            alerts_by_segment.setdefault(alert.segment_id, []).append(alert)

        # Find map centre from segments that have GPS
        gps_segs = [s for s in segments if s.has_gps and s.centre_lat and s.centre_lon]
        manual_segs = [s for s in segments if not s.has_gps]

        if gps_segs:
            centre_lat = sum(s.centre_lat for s in gps_segs) / len(gps_segs)
            centre_lon = sum(s.centre_lon for s in gps_segs) / len(gps_segs)
            zoom = 14
        else:
            # Bengaluru city centre as fallback
            centre_lat, centre_lon = 12.9716, 77.5946
            zoom = 11

        fmap = folium.Map(
            location=[centre_lat, centre_lon],
            zoom_start=zoom,
            tiles="CartoDB positron",
        )

        # Add GPS-tagged segments as polylines + circle markers
        for seg in gps_segs:
            report = report_index.get(seg.segment_id)
            if report is None:
                continue

            color = _GRADE_COLORS.get(report.grade, _GRADE_COLORS["Unknown"])
            popup_html = self._make_popup(
                seg, report, alerts_by_segment.get(seg.segment_id)
            )

            # Draw track as polyline if we have GPS points
            if seg.gps_points and len(seg.gps_points) >= 2:
                coords = [(p.latitude, p.longitude) for p in seg.gps_points]
                folium.PolyLine(
                    coords,
                    color=color,
                    weight=_GRADE_LINE_WEIGHT,
                    opacity=_GRADE_FILL_OPACITY,
                    popup=folium.Popup(popup_html, max_width=320),
                    tooltip=f"{seg.segment_id} — {report.grade} (GDI {report.gdi:.2f})",
                ).add_to(fmap)
            else:
                # Draw circle marker at centre
                folium.CircleMarker(
                    location=[seg.centre_lat, seg.centre_lon],
                    radius=12,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=_GRADE_FILL_OPACITY,
                    popup=folium.Popup(popup_html, max_width=320),
                    tooltip=f"{seg.segment_id} — {report.grade} (GDI {report.gdi:.2f})",
                ).add_to(fmap)

        # Add manual (image-only) segments as a custom control box
        if manual_segs:
            manual_html = self._make_manual_overlay(manual_segs, report_index)
            fmap.get_root().html.add_child(folium.Element(manual_html))

        # Add legend
        legend_html = self._make_legend()
        fmap.get_root().html.add_child(folium.Element(legend_html))

        fmap.save(str(dest))
        logger.info(
            "Map written: %s (%d GPS segments, %d manual)",
            dest.resolve(), len(gps_segs), len(manual_segs),
        )
        return dest.resolve()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_popup(seg, report, segment_alerts: Optional[List] = None) -> str:
        dispatch_html = ""
        if segment_alerts:
            items = "".join(
                f"<li><b>{a.recipient_label}</b> ({a.channel}, {a.priority})</li>"
                for a in segment_alerts
            )
            dispatch_html = f"""
          <div style="margin-top:10px;padding:8px;background:#fdecea;border-radius:6px">
            <b>🚨 Worker dispatch (demo)</b>
            <ul style="margin:6px 0 0 16px;padding:0;font-size:0.85em">{items}</ul>
          </div>"""
        return f"""
        <div style="font-family:sans-serif; min-width:240px">
          <h4 style="margin:0 0 8px 0">{seg.segment_id}</h4>
          <table style="width:100%; border-collapse:collapse; font-size:0.9em">
            <tr><td><b>GDI Score</b></td><td>{report.gdi:.2f}</td></tr>
            <tr><td><b>CRI</b></td><td>{getattr(report, 'cri', 0.0):.2f} ({getattr(report, 'cri_band', 'Low')})</td></tr>
            <tr><td><b>Grade</b></td>
                <td><b style="color:{_GRADE_COLORS.get(report.grade,'#555')}">{report.grade}</b></td></tr>
            <tr><td><b>Items (N)</b></td><td>{report.individual_item_count}</td></tr>
            <tr><td><b>Piles</b></td><td>{report.pile_count}</td></tr>
            <tr><td><b>Bin present</b></td><td>{'Yes' if report.trash_bin_present else 'No'}</td></tr>
            <tr><td><b>Length</b></td><td>{report.segment_length_m:.1f} m</td></tr>
            <tr><td><b>Area</b></td><td>{report.area_m2:.1f} m²</td></tr>
          </table>
          {dispatch_html}
          <p style="font-size:0.75em; color:#888; margin-top:8px">
            ⚠️ Grades are provisional — not validated for Indian roads.
          </p>
        </div>"""

    @staticmethod
    def _make_manual_overlay(manual_segs, report_index) -> str:
        rows = ""
        for seg in manual_segs:
            report = report_index.get(seg.segment_id)
            if report is None:
                continue
            color = _GRADE_COLORS.get(report.grade, "#95a5a6")
            rows += (
                f"<tr>"
                f"<td style='padding:4px 8px'>{seg.segment_id}</td>"
                f"<td style='padding:4px 8px'>{report.individual_item_count}</td>"
                f"<td style='padding:4px 8px'>{report.gdi:.2f}</td>"
                f"<td style='padding:4px 8px'>"
                f"<span style='background:{color};color:white;padding:2px 8px;"
                f"border-radius:10px;font-size:0.8em'>{report.grade}</span></td>"
                f"</tr>"
            )
        return f"""
        <div style="position:fixed;bottom:40px;left:10px;z-index:1000;background:white;
                    padding:12px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,.2);
                    font-family:sans-serif;font-size:0.85em;max-width:340px">
          <b>📋 Image-Only Segments (no GPS)</b>
          <table style="width:100%;margin-top:8px;border-collapse:collapse">
            <tr style="background:#f4f6f8">
              <th style="padding:4px 8px;text-align:left">ID</th>
              <th style="padding:4px 8px;text-align:left">N</th>
              <th style="padding:4px 8px;text-align:left">GDI</th>
              <th style="padding:4px 8px;text-align:left">Grade</th>
            </tr>
            {rows}
          </table>
        </div>"""

    @staticmethod
    def _make_legend() -> str:
        items = "".join(
            f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px'>"
            f"<div style='width:16px;height:16px;border-radius:3px;background:{color}'></div>"
            f"<span>{grade}</span></div>"
            for grade, color in _GRADE_COLORS.items() if grade != "Unknown"
        )
        return f"""
        <div style="position:fixed;top:80px;right:10px;z-index:1000;background:white;
                    padding:12px 16px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,.2);
                    font-family:sans-serif;font-size:0.85em">
          <b>GDI Grade</b>
          <div style="margin-top:8px">{items}</div>
          <p style="font-size:0.75em;color:#888;margin:8px 0 0 0">Provisional thresholds</p>
        </div>"""
