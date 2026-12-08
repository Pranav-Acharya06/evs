"""
reporter.py
===========
Module 12 — CSV export and HTML report generation.

Takes the final list of SegmentReport objects (from gdi_calculator) and
produces:
  1. results.csv  — machine-readable, one row per segment
  2. report.html  — human-readable summary with styling

Usage
-----
    from src.reporter import Reporter
    from src.config_loader import load_config

    cfg = load_config()
    reporter = Reporter(cfg)
    reporter.save_csv(segment_reports, output_path="output/results.csv")
    reporter.save_html(segment_reports, output_path="output/report.html")

Design constraints
------------------
- No imports from modules 1–11 (except gdi_calculator data structures).
- Pure I/O: no computation, no business logic.
- Uses pathlib.Path throughout.
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

logger = logging.getLogger(__name__)

# Grade → colour mapping for HTML report
_GRADE_COLORS: dict[str, str] = {
    "Very Clean": "#2ecc71",
    "Clean":      "#a8e063",
    "Moderate":   "#f39c12",
    "Dirty":      "#e74c3c",
    "Very Dirty": "#8e44ad",
    "Unknown":    "#95a5a6",
}

# CSV column order
_CSV_COLUMNS = [
    "segment_id",
    "segment_length_m",
    "strip_width_m",
    "area_m2",
    "individual_item_count",
    "individual_litter_density",
    "pile_count",
    "trash_bin_present",
    "gdi",
    "grade",
    "normalization_factor",
    "cri",
    "cri_band",
    "degradable_count",
    "non_degradable_count",
]


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------

class Reporter:
    """
    Serialize pipeline results to CSV and HTML.

    Parameters
    ----------
    cfg : Config
        Full project config (uses output section for default paths).
    """

    def __init__(self, cfg) -> None:
        self._cfg = cfg

    # ------------------------------------------------------------------
    # CSV export
    # ------------------------------------------------------------------

    def save_csv(
        self,
        reports: List,
        *,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Write segment results to a CSV file.

        Parameters
        ----------
        reports : List[SegmentReport]
            Output from gdi_calculator.compute_segment_report().
        output_path : str | Path, optional
            Destination file.  Defaults to cfg.output.results_csv.

        Returns
        -------
        Path
            Absolute path to the written CSV.
        """
        try:
            dest = Path(output_path or self._cfg.output.results_csv)
        except AttributeError:
            dest = Path(output_path or "output/segment_results.csv")

        dest.parent.mkdir(parents=True, exist_ok=True)

        with dest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for r in reports:
                writer.writerow(self._report_to_dict(r))

        logger.info("CSV written: %s (%d rows)", dest.resolve(), len(reports))
        return dest.resolve()

    # ------------------------------------------------------------------
    # HTML report
    # ------------------------------------------------------------------

    def save_html(
        self,
        reports: List,
        *,
        output_path: Optional[Union[str, Path]] = None,
        title: str = "GDI Pipeline Report",
    ) -> Path:
        """
        Write a styled HTML summary report.

        Parameters
        ----------
        reports : List[SegmentReport]
        output_path : str | Path, optional
        title : str

        Returns
        -------
        Path
            Absolute path to the written HTML.
        """
        try:
            dest = Path(output_path or self._cfg.output.report_html)
        except AttributeError:
            dest = Path(output_path or "output/report.html")

        dest.parent.mkdir(parents=True, exist_ok=True)
        html = self._build_html(reports, title)

        with dest.open("w", encoding="utf-8") as fh:
            fh.write(html)

        logger.info("HTML report written: %s", dest.resolve())
        return dest.resolve()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _report_to_dict(r) -> dict:
        return {
            "segment_id":               r.segment_id,
            "segment_length_m":         round(r.segment_length_m, 2),
            "strip_width_m":            round(r.strip_width_m, 2),
            "area_m2":                  round(r.area_m2, 2),
            "individual_item_count":    r.individual_item_count,
            "individual_litter_density": round(r.individual_litter_density, 6),
            "pile_count":               r.pile_count,
            "trash_bin_present":        r.trash_bin_present,
            "gdi":                      round(r.gdi, 4),
            "grade":                    r.grade,
            "normalization_factor":     r.normalization_factor,
            "cri":                      round(getattr(r, "cri", 0.0), 4),
            "cri_band":                 getattr(r, "cri_band", "Low"),
            "degradable_count":         getattr(r, "degradable_count", 0),
            "non_degradable_count":     getattr(r, "non_degradable_count", 0),
        }

    def _build_html(self, reports: List, title: str) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")

        # Summary stats
        n_segs = len(reports)
        total_items = sum(r.individual_item_count for r in reports)
        avg_gdi = (sum(r.gdi for r in reports) / n_segs) if n_segs else 0.0
        grade_counts: dict[str, int] = {}
        for r in reports:
            grade_counts[r.grade] = grade_counts.get(r.grade, 0) + 1

        # Table rows
        rows_html = ""
        for r in reports:
            color = _GRADE_COLORS.get(r.grade, _GRADE_COLORS["Unknown"])
            rows_html += f"""
            <tr>
                <td>{r.segment_id}</td>
                <td>{r.segment_length_m:.1f}</td>
                <td>{r.strip_width_m:.1f}</td>
                <td>{r.area_m2:.1f}</td>
                <td>{r.individual_item_count}</td>
                <td>{r.pile_count}</td>
                <td>{'Yes' if r.trash_bin_present else 'No'}</td>
                <td>{r.gdi:.2f}</td>
                <td><span class="grade-badge" style="background:{color}">{r.grade}</span></td>
            </tr>"""

        # Grade breakdown
        grade_breakdown_html = ""
        for grade, count in sorted(grade_counts.items()):
            color = _GRADE_COLORS.get(grade, "#95a5a6")
            grade_breakdown_html += (
                f'<span class="grade-badge" style="background:{color}">'
                f'{grade}: {count}</span> '
            )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          background: #f4f6f8; color: #2c3e50; margin: 0; padding: 20px; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
  .meta {{ color: #7f8c8d; font-size: 0.9em; margin-bottom: 24px; }}
  .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                   gap: 16px; margin-bottom: 32px; }}
  .stat-card {{ background: white; border-radius: 8px; padding: 20px;
                box-shadow: 0 2px 8px rgba(0,0,0,.08); text-align: center; }}
  .stat-value {{ font-size: 2em; font-weight: 700; color: #3498db; }}
  .stat-label {{ font-size: 0.85em; color: #7f8c8d; margin-top: 4px; }}
  .grade-badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px;
                  color: white; font-size: 0.85em; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border-radius: 8px; overflow: hidden;
           box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
  th {{ background: #2c3e50; color: white; padding: 12px 14px; text-align: left;
        font-size: 0.85em; text-transform: uppercase; letter-spacing: 0.05em; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #eee; font-size: 0.9em; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f8fafc; }}
  .disclaimer {{ background: #fff3cd; border: 1px solid #ffc107; border-radius: 6px;
                 padding: 12px 16px; margin-top: 24px; font-size: 0.85em; color: #856404; }}
</style>
</head>
<body>
<div class="container">
  <h1>📊 {title}</h1>
  <p class="meta">Generated: {now} &nbsp;|&nbsp; Segments: {n_segs}</p>

  <div class="summary-grid">
    <div class="stat-card">
      <div class="stat-value">{n_segs}</div>
      <div class="stat-label">Total Segments</div>
    </div>
    <div class="stat-card">
      <div class="stat-value">{total_items}</div>
      <div class="stat-label">Total Litter Items</div>
    </div>
    <div class="stat-card">
      <div class="stat-value">{avg_gdi:.2f}</div>
      <div class="stat-label">Average GDI</div>
    </div>
    <div class="stat-card">
      <div class="stat-value" style="font-size:1.2em">{grade_breakdown_html or 'N/A'}</div>
      <div class="stat-label">Grade Breakdown</div>
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th>Segment ID</th>
        <th>Length (m)</th>
        <th>Width (m)</th>
        <th>Area (m²)</th>
        <th>Items (N)</th>
        <th>Piles</th>
        <th>Bin?</th>
        <th>GDI</th>
        <th>Grade</th>
      </tr>
    </thead>
    <tbody>{rows_html}
    </tbody>
  </table>

  <div class="disclaimer">
    ⚠️ <strong>Provisional grades:</strong> GDI thresholds are adapted from the
    Clean Coast Index and have <em>not</em> been validated for Indian urban roads.
    Treat all grades as indicative until the validation procedure in
    docs/validation_plan.md is completed.
  </div>
</div>
</body>
</html>"""
