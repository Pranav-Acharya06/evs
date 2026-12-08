"""
alert_engine.py
===============
Phase 7 demo — generate worker dispatch alerts from GDI pipeline results.

Evaluates segment reports against ``config/civic.yaml`` and produces alert
records for authority crews (BSWML, BBMP, BDA) and volunteer task queues
(NSS, open volunteers).  Persists JSON + HTML for Review demos.

No external notifications are sent in this stub.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CIVIC = Path(__file__).resolve().parent.parent / "config" / "civic.yaml"


@dataclass(frozen=True)
class WorkerAlert:
    """Single dispatch record derived from one segment report."""

    alert_id: str
    segment_id: str
    gdi: float
    grade: str
    individual_item_count: int
    channel: str  # "authority" | "volunteer"
    recipient_id: str
    recipient_label: str
    priority: str  # "high" | "medium" | "low"
    message: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class CivicConfig:
    enabled: bool
    authority_min_gdi: float
    authority_grades: frozenset[str]
    volunteer_min_gdi: float
    volunteer_grades: frozenset[str]
    authority_recipients: List[dict]
    volunteer_recipients: List[dict]
    alerts_json: str
    alerts_html: str


def load_civic_config(path: Optional[Union[str, Path]] = None) -> CivicConfig:
    cfg_path = Path(path or _DEFAULT_CIVIC)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Civic config not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    alerts = raw.get("alerts") or {}
    auth = alerts.get("authority") or {}
    vol = alerts.get("volunteer") or {}
    recipients = raw.get("recipients") or {}
    output = raw.get("output") or {}

    return CivicConfig(
        enabled=bool(alerts.get("enabled", True)),
        authority_min_gdi=float(auth.get("min_gdi", 10.0)),
        authority_grades=frozenset(auth.get("grades") or ["Dirty", "Very Dirty"]),
        volunteer_min_gdi=float(vol.get("min_gdi", 5.0)),
        volunteer_grades=frozenset(
            vol.get("grades") or ["Moderate", "Dirty", "Very Dirty"]
        ),
        authority_recipients=list(recipients.get("authority") or []),
        volunteer_recipients=list(recipients.get("volunteer") or []),
        alerts_json=str(output.get("alerts_json", "output/worker_alerts.json")),
        alerts_html=str(output.get("alerts_html", "output/worker_alerts.html")),
    )


def _priority(gdi: float, grade: str) -> str:
    if grade == "Very Dirty" or gdi >= 20:
        return "high"
    if grade == "Dirty" or gdi >= 10:
        return "medium"
    return "low"


def _needs_authority(report, civic: CivicConfig) -> bool:
    return (report.grade in civic.authority_grades or report.gdi >= civic.authority_min_gdi
            or getattr(report, "cri_band", "Low") == "Critical")


def _needs_volunteer(report, civic: CivicConfig) -> bool:
    return report.grade in civic.volunteer_grades or report.gdi >= civic.volunteer_min_gdi


def _coords_for_segment(segment) -> tuple[Optional[float], Optional[float]]:
    if segment is None:
        return None, None
    if getattr(segment, "centre_lat", None) and getattr(segment, "centre_lon", None):
        return float(segment.centre_lat), float(segment.centre_lon)
    points = getattr(segment, "gps_points", None) or []
    if points:
        return float(points[0].latitude), float(points[0].longitude)
    return None, None


def evaluate_worker_alerts(
    segment_reports: Sequence,
    segments_by_id: Optional[Mapping[str, object]] = None,
    *,
    civic: Optional[CivicConfig] = None,
    civic_path: Optional[Union[str, Path]] = None,
) -> List[WorkerAlert]:
    """
    Build worker alert records for all segments that cross civic thresholds.
    """
    civic = civic or load_civic_config(civic_path)
    if not civic.enabled:
        return []

    segments_by_id = segments_by_id or {}
    alerts: List[WorkerAlert] = []

    for report in segment_reports:
        seg = segments_by_id.get(report.segment_id)
        lat, lon = _coords_for_segment(seg)
        pri = _priority(report.gdi, report.grade)

        if _needs_authority(report, civic):
            for rec in civic.authority_recipients:
                grade_filter = rec.get("notify_for_grades")
                if grade_filter and report.grade not in grade_filter:
                    continue
                alerts.append(
                    WorkerAlert(
                        alert_id=str(uuid.uuid4()),
                        segment_id=report.segment_id,
                        gdi=report.gdi,
                        grade=report.grade,
                        individual_item_count=report.individual_item_count,
                        channel="authority",
                        recipient_id=str(rec.get("id", "authority")),
                        recipient_label=str(rec.get("label", "Authority")),
                        priority=pri,
                        message=(
                            f"Cleanup dispatch: {report.segment_id} — "
                            f"GDI {report.gdi:.2f} ({report.grade}), "
                            f"N={report.individual_item_count} items."
                        ),
                        latitude=lat,
                        longitude=lon,
                    )
                )

        if _needs_volunteer(report, civic):
            for rec in civic.volunteer_recipients:
                alerts.append(
                    WorkerAlert(
                        alert_id=str(uuid.uuid4()),
                        segment_id=report.segment_id,
                        gdi=report.gdi,
                        grade=report.grade,
                        individual_item_count=report.individual_item_count,
                        channel="volunteer",
                        recipient_id=str(rec.get("id", "volunteer")),
                        recipient_label=str(rec.get("label", "Volunteers")),
                        priority=pri,
                        message=(
                            f"Volunteer task open: {report.segment_id} — "
                            f"GDI {report.gdi:.2f} ({report.grade}). "
                            f"Claim via dashboard (demo)."
                        ),
                        latitude=lat,
                        longitude=lon,
                    )
                )

    logger.info(
        "Worker alerts: %d notification(s) for %d segment(s)",
        len(alerts),
        len(segment_reports),
    )
    return alerts


def save_alerts_json(
    alerts: Sequence[WorkerAlert],
    output_path: Union[str, Path],
) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "alert_count": len(alerts),
        "alerts": [asdict(a) for a in alerts],
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest.resolve()


def save_alerts_html(
    alerts: Sequence[WorkerAlert],
    output_path: Union[str, Path],
) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if not alerts:
        body = """
        <p style="color:#2ecc71;font-size:1.1em">
          ✅ No worker dispatch required — all segments below alert thresholds.
        </p>"""
    else:
        rows = ""
        for a in alerts:
            badge = "#e74c3c" if a.channel == "authority" else "#3498db"
            coord = (
                f"{a.latitude:.5f}, {a.longitude:.5f}"
                if a.latitude is not None and a.longitude is not None
                else "— (no GPS)"
            )
            rows += f"""
            <tr>
              <td><span style="background:{badge};color:white;padding:2px 8px;border-radius:4px">
                {a.channel}</span></td>
              <td>{a.recipient_label}</td>
              <td>{a.segment_id}</td>
              <td>{a.gdi:.2f}</td>
              <td><b>{a.grade}</b></td>
              <td>{a.priority}</td>
              <td>{coord}</td>
              <td style="max-width:280px">{a.message}</td>
            </tr>"""

        body = f"""
        <p><b>{len(alerts)}</b> dispatch notification(s) generated (demo — not sent externally).</p>
        <table>
          <thead>
            <tr>
              <th>Channel</th><th>Recipient</th><th>Segment</th><th>GDI</th>
              <th>Grade</th><th>Priority</th><th>Location</th><th>Message</th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Worker Alerts — GDI Pipeline (Demo)</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; color: #2c3e50; }}
    h1 {{ font-size: 1.5rem; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; margin-top: 16px; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f4f6f8; }}
    .note {{ background: #fff3cd; padding: 12px; border-radius: 6px; margin-top: 20px; font-size: 0.85rem; }}
  </style>
</head>
<body>
  <h1>🚨 Worker dispatch board (demo)</h1>
  <p>BSWML / BBMP / BDA authority alerts and NSS / open volunteer tasks from the latest pipeline run.</p>
  {body}
  <div class="note">
    ⚠️ Simulation only — no SMS/email/push. Full Phase 7 will persist alerts in a database and notify real crews.
  </div>
</body>
</html>"""
    dest.write_text(html, encoding="utf-8")
    return dest.resolve()


def save_worker_alerts(
    alerts: Sequence[WorkerAlert],
    civic: CivicConfig,
    *,
    project_root: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> tuple[Path, Path]:
    root = Path(project_root or Path(__file__).resolve().parent.parent)
    if output_dir:
        out = Path(output_dir)
        json_path = out / "worker_alerts.json"
        html_path = out / "worker_alerts.html"
    else:
        json_path = root / civic.alerts_json
        html_path = root / civic.alerts_html
    return save_alerts_json(alerts, json_path), save_alerts_html(alerts, html_path)


def alerts_for_segment(
    alerts: Sequence[WorkerAlert],
    segment_id: str,
) -> List[WorkerAlert]:
    return [a for a in alerts if a.segment_id == segment_id]
