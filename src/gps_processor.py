"""
gps_processor.py
================
Module 7 — GPS parsing and segment boundary creation.

Parses GPS logs (CSV or GPX format) and produces Segment objects with
geographic coordinates and computed lengths.  When no GPS data is available
the module operates in "image-only" mode using a user-supplied segment length.

Usage
-----
    from src.gps_processor import GPSProcessor, Segment
    from src.config_loader import load_config

    cfg = load_config()
    gps = GPSProcessor(cfg)

    # With GPS data (CSV)
    segments = gps.from_csv("path/to/gps_log.csv", segment_length_m=100)

    # Without GPS (image-only mode)
    segment = gps.make_manual_segment("seg_001", length_m=100.0)

CSV format expected
-------------------
    timestamp,latitude,longitude[,altitude_m][,accuracy_m]
    2026-10-01T09:00:00,12.9716,77.5946,920.0,3.5
    ...

GPX support requires gpxpy (pip install gpxpy).

Design constraints
------------------
- No imports from modules 8–12.
- Uses pathlib.Path throughout.
- Haversine distance computed internally (no external geo library required).
"""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from PIL import ExifTags, Image


def extract_exif_gps(image_path: str | Path) -> tuple[float, float] | None:
    """Return ``(latitude, longitude)`` from EXIF GPS metadata, if present."""
    image = Image.open(image_path)
    exif = image.getexif()
    gps_key = next((key for key, name in ExifTags.TAGS.items() if name == "GPSInfo"), None)
    if gps_key is None or gps_key not in exif:
        return None
    gps = exif.get_ifd(gps_key)
    values = {ExifTags.GPSTAGS.get(key, key): value for key, value in gps.items()}

    def decimal(value):
        return float(value[0]) + float(value[1]) / 60 + float(value[2]) / 3600

    try:
        latitude, longitude = decimal(values["GPSLatitude"]), decimal(values["GPSLongitude"])
        if values.get("GPSLatitudeRef") in ("S", b"S"):
            latitude = -latitude
        if values.get("GPSLongitudeRef") in ("W", b"W"):
            longitude = -longitude
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            return None
        return latitude, longitude
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GPSPoint:
    """A single GPS measurement."""

    timestamp: Optional[datetime]
    latitude: float   # decimal degrees, WGS-84
    longitude: float  # decimal degrees, WGS-84
    altitude_m: Optional[float] = None
    accuracy_m: Optional[float] = None


@dataclass
class Segment:
    """
    A road segment with geographic metadata and computed length.

    When GPS data is unavailable, latitude/longitude are None and
    length_m is set by the user.
    """

    segment_id: str
    length_m: float              # L — used in GDI formula
    start_lat: Optional[float] = None
    start_lon: Optional[float] = None
    end_lat: Optional[float] = None
    end_lon: Optional[float] = None
    centre_lat: Optional[float] = None
    centre_lon: Optional[float] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    gps_points: List[GPSPoint] = field(default_factory=list, repr=False)
    has_gps: bool = False


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------

_EARTH_RADIUS_M = 6_371_000.0  # mean Earth radius in metres


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Return the great-circle distance in metres between two WGS-84 points.

    Parameters
    ----------
    lat1, lon1 : float
        First point in decimal degrees.
    lat2, lon2 : float
        Second point in decimal degrees.

    Returns
    -------
    float
        Distance in metres.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * _EARTH_RADIUS_M * math.asin(math.sqrt(a))


def track_length_m(points: Sequence[GPSPoint]) -> float:
    """
    Return the total track length in metres for a sequence of GPS points.

    Parameters
    ----------
    points : Sequence[GPSPoint]

    Returns
    -------
    float
        Total path length in metres.  Returns 0.0 for fewer than 2 points.
    """
    if len(points) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += haversine_m(a.latitude, a.longitude, b.latitude, b.longitude)
    return total


# ---------------------------------------------------------------------------
# GPSProcessor
# ---------------------------------------------------------------------------

class GPSProcessor:
    """
    Parse GPS logs and produce Segment objects with computed lengths.

    Parameters
    ----------
    cfg : Config
        Full project config (uses segments section for length constraints).
    """

    def __init__(self, cfg) -> None:
        self._cfg = cfg

    # ------------------------------------------------------------------
    # Image-only mode (no GPS available)
    # ------------------------------------------------------------------

    def make_manual_segment(
        self,
        segment_id: str,
        *,
        length_m: float,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ) -> Segment:
        """
        Create a single Segment with a user-supplied length and no GPS track.

        Use this when collecting images without GPS logging.

        Parameters
        ----------
        segment_id : str
        length_m : float
            Length of the surveyed road section in metres.
        lat, lon : float, optional
            Approximate centre coordinates (for map display only).

        Returns
        -------
        Segment
        """
        self._validate_length(length_m, segment_id)
        return Segment(
            segment_id=segment_id,
            length_m=length_m,
            centre_lat=lat,
            centre_lon=lon,
            has_gps=False,
        )

    def make_manual_segments(
        self,
        n: int,
        *,
        length_m: float,
        prefix: str = "seg",
    ) -> List[Segment]:
        """
        Create *n* equal-length manual segments.

        Parameters
        ----------
        n : int
            Number of segments.
        length_m : float
            Length of each segment.
        prefix : str
            Segment ID prefix.

        Returns
        -------
        List[Segment]
        """
        return [
            self.make_manual_segment(f"{prefix}_{i:04d}", length_m=length_m)
            for i in range(n)
        ]

    # ------------------------------------------------------------------
    # CSV parsing
    # ------------------------------------------------------------------

    def from_csv(
        self,
        csv_path: Union[str, Path],
        *,
        segment_length_m: Optional[float] = None,
    ) -> List[Segment]:
        """
        Parse a GPS CSV file and split into segments.

        Expected columns (case-insensitive):
            timestamp, latitude (or lat), longitude (or lon/long),
            [altitude_m], [accuracy_m]

        Parameters
        ----------
        csv_path : str | Path
        segment_length_m : float, optional
            Target length of each segment in metres.
            Defaults to cfg.segments.default_length_m.

        Returns
        -------
        List[Segment]
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"GPS CSV not found: {path.resolve()}")

        target_len = segment_length_m or self._cfg.segments.default_length_m
        points = self._parse_csv(path)

        if len(points) < 2:
            logger.warning(
                "GPS CSV has only %d point(s) — creating one manual segment.", len(points)
            )
            seg_id = "seg_0000"
            lat = points[0].latitude if points else None
            lon = points[0].longitude if points else None
            return [self.make_manual_segment(seg_id, length_m=target_len, lat=lat, lon=lon)]

        return self._split_into_segments(points, target_len)

    # ------------------------------------------------------------------
    # GPX parsing
    # ------------------------------------------------------------------

    def from_gpx(
        self,
        gpx_path: Union[str, Path],
        *,
        segment_length_m: Optional[float] = None,
    ) -> List[Segment]:
        """
        Parse a GPX file and split into segments.

        Requires: pip install gpxpy

        Parameters
        ----------
        gpx_path : str | Path
        segment_length_m : float, optional

        Returns
        -------
        List[Segment]
        """
        try:
            import gpxpy
        except ImportError as e:
            raise ImportError(
                "gpxpy is required to parse GPX files.  Run: pip install gpxpy"
            ) from e

        path = Path(gpx_path)
        if not path.exists():
            raise FileNotFoundError(f"GPX file not found: {path.resolve()}")

        target_len = segment_length_m or self._cfg.segments.default_length_m

        with path.open("r", encoding="utf-8") as fh:
            gpx = gpxpy.parse(fh)

        points: List[GPSPoint] = []
        for track in gpx.tracks:
            for segment in track.segments:
                for pt in segment.points:
                    points.append(GPSPoint(
                        timestamp=pt.time,
                        latitude=pt.latitude,
                        longitude=pt.longitude,
                        altitude_m=pt.elevation,
                    ))

        logger.info("Parsed %d GPX points from '%s'", len(points), path.name)

        if len(points) < 2:
            return [self.make_manual_segment("seg_0000", length_m=target_len)]

        return self._split_into_segments(points, target_len)

    # ------------------------------------------------------------------
    # Frame→segment mapping
    # ------------------------------------------------------------------

    def frame_to_segment_map(
        self,
        segments: List[Segment],
        total_frames: int,
        fps: float,
        video_start_time: Optional[datetime] = None,
    ) -> Dict[int, str]:
        """
        Create a mapping from video frame index to segment_id.

        Used by ItemCounter to assign each frame to its road segment.

        Parameters
        ----------
        segments : List[Segment]
        total_frames : int
        fps : float
        video_start_time : datetime, optional
            When GPS timestamps and video timestamps need to be aligned.

        Returns
        -------
        Dict[int, str]
            frame_index → segment_id
        """
        mapping: Dict[int, str] = {}
        if not segments:
            return mapping

        # Distribute frames proportionally across segments
        total_length = sum(s.length_m for s in segments)
        frame_cursor = 0

        for seg in segments:
            fraction = seg.length_m / total_length if total_length > 0 else 1.0 / len(segments)
            n_frames = max(1, round(fraction * total_frames))
            for f in range(frame_cursor, min(frame_cursor + n_frames, total_frames)):
                mapping[f] = seg.segment_id
            frame_cursor += n_frames

        # Assign any remaining frames to the last segment
        last_seg_id = segments[-1].segment_id
        for f in range(frame_cursor, total_frames):
            mapping[f] = last_seg_id

        return mapping

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_csv(self, path: Path) -> List[GPSPoint]:
        """Parse CSV into a list of GPSPoints."""
        points: List[GPSPoint] = []

        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"GPS CSV appears to be empty: {path}")

            # Normalise column names to lowercase
            headers = {h.lower().strip(): h for h in reader.fieldnames}

            lat_col = self._find_col(headers, ["latitude", "lat"])
            lon_col = self._find_col(headers, ["longitude", "lon", "long", "lng"])
            ts_col = self._find_col(headers, ["timestamp", "time", "datetime"], required=False)
            alt_col = self._find_col(headers, ["altitude_m", "altitude", "alt"], required=False)
            acc_col = self._find_col(headers, ["accuracy_m", "accuracy", "acc"], required=False)

            for row_num, row in enumerate(reader, start=2):
                try:
                    lat = float(row[lat_col])
                    lon = float(row[lon_col])
                except (KeyError, ValueError) as e:
                    logger.warning("Skipping GPS CSV row %d: %s", row_num, e)
                    continue

                ts = None
                if ts_col:
                    try:
                        ts = datetime.fromisoformat(row[ts_col])
                    except (ValueError, KeyError):
                        pass

                alt = None
                if alt_col:
                    try:
                        alt = float(row[alt_col])
                    except (ValueError, KeyError):
                        pass

                acc = None
                if acc_col:
                    try:
                        acc = float(row[acc_col])
                    except (ValueError, KeyError):
                        pass

                points.append(GPSPoint(
                    timestamp=ts, latitude=lat, longitude=lon,
                    altitude_m=alt, accuracy_m=acc,
                ))

        logger.info("Parsed %d GPS points from '%s'", len(points), path.name)
        return points

    def _find_col(
        self,
        headers: Dict[str, str],
        candidates: List[str],
        *,
        required: bool = True,
    ) -> Optional[str]:
        """Find the first matching column name from a list of candidates."""
        for cand in candidates:
            if cand in headers:
                return headers[cand]
        if required:
            raise ValueError(
                f"CSV missing required column.  Tried: {candidates}.  "
                f"Available columns: {list(headers.keys())}"
            )
        return None

    def _split_into_segments(
        self,
        points: List[GPSPoint],
        target_length_m: float,
    ) -> List[Segment]:
        """Split a GPS track into segments of approximately target_length_m."""
        segments: List[Segment] = []
        seg_num = 0
        seg_points: List[GPSPoint] = [points[0]]
        accumulated = 0.0

        for prev, curr in zip(points, points[1:]):
            dist = haversine_m(prev.latitude, prev.longitude, curr.latitude, curr.longitude)
            accumulated += dist
            seg_points.append(curr)

            if accumulated >= target_length_m:
                seg = self._make_segment(f"seg_{seg_num:04d}", seg_points, accumulated)
                self._validate_length(seg.length_m, seg.segment_id)
                segments.append(seg)
                seg_num += 1
                seg_points = [curr]
                accumulated = 0.0

        # Append the last (possibly short) segment
        if len(seg_points) >= 1 and accumulated > 0:
            seg = self._make_segment(f"seg_{seg_num:04d}", seg_points, accumulated)
            if seg.length_m >= self._cfg.segments.min_length_m:
                segments.append(seg)
            else:
                logger.debug(
                    "Dropping final segment '%s' (length %.1f m < min %.1f m)",
                    seg.segment_id, seg.length_m, self._cfg.segments.min_length_m,
                )

        logger.info(
            "Split GPS track into %d segments (target=%.1f m/segment)",
            len(segments), target_length_m,
        )
        return segments

    @staticmethod
    def _make_segment(seg_id: str, points: List[GPSPoint], length_m: float) -> Segment:
        """Construct a Segment from a list of consecutive GPS points."""
        lats = [p.latitude for p in points]
        lons = [p.longitude for p in points]
        return Segment(
            segment_id=seg_id,
            length_m=round(length_m, 2),
            start_lat=points[0].latitude,
            start_lon=points[0].longitude,
            end_lat=points[-1].latitude,
            end_lon=points[-1].longitude,
            centre_lat=sum(lats) / len(lats),
            centre_lon=sum(lons) / len(lons),
            start_time=points[0].timestamp,
            end_time=points[-1].timestamp,
            gps_points=points,
            has_gps=True,
        )

    def _validate_length(self, length_m: float, segment_id: str) -> None:
        """Raise ValueError if length is outside configured bounds."""
        try:
            min_l = self._cfg.segments.min_length_m
            max_l = self._cfg.segments.max_length_m
            if length_m < min_l:
                raise ValueError(
                    f"Segment '{segment_id}' length {length_m:.1f} m is below "
                    f"minimum {min_l} m."
                )
            if length_m > max_l:
                raise ValueError(
                    f"Segment '{segment_id}' length {length_m:.1f} m exceeds "
                    f"maximum {max_l} m."
                )
        except AttributeError:
            pass  # cfg without segments section (e.g., in tests)
