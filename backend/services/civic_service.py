from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path


def distance_m(lat1, lon1, lat2, lon2):
    radius = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def find_nearby(incidents, latitude, longitude, radius_m=50):
    return [row for row in incidents if row.get("latitude") is not None and row.get("longitude") is not None and distance_m(latitude, longitude, row["latitude"], row["longitude"]) <= radius_m]


def route_ward(latitude: float | None, longitude: float | None, geojson_path: str | Path = "data/bengaluru_wards.geojson") -> str | None:
    if latitude is None or longitude is None:
        return None
    path = Path(geojson_path)
    if not path.exists():
        return "unassigned"
    data = json.loads(path.read_text(encoding="utf-8"))
    for feature in data.get("features", []):
        geometry = feature.get("geometry") or {}
        properties = feature.get("properties") or {}
        for polygon in geometry.get("coordinates", []):
            ring = polygon[0] if geometry.get("type") == "MultiPolygon" else polygon
            if _inside(longitude, latitude, ring):
                return str(properties.get("ward_id") or properties.get("WARD_NO") or properties.get("name"))
    return "unassigned"


def _inside(x, y, ring):
    inside = False
    for index, (x1, y1) in enumerate(ring):
        x2, y2 = ring[index - 1]
        if ((y1 > y) != (y2 > y)) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def verify_cleanup(before: dict, after: dict, *, max_distance_m=50, minimum_drop_percent=80):
    if before.get("latitude") is None or after.get("latitude") is None:
        return {"verified": False, "reason": "both images need GPS coordinates"}
    distance = distance_m(before["latitude"], before["longitude"], after["latitude"], after["longitude"])
    if distance > max_distance_m:
        return {"verified": False, "reason": "after image is outside the 50 m geofence", "distance_m": round(distance, 2)}
    before_count, after_count = float(before.get("item_count", 0)), float(after.get("item_count", 0))
    drop = 100.0 if before_count == 0 else max(0.0, (before_count - after_count) / before_count * 100)
    return {"verified": drop >= minimum_drop_percent, "drop_percent": round(drop, 2), "distance_m": round(distance, 2)}


def compare_cleanup_images(before_path: str | Path | None, after_path: str | Path | None):
    """Return a conservative same-scene similarity score in the range 0..1."""
    if not before_path or not after_path:
        return 0.0
    try:
        import cv2
        before = cv2.imread(str(before_path), cv2.IMREAD_GRAYSCALE)
        after = cv2.imread(str(after_path), cv2.IMREAD_GRAYSCALE)
        if before is None or after is None:
            return 0.0
        before = cv2.resize(before, (640, 360))
        after = cv2.resize(after, (640, 360))
        hist_a = cv2.normalize(cv2.calcHist([before], [0], None, [64], [0, 256]), None).flatten()
        hist_b = cv2.normalize(cv2.calcHist([after], [0], None, [64], [0, 256]), None).flatten()
        histogram_score = max(0.0, min(1.0, float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL) + 1) / 2))
        orb = cv2.ORB_create(nfeatures=500)
        key_a, desc_a = orb.detectAndCompute(before, None)
        key_b, desc_b = orb.detectAndCompute(after, None)
        feature_score = 0.0
        if desc_a is not None and desc_b is not None and len(desc_a) > 3 and len(desc_b) > 3:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            pairs = matcher.knnMatch(desc_a, desc_b, k=2)
            good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
            feature_score = min(1.0, len(good) / 30.0)
        return round(0.45 * histogram_score + 0.55 * feature_score, 4)
    except Exception:
        return 0.0
