# Roadside Data Collection Protocol — Bengaluru

**Status: Draft — to be finalised before field collection begins (Phase 2).**

---

## 1. Equipment

| Item | Specification | Notes |
|------|--------------|-------|
| Camera | Smartphone or action camera, ≥1080p 30 FPS | Mount securely |
| GPS logger | Phone app (e.g. GPSLogger for Android) or built-in GPS | Export GPX or CSV |
| Measuring tape | 5 m | For strip width verification |
| Route map | Printed or on phone | Mark segment boundaries |

## 2. Camera Setup

- **Mount position:** Inside vehicle, facing the left roadside at approximately 45° downward angle.
- **Approximate height:** 1.5 m above ground (dashboard/window level).
- **Field of view:** Covers a strip of approximately 2 m from the road edge (to be calibrated per camera — see §5).
- **Fixed mount required:** Handheld footage introduces motion blur and variable framing.

## 3. Segment Definition

- Each **route** is divided into **segments of 100 m** (default; configurable in `config/default.yaml`).
- Segment boundaries are marked by GPS waypoints or by elapsed distance shown on the GPS logger.
- Drive at ≤40 km/h during recording to reduce motion blur.

## 4. Data Recording Procedure

1. Start GPS logger **before** starting the vehicle.
2. Name each route: `route_YYYYMMDD_NNN` (e.g. `route_20241115_001`).
3. Start video recording at the segment start marker.
4. Drive the full route without stopping the camera.
5. Stop GPS logger after the vehicle stops.
6. Record the following in the field log:

```
Date:
Route ID:
Start location (landmark):
End location (landmark):
Road type (residential / arterial / highway):
Time of day:
Weather:
Camera model:
Camera height (m):
Estimated strip width (m):
Notes:
```

## 5. Strip Width Calibration

The strip width W must be measured for each camera setup:
1. Place a 2 m marker on the ground perpendicular to the vehicle.
2. Record a short clip from the mounted camera position.
3. Identify which ground distance corresponds to the full frame width.
4. Compute W = (distance covered by frame) × (fraction of frame used for the roadside strip).
5. Record W in the field log and update `config/default.yaml`.

**Do not assume W = 2 m without calibration.**

## 6. GPS Data Requirements

- Minimum fix accuracy: ±5 m (adequate for 100 m segments).
- Logging interval: every 1 second.
- Export format: GPX or CSV with columns `[timestamp, latitude, longitude, altitude]`.
- Store GPS files in `data/raw/custom_bengaluru/gps/`.

## 7. Data Split (by Route)

- Training routes: Routes 1–N used for model training.
- Validation routes: Routes held out during training.
- Test routes: **Completely separate routes, never seen during model development.**
- Do not randomly split frames across routes — this would allow near-duplicate frames from the same location to appear in both training and test sets.

## 8. Annotation Procedure

1. Extract frames at the configured sampling interval.
2. Annotate using Roboflow (web-based) or Label Studio (local).
3. Use the canonical class list from `config/dataset_classes.yaml`.
4. Record annotation time per image for quality assurance.
5. Export in YOLO format directly into `data/raw/custom_bengaluru/labels/`.

## 9. Privacy and Ethics

- **Blur faces and vehicle number plates** before any images are shared, published, or used in the dashboard.
- Collect data only on public roads.
- Do not record individuals or private property.

## 10. Provenance Log

Maintain a `data/raw/custom_bengaluru/provenance.csv` with one row per route:

```
route_id, date, collector, road_type, start_lat, start_lon, end_lat, end_lon,
video_file, gps_file, n_frames_extracted, n_images_annotated, notes
```
