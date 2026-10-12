# Waste Intelligence Microservice Architecture

## Objective

The current monolithic pipeline is suitable for research and demo work, but it is not enough for production-grade civic operations. To support waste classification by type, priority, heatmap updates, multi-role dashboards, and future roadside training, the most robust architecture is a small service-oriented system.

## Proposed services

1. Detection service
   - Runs YOLO inference on uploaded images or video frames.
   - Returns per-object detections with class names and confidence.
   - Can be trained on roadside litter data instead of generic COCO classes.

2. Waste analytics service
   - Groups detections into dry, wet, e-waste, and other categories.
   - Calculates GDI by category and by total segment.
   - Produces percentage distribution, priority score, and criticality rating.

3. Heatmap and segment service
   - Stores segment-level GDI values and geospatial metadata.
   - Generates heatmap overlays and flags critical zones.
   - Supports area-based prioritization and map updates.

4. Dashboard service layer
   - NGO dashboard: community cleanup task visibility and status tracking.
   - SWMBS dashboard: operational response, crew allocation, and zone criticality.
   - Admin dashboard: global view of hotspots, trends, and alerts.

## Recommended runtime split

- `backend/core`: detection and GDI logic extracted from the existing monolith
- `backend/api`: REST endpoints for analysis and dashboard data
- `backend/services`: analytics, alerts, and notification logic
- `frontend/ngo-dashboard`: volunteer and NGO operations
- `frontend/swmbs-dashboard`: municipal operations and dispatching

## Why this is better than a monolith

- Independent scaling for detection jobs vs dashboard queries
- Easier replacement of the model without touching downstream APIs
- Better support for multi-role users with separate access patterns
- Cleaner deployment and debugging when one service fails
- Easier future migration to roadside-specific training and retraining pipelines

## Data model

Each service should consume a normalized object schema:

- `segment_id`
- `latitude`, `longitude`
- `waste_type`
- `count`
- `priority_score`
- `gdi`
- `share_percent`
- `criticality`
- `timestamp`

This allows both dashboards to share the same analytics output and to render different views for different users.

## Training recommendation

The best long-term path is to train on roadside data rather than relying only on generic COCO labels. A feasible backup if full training is not yet available is to use the current COCO proxy mapping plus a specialized waste taxonomy and high-severity weighting for e-waste and wet waste. This keeps the system operational while the custom dataset is prepared.
