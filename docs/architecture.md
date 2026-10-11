# System Architecture

## Module Map

```
src/
├── config_loader.py     Module 1  — YAML config → typed Config dataclass
├── dataset_prep.py      Module 2  — Dataset download, class remapping, YOLO export
├── trainer.py           Module 3  — YOLO11 training wrapper (Colab-primary)
├── video_processor.py   Module 4  — Frame extraction, sampling, OpenCV utilities
├── detector.py          Module 5  — YOLO11 inference wrapper → List[Detection]
├── item_counter.py      Module 6  — Unique-item counting, segment aggregation
├── gps_processor.py     Module 7  — GPS parsing, segment boundary creation
├── gdi_calculator.py    Module 8  — GDI formula, grade assignment  ← IMPLEMENTED ✅
├── validator.py         Module 9  — Detection metrics, human-rating comparison
├── map_generator.py     Module 10 — Folium heatmap generation
├── dashboard.py         Module 11 — Streamlit dashboard
└── reporter.py          Module 12 — CSV/HTML report export
```

## Module Interface Contracts

### Module 5 — detector.py
**Input:** path to image file or NumPy array  
**Output:** `List[Detection]` where `Detection` has fields `{class_id, class_name, confidence, bbox_xyxy}`  
**Must not** import from `item_counter`, `gdi_calculator`, or higher modules.

### Module 6 — item_counter.py
**Input:** `Dict[frame_id, List[Detection]]`, segment boundaries  
**Output:** `Dict[segment_id, int]` (item count per segment)  
**Deduplication strategy (Phase 0):** Fixed-interval frame sampling.  
**Known limitation:** The same physical item may appear in multiple sampled frames if the sampling interval is shorter than the time the item remains in frame. This is documented as a limitation; object tracking will be added in Phase 4.

### Module 8 — gdi_calculator.py ✅
See `docs/gdi_definition.md` for the full specification.

## Data Flow (full pipeline)

```
Video / Images
     │
     ▼
video_processor.py  ─── Frame sampling (configurable interval)
     │
     ▼
detector.py  ─── YOLO11 inference → List[Detection] per frame
     │
     ▼
item_counter.py  ─── Aggregate by segment → item count N per segment
     │
     ▼
gps_processor.py  ─── Compute segment length L from GPS log
     │
     ▼
gdi_calculator.py  ─── GDI = (N/A)×20, assign grade
     │
     ├──▶  reporter.py  ─── Export results.csv
     │
     ├──▶  map_generator.py  ─── Folium heatmap HTML
     │
     └──▶  dashboard.py  ─── Streamlit live view
```

## Design Principles

1. **No circular imports.** Each module only imports from modules with a lower number.
2. **No hardcoded paths.** All paths come from `config_loader.py` via `pathlib.Path`.
3. **CPU-first.** Every module must run on CPU. GPU is used only in training notebooks.
4. **Honest interfaces.** Functions raise `ValueError` with descriptive messages rather than silently returning wrong results.
5. **No side effects in pure functions.** `gdi_calculator.py`, `validator.py` are pure-function modules with no file I/O.

## Local vs. Colab Boundary

| Module | Runs locally | Runs on Colab |
|--------|-------------|---------------|
| 1–2, 7–12 | ✅ | Optional |
| 3 (training) | Slow (CPU smoke-test only) | ✅ Primary |
| 4–6 (inference) | ✅ (YOLO11n) | Optional |
