# Computer Vision-Based Roadside Garbage Density Estimation
## Project Plan & Current Status

### Product vision (core + civic add-on)

**Core:** Computer vision estimates roadside **Garbage Density Index (GDI)** per
GPS segment and visualises hotspots on a **heatmap**.

**Main add-on (project differentiator):** Turn heatmap results into **action**
for Bengaluru:

1. **Authority dispatch** — When a segment crosses configurable GDI/grade
   thresholds, create an **alert** for municipal solid-waste operators
   (**BSWML**, **BBMP** ward teams; **BDA** where relevant for corridor/development
   zones). Alerts include segment ID, coordinates, GDI, grade, timestamp, and
   optional evidence snapshot.
2. **Volunteer layer** — Open tasks for **NSS**, student groups, and general
   volunteers to claim cleanup jobs visible on the map (after authority triage
   or in parallel for lower-severity segments — policy TBD with advisor).
3. **Scoreboard & rewards** — Points for verified completions (claim → clean →
   optional re-scan), public **leaderboard**, badges/tiers; reward mechanics
   (certificates, institutional recognition) defined with faculty — not real
   money unless explicitly scoped later.

Phases 0–6 deliver the **measurement pipeline**. **Phase 7** delivers the
**civic platform** (backend API, frontend apps, notifications, gamification).
Review milestones may demo Phase 0–5 while presenting Phase 7 as the
**scalable product architecture** and roadmap.

---

## 0.1 Backend architecture decision: SQLite first, Supabase optional later

### Recommended choice for this project

**Use SQLite for local development and demo phase**. It is enough for:
- segment records
- survey metadata
- alert backlog
- task tracking
- small local datasets
- single-user or small-team development
- quick iteration before production deployment

**Do not require Supabase at the start**. Supabase becomes useful only if you
want:
- cloud hosting for a shared team app
- multi-user auth/role management
- remote DB access from several machines
- managed Postgres features
- production deployment with easier collaboration

### Why SQLite is the correct first step

For this repo, the current implementation is a local prototype and a modular
monolith. SQLite matches that stage well because it avoids startup overhead while
still supporting schema validation and clean data persistence.

**Recommended stack for Phase 7 MVP**:
- SQLite for local dev and demo
- FastAPI for backend endpoints
- SQLAlchemy for models and ORM
- optional Supabase later if the app needs a hosted multi-user backend

### When Supabase is worth adding

Move to Supabase only when:
1. multiple developers need shared DB access,
2. you need remote deployment,
3. roles/auth and project management become real requirements,
4. you want a hosted Postgres backend rather than local files.

**Decision:** Start with SQLite for the current repo; keep Supabase as an
optional Phase 7 production migration path, not a hard requirement.

---

## 0.2 Target backend pipeline (matches the architecture diagram)

This is the intended pipeline for the current project, and it should become the
implementation target for the backend and frontend architecture.

### End-to-end flow

1. **User / Front-end**
   - upload image or video frame
   - supply segment metadata (L, W, GPS if available)
   - view dashboard, alerts, task board, and heatmap

2. **Frontend layer**
   - dashboard UI in `frontend/web/app.py`
   - NGO and SWMBS dashboards in `frontend/ngo-dashboard/app.py` and
     `frontend/swmbs-dashboard/app.py`
   - display summary cards, charts, map, and alert inbox

3. **API layer**
   - FastAPI app in `backend/api/main.py`
   - endpoints include:
     - `GET /health`
     - `POST /analyze`
     - `GET /summary`
     - future: `GET /segments`, `POST /segment`, `GET /alerts`, `POST /tasks`

4. **AI interface module**
   - receives image or frame data from API
   - runs the detector, item counting, and GDI calculation
   - returns structured outputs such as:
     - item counts
     - category distribution
     - GDI score
     - grade
     - priority/criticality metadata

5. **Core CV pipeline**
   - `src/detector.py` → YOLO image inference
   - `src/item_counter.py` → aggregate counts per segment
   - `src/gdi_calculator.py` → score generation and grade bands
   - `src/waste_analytics.py` → category breakdown and priority scoring
   - `src/alert_engine.py` → convert GDI results into dispatch rules

6. **Spatial database**
   - store segment records, GPS metadata, GDI scores, alert states, task records
   - local SQLite for the current implementation
   - optional hosted PostgreSQL/Supabase later for production-grade collaboration

7. **External APIs / services**
   - map tiles / Leaflet or Folium layers
   - route planning / maps API (optional)
   - cloud storage for images or thumbnails
   - notifications or dispatch integrations (email, SMS, API hooks)

### Concrete repo mapping to the diagram

| Diagram node | Repo equivalent |
|---|---|
| Front-end | `frontend/web/app.py`, `frontend/ngo-dashboard/app.py`, `frontend/swmbs-dashboard/app.py` |
| AI-interface module | `backend/api/main.py` + `backend/services/waste_service.py` + `src/detector.py` |
| Spatial database | planned SQLite/Postgres DB layer under `backend/db/` |
| External APIs/services | map providers, cloud storage, alerts, notification hooks |
| Core CV logic | `src/detector.py`, `src/item_counter.py`, `src/gdi_calculator.py`, `src/waste_analytics.py` |

### Implementation order

**Phase 1–3**: build the detection and GDI pipeline.
**Phase 4–5**: complete map and dashboard output.
**Phase 7**: add backend DB layer, real API contracts, alerts, and external integrations.

---

## 1. Workspace Audit

| Item | Status |
|---|---|
| Project directory (`evs/`) | ✅ Exists and populated |
| Existing code | ✅ Phase 0 complete; Phase 1 and Phase 4–5 work present |
| Existing datasets | 🟡 pLitterStreet annotations present; processed splits not generated |
| Existing model weights | ❌ None; training has not started |
| Existing configuration | ✅ Present and validated |
| Git repository | ✅ Initialised; 2 commits on `master` |
| Working tree | 🟡 Large uncommitted Phase 4–5 implementation changes |

This is now a live status record. The original empty-workspace audit has been
superseded by the repository state above. Phase 0 is complete; the project is
currently between Phase 1 and Phase 4–5 implementation. **Phase 7 (civic add-on)
is planned; no backend/frontend split or notification code in repo yet.**

---

## 2. Directory Structure — Current & Target (scalable)

### 2.1 Current layout (Phases 0–6, modular monolith)

Today, CV and GDI logic live under `src/` with CLI and Streamlit entry points.
This is intentional for fast iteration and Review 1 demos.

```
evs/
├── config/          default.yaml, dataset_classes.yaml
├── src/             Modules 1–12 (see Section 3)
├── scripts/         download_*, run_pipeline.py, …
├── tests/
├── notebooks/
├── data/            gitignored
├── weights/         gitignored
└── docs/
```

### 2.2 Target layout (Phase 7 — separate backend & frontend)

**Migration strategy:** Move existing `src/` pipeline into `backend/core/` with
unchanged module contracts; expose HTTP/WebSocket APIs; replace monolithic
Streamlit with `frontend/` clients. `src/` remains as a compatibility shim until
cutover.

```
evs/
├── backend/
│   ├── core/                   # Former src/: detector, gdi_calculator, map_generator, …
│   ├── api/                    # FastAPI (or similar): REST + optional WebSocket
│   │   ├── routes/
│   │   │   ├── analyze.py      # POST image/video → GDI job
│   │   │   ├── segments.py     # GET heatmap GeoJSON / segment list
│   │   │   ├── alerts.py       # Authority alerts (BSWML/BBMP/BDA roles)
│   │   │   ├── tasks.py        # Volunteer claim/complete workflow
│   │   │   └── leaderboard.py  # Scoreboard, points, badges
│   │   └── main.py
│   ├── services/
│   │   ├── pipeline_runner.py  # Async jobs: inference + GDI + persist
│   │   ├── alert_engine.py     # Threshold rules → notify authority queue
│   │   ├── notification.py     # Email/SMS/push stubs → real integrations later
│   │   └── gamification.py     # Points, verification, anti-abuse rules
│   ├── db/                     # SQLAlchemy models, migrations (PostgreSQL/SQLite dev)
│   └── workers/                # Optional: Celery/RQ for long video jobs
│
├── frontend/
│   ├── web/                    # Primary UI: heatmap + alerts + volunteer portal
│   │                           # (React/Next or Streamlit Phase 7 shell — TBD)
│   ├── authority-dashboard/    # BSWML/BBMP/BDA view: alert inbox, assign crews
│   └── volunteer-app/          # NSS/open volunteers: map tasks, claim, scoreboard
│
├── shared/
│   └── schemas/                # OpenAPI/Pydantic DTOs shared by API and clients
│
├── config/
├── scripts/
├── tests/                      # backend unit + API integration tests
├── notebooks/
├── data/
├── weights/
└── docs/
    ├── architecture.md
    ├── civic_dispatch.md       # Alert rules, roles, Bengaluru agency mapping (NEW)
    └── …
```

### 2.3 Why backend/frontend split (scalability narrative)

| Concern | Monolith today | Target split |
|--------|----------------|--------------|
| Multiple clients (web, mobile, authority dashboard) | Streamlit only | One API, many frontends |
| Concurrent users / video jobs | Single process | API + job queue + workers |
| Persisted heatmap & alert history | CSV/HTML files | Database + tile/GeoJSON API |
| NGO/volunteer auth & roles | N/A | Backend auth (JWT/OAuth), RBAC |
| Notifications | N/A | `notification` service + webhooks |

The **CV pipeline does not need to be rewritten** — it becomes a library inside
`backend/core/` called by `pipeline_runner`.

> [!NOTE]
> `data/`, `weights/`, and `*.env` are excluded from Git via `.gitignore`. No raw datasets or large binaries will be committed.

---

## 3. Module Interface Summary

| # | Module | Key Inputs | Key Outputs |
|---|---|---|---|
| 1 | `config_loader` | `config/default.yaml` | `Config` dataclass |
| 2 | `dataset_prep` | raw data paths, class map | YOLO-format `data.yaml`, split dirs |
| 3 | `trainer` | `data.yaml`, model variant | weights, `results.csv` |
| 4 | `video_processor` | video file / image dir, config | sampled frames, timestamps |
| 5 | `detector` | frames, weights path | `List[Detection]` per frame |
| 6 | `item_counter` | detections per frame, segment boundaries | `Dict[segment_id, item_count]` |
| 7 | `gps_processor` | GPS CSV / NMEA log | `List[Segment]` with coords |
| 8 | `gdi_calculator` | segment item count, length, width | GDI score, grade string |
| 9 | `validator` | automated counts, manual counts, human grades | metrics dict, agreement table |
| 10 | `map_generator` | `List[Segment]` with GDI | Folium `Map` HTML file |
| 11 | `dashboard` | CSV results, images | Streamlit app (live) |
| 12 | `reporter` | all results | `results.csv`, `report.html` |

### Phase 7 — Civic platform modules (planned add-on)

| # | Module / service | Key inputs | Key outputs |
|---|---|---|---|
| 13 | `alert_engine` | segment GDI, grade, geo, rules in config | `Alert` records, authority queue |
| 14 | `notification` | `Alert`, recipient role (BSWML/BBMP/BDA) | delivery log (email/SMS/in-app stub) |
| 15 | `task_board` | alerts + policy | volunteer-visible `Task` list |
| 16 | `gamification` | task claim/complete, optional re-scan GDI | points, badges, leaderboard rows |
| 17 | `heatmap_api` | stored segments | live map layer + click → alert/task detail |
| 18 | `api` + `frontend/*` | HTTP from clients | UX for authorities, volunteers, public map |

**Alert trigger (default proposal — tune in `config/civic.yaml`):**

- Create authority alert when grade is **Dirty** or **Very Dirty**, OR GDI ≥ 10.
- Attach: `segment_id`, lat/lon polyline, GDI, N, L, W, surveyed_at, thumbnail URL.
- Volunteers see tasks only after **published** by system rules (auto or authority ack).

---

## 4. Core GDI Implementation Contract

Counting contract:

- `N` is the number of **unique individual litter items** in the segment.
- The same physical item must not be counted again in another sampled video
  frame or adjacent segment.
- Waste piles are detected and reported separately; they are **not added to
  `N`**.
- Trash cans/bins are infrastructure indicators; they are **excluded from
  `N`** and reported separately.
- The GDI grade is based only on individual litter-item density. Pile and bin
  indicators provide context and do not change the GDI score.

```
GDI = (N / A) × 20       where A = L × W

Grade bands (provisional, not yet validated for roads):
  [0,  2)  → "Very Clean"
  [2,  5)  → "Clean"
  [5, 10)  → "Moderate"
  [10, 20) → "Dirty"
  [20, ∞)  → "Very Dirty"

Boundary rule: lower bound INCLUSIVE, upper bound EXCLUSIVE.
A GDI of exactly 5.0 is "Moderate", not "Clean".
```

Worked example:
- L = 100 m, W = 2 m → A = 200 m²
- N = 60 → GDI = (60/200)×20 = **6.0 → Moderate** ✅

Unit tests must verify all boundary values (0, 2, 5, 10, 20) and edge cases (N=0, A=0).

---

## 5. Major Dependencies

### Runtime (CPU-safe)
| Package | Purpose | Notes |
|---|---|---|
| `ultralytics>=8.3` | YOLO11 training & inference | Installs torch automatically |
| `torch` (CPU) | Model backend | CPU build by default on Windows |
| `opencv-python-headless` | Image/video processing | Headless avoids GUI deps |
| `pandas` | Data manipulation | |
| `numpy` | Numerical ops | |
| `folium` | Interactive maps | |
| `streamlit` | Dashboard | |
| `pyyaml` | Config file parsing | |
| `gpxpy` | GPX/NMEA GPS parsing | |
| `pillow` | Image utilities | |

### Dev only
| Package | Purpose |
|---|---|
| `pytest` | Unit testing |
| `black` | Code formatting |
| `ruff` | Linting |

> [!IMPORTANT]
> GPU (CUDA) is **required for training** — done on Google Colab. CPU inference on a laptop is sufficient for demonstration.

### Phase 7 add-on (planned)
| Package | Purpose |
|---------|---------|
| `fastapi`, `uvicorn` | Backend HTTP API |
| `sqlalchemy`, `alembic` | Persist segments, alerts, tasks, points |
| `python-jose` or similar | JWT / session auth for roles |
| `httpx` | Outbound notification webhooks |
| Optional: `celery`, `redis` | Long-running video analysis jobs |

---

## 6. Dataset Sources — Pre-Verification Status

| Dataset | Availability | Format | Licence | Action Required |
|---|---|---|---|---|
| **TACO** | ✅ GitHub + Zenodo | COCO JSON | CC BY 4.0 | Download script, convert to YOLO |
| **pLitterStreet** | ✅ Zenodo (annotations in repo) | COCO JSON | CC BY 4.0 | Pilot download + YOLO export (`P1.8`) |
| **Roboflow** | ✅ Via Roboflow API (free tier) | YOLO natively | Varies by dataset | Select appropriate dataset, check licence |
| **Custom Bengaluru** | ❌ Not yet collected | Will be YOLO | Owned by team | Define collection protocol first |

> [!WARNING]
> **pLitterStreet** availability must be confirmed before any data-preparation code targets it. Do not fabricate download statistics.

**Class Mapping Challenge:** TACO has 60 categories; a unified set for this project will likely collapse to ~10–15 super-categories (e.g., `plastic_bottle`, `bag`, `food_wrapper`, `can`, `paper`, `glass`, `organic`, `other_trash`). This mapping must be documented in `config/dataset_classes.yaml` before combining datasets.

---

## 7. Technical Risks & Unresolved Decisions

| # | Risk / Decision | Severity | Mitigation |
|---|---|---|---|
| R1 | **Unique-item counting from video** — simple frame sampling will double-count items visible across consecutive frames | High | Use object tracking (SORT/ByteTrack) or minimum-distance deduplication per segment. Decision: implement fixed-interval sampling first, document limitation, add tracking in Phase 4. |
| R2 | **pLitterStreet availability** — dataset may not be publicly downloadable | Medium | Fall back to TACO + Roboflow litter dataset as pilot |
| R3 | **No GPS data for local Bengaluru collection** — requires phone with GPS logging app | Medium | Operate in "image-only" mode for early phases; map module requires real coordinates |
| R4 | **YOLO11 on CPU** — inference will be ~3–10 FPS on laptop; acceptable for demos but slow for long videos | Low | Use YOLO11n (nano), resize input to 320px for speed |
| R5 | **GDI grade thresholds not validated for Indian roads** — borrowed from Clean Coast Index | High | Label all grades as "provisional" in UI and docs until human-rating validation is done |
| R6 | **Camera geometry for area estimation** — W (strip width) depends on camera FOV, height, angle | High | Fix W as a configurable constant; document that it must be calibrated per camera setup |
| R7 | **Privacy (faces, number plates)** — collected images need blurring before public display | Medium | Use OpenCV or dedicated model in `video_processor`; flag as Phase 5 task |
| R8 | **Windows path handling** — hardcoded paths will break on other OSes | Low | Use `pathlib.Path` throughout; no hardcoded absolute paths |
| R9 | **No official BSWML/BBMP/BDA API** — real dispatch may be manual | Medium | Phase 7: in-app alert inbox + exportable ticket PDF/JSON; integrate when APIs exist |
| R10 | **Volunteer gamification abuse** — fake completions for points | High | Require geo check-in + before/after photo; optional authority verify; cap daily points |
| R11 | **PII on public heatmap** — faces/plates in thumbnails | High | Enforce Phase 5 blurring before any alert thumbnail is published |
| R12 | **Scope creep before CV works** | Medium | Phase 7 starts after heatmap + segment DB path is proven (Phase 5–6) |

---

## 8. Local vs. Google Colab Task Split

| Task | Environment | Reason |
|---|---|---|
| Directory setup, config, unit tests | ✅ Local (Windows laptop) | No GPU needed |
| Dataset download & preprocessing (small) | ✅ Local | CPU is sufficient |
| YOLO11n pilot training (<50 epochs, tiny data) | ✅ Local (slow, for verification) | Feasible on CPU for smoke test |
| YOLO11n/s full training | ☁️ Google Colab | Requires GPU for reasonable time |
| Image/video inference | ✅ Local (CPU) | YOLO11n manageable at demo speed |
| GDI calculation, mapping, dashboard | ✅ Local | Pure Python/data |
| Annotation (Roboflow or Label Studio) | ✅ Local or browser | No GPU needed |
| Backend API + DB (Phase 7) | ✅ Local dev; ☁️ deploy later | Docker/VPS/Render/Railway |
| Frontend web apps (Phase 7) | ✅ Local; ☁️ static/SSR host | Vercel/Netlify or same VPS |

---

## 9. Minimum Viable Demonstration (MVP)

The MVP can be built entirely locally **before any model training** using a pretrained YOLO model (COCO weights — garbage classes map imperfectly but demonstrate the pipeline):

```
[Single JPG/PNG image]
    → detector.py (YOLO11n COCO pretrained, filter relevant classes)
    → item_counter.py (image-level count, no video dedup needed)
    → gdi_calculator.py (user-supplied L and W)
    → console output: GDI score + grade
    → dashboard.py (Streamlit: upload image, enter L/W, see result)
```

**MVP does NOT require:**
- Trained weights on garbage data
- GPS coordinates
- Folium map
- Video processing

This proves the pipeline is wired end-to-end before the expensive training phase.

### Review 1 demo (~30%) — recommended scope

| Show | Layer |
|------|--------|
| GDI formula + 86 unit tests | Core |
| Streamlit upload → detect → GDI | Core UI |
| Folium heatmap from sample GPS route | Core map (static HTML OK) |
| **Slide + plan:** Phase 7 heatmap → alert → BSWML/BBMP (+ volunteers/scoreboard) | **Add-on (not coded yet)** |

Full civic add-on is **not** required for Review 1; it must appear clearly in
this plan as the **main extension** and scalability story.

---

## 10. Phased Implementation Checklist

### Phase 0 — Setup (Local, ~1–2 days) — **COMPLETE**
- [x] `P0.1` Initialise Git repo, create `.gitignore`
- [x] `P0.2` Create directory structure (all folders + placeholder `__init__.py` files)
- [x] `P0.3` Write `requirements.txt` and `requirements-dev.txt`
- [x] `P0.4` Write `pyproject.toml` (black, ruff, pytest config)
- [x] `P0.5` Write `config/default.yaml` with all initial parameters
- [x] `P0.6` Write `config/dataset_classes.yaml` with initial class mapping skeleton
- [x] `P0.7` Implement `src/config_loader.py` + `tests/test_config_loader.py`
- [x] `P0.8` Implement `src/gdi_calculator.py` + `tests/test_gdi_calculator.py` (all boundary tests)
- [x] `P0.9` Write `README.md`
- [x] `P0.10` Write `docs/gdi_definition.md` and `docs/architecture.md`
- [x] `P0.11` Run `pytest` — 86 tests pass

### Phase 1 — Data Preparation (Local + Colab, ~1 week) — **IN PROGRESS (~85%)**
- [x] `P1.1` Verify TACO download procedure and licence
- [x] `P1.2` Verify pLitterStreet availability (Zenodo annotations present)
- [x] `P1.3` Write `scripts/download_pilot.py` for pLitterStreet pilot subset
- [x] `P1.4` Inspect annotation format, class distribution
- [x] `P1.5` Implement `src/dataset_prep.py` (class remapping, YOLO format export)
- [x] `P1.6` Document mapping in `config/dataset_classes.yaml`
- [x] `P1.7` Write Colab notebook `01_data_preparation.ipynb`
- [ ] `P1.8` Prepare `data.yaml` for Ultralytics

P1.8 remains open: the processed train/val/test directories are empty, and
`data/processed/data.yaml` and pilot images have not been generated.

### Phase 2 — Bengaluru Collection (Field, ~2 weeks) — **NOT STARTED**
- [x] `P2.1` Write `docs/collection_protocol.md` (draft only)
- [ ] `P2.2` Choose GPS logging app and verify coordinate output format
- [ ] `P2.3` Collect images/video from ≥3 routes
- [ ] `P2.4` Annotate collected images (Label Studio or Roboflow)
- [ ] `P2.5` Split by route, maintain provenance log

### Phase 3 — Training & Evaluation (Colab, ~1 week) — **NOT STARTED**
- [ ] `P3.1` Colab notebook `02_pilot_training.ipynb` (YOLO11n, pilot data, 50 epochs)
- [ ] `P3.2` Save weights to Google Drive
- [ ] `P3.3` Evaluate on held-out test route (P, R, F1, mAP@0.5, mAP@0.5:0.95, FPS)
- [ ] `P3.4` Error analysis — confusion matrix, failure cases
- [ ] `P3.5` Full training notebook `03_full_training.ipynb` if pilot is promising

### Phase 4 — GDI Pipeline (Local, ~1 week) — **PARTIAL; implementation uncommitted**
- [x] `P4.1` Implement `src/video_processor.py` (configurable frame sampling)
- [x] `P4.2` Implement `src/detector.py` (YOLO11 inference wrapper)
- [x] `P4.3` Implement `src/item_counter.py` (segment aggregation + dedup strategy)
- [x] `P4.4` Implement `src/gps_processor.py`
- [x] `P4.5` Write `docs/validation_plan.md`
- [ ] `P4.6` Conduct manual counts on 5+ segments
- [ ] `P4.7` Collect independent human ratings
- [ ] `P4.8` Implement `src/validator.py`, compute agreement metrics

### Phase 5 — Mapping & Dashboard (Local, ~1 week) — **PARTIAL; implementation uncommitted**
- [x] `P5.1` Implement `src/map_generator.py` (Folium choropleth/heatmap)
- [x] `P5.2` Implement `src/reporter.py` (CSV export)
- [x] `P5.3` Implement `src/dashboard.py` (Streamlit)
- [ ] `P5.4` Add face/plate blurring to `video_processor.py`
- [ ] `P5.5` Define segment export schema (GeoJSON/CSV) for Phase 7 DB ingest

Heatmap output is the **input** to Phase 7 alerts; today it is file-based only.

### Phase 6 — Integration & Final Evaluation (Local, ~3 days) — **NOT STARTED**
- [ ] `P6.1` End-to-end test on a new unseen route
- [ ] `P6.2` Test failure cases (empty image, corrupt GPS, zero detections)
- [ ] `P6.3` Final report and academic write-up
- [ ] `P6.4` Document limitations and future work

### Phase 7 — Civic dispatch, volunteers & scoreboard (Main add-on, ~2–3 weeks) — **DEMO STARTED**

**Review MVP (implemented):** `src/alert_engine.py` + `config/civic.yaml` — pipeline
and Streamlit emit authority/volunteer dispatch records; `output/worker_alerts.html`
dispatch board; heatmap popups show assigned crews. External SMS/email not wired yet.

### Phase 7 — Full platform (remaining work)

**Goal:** Heatmap-driven **action** — notify Bengaluru waste authorities, open
volunteer tasks, and reward verified cleanups.

#### 7A — Backend foundation
- [ ] `P7.1` Create `backend/` layout; move or mirror `src/` → `backend/core/`
- [ ] `P7.2` Add `config/civic.yaml` (alert thresholds, roles, point rules)
- [ ] `P7.3` FastAPI app: health, `POST /analyze`, `GET /segments`, OpenAPI docs
- [ ] `P7.4` Database models: `Segment`, `SurveyRun`, `Alert`, `Task`, `User`, `PointEvent`
- [ ] `P7.5` Persist pipeline results (replace file-only CSV/HTML as source of truth)
- [ ] `P7.6` `alert_engine`: evaluate GDI/grade → create authority alerts
- [ ] `P7.7` `notification` service: in-app inbox + email stub (no fake SMS to real numbers)
- [ ] `P7.8` Document agency mapping in `docs/civic_dispatch.md` (BSWML, BBMP wards, BDA scope)

#### 7B — Heatmap as live operations map
- [ ] `P7.9` `heatmap_api`: serve segment layers with GDI colours for frontend
- [ ] `P7.10` Map click → segment detail, alert status, task history
- [ ] `P7.11` Authority dashboard: alert queue, mark acknowledged/dispatched/closed

#### 7C — Volunteers (NSS + open signup)
- [ ] `P7.12` Role-based auth: `authority`, `volunteer`, `admin` (RBAC)
- [ ] `P7.13` Public/task map: list open tasks derived from alerts (policy-driven)
- [ ] `P7.14` Workflow: claim → in progress → complete (photo + optional GPS check-in)
- [ ] `P7.15` Optional re-run pipeline on segment for verification GDI drop

#### 7D — Scoreboard & rewards
- [ ] `P7.16` Points rules (e.g. base points by severity, bonus for verified re-scan)
- [ ] `P7.17` Leaderboard API + UI (weekly/all-time; individual + team/NSS unit)
- [ ] `P7.18` Badges/tiers; export certificate template for institutional recognition
- [ ] `P7.19` Anti-abuse: rate limits, duplicate claim prevention, admin review queue

#### 7E — Frontend
- [ ] `P7.20` `frontend/web`: integrated heatmap + volunteer entry + scoreboard
- [ ] `P7.21` `frontend/authority-dashboard`: BSWML/BBMP/BDA operator view
- [ ] `P7.22` Deprecate monolithic Streamlit or keep as admin/dev tool only

**Dependencies (Phase 7, in addition to Section 5):** FastAPI, Uvicorn, SQLAlchemy
(or similar), Alembic, Pydantic v2, optional Redis/Celery for jobs, JWT auth library.

---

## 11. Immediate Next Steps

### For Review 1 (core demo)
1. Run pilot download and dataset conversion → `data/processed/data.yaml` (`P1.8`).
2. Smoke-test Streamlit + `run_pipeline.py` with sample image and sample GPS route.
3. Commit Phase 4–5 code; add `item_counter` / `gps_processor` tests.
4. Present **Phase 7 add-on** using Section 2.2–2.3 and Phase 7 checklist (slides).

### After Review 1 (add-on execution order)
5. Write `docs/civic_dispatch.md` (alert rules, roles, BSWML/BBMP/BDA responsibilities).
6. Implement `P7.1`–`P7.7` (API + DB + alerts + notification stub).
7. Implement heatmap API + authority dashboard (`P7.9`–`P7.11`).
8. Volunteer flow + scoreboard (`P7.12`–`P7.19`), then split frontends (`P7.20`–`P7.22`).
9. Continue Phases 2–3 in parallel for better litter detection on Bengaluru routes.

---

*Plan version: 2026-10-12. Updated with Phase 7 civic add-on and backend/frontend target architecture.*
