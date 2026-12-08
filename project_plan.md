# Computer Vision-Based Roadside Garbage Density Estimation
## Clean Project Plan & Architecture

### Recent completed additions (2026-12-08)

- Added the unified role-based Streamlit entrypoint: `frontend/portal/app.py`.
- Unified portal workspace access is role-gated: citizens get Citizen/EVS Analysis, BBMP officers get BBMP/EVS Analysis, and NGO volunteers get NGO/EVS Analysis.
- Existing standalone Citizen, BBMP, NGO, and EVS surfaces remain available as regression and fallback portals.
- Added SQLite `incident_assignments` history so incidents in `Open` or `Assigned` state can have multiple crews assigned.
- Assignment is rejected after an incident reaches `Resolved`; a later report creates a new incident and assignment lifecycle.
- BBMP officers and NGO volunteers can assign and resolve operational incidents; citizen incident lists are scoped to the authenticated citizen.
- Recommended unified local launch: `streamlit run frontend/portal/app.py --server.port 8502`; FastAPI remains on port `8000`.

### Approved next implementation scope (2026-12-08)

The following civic-workforce and prioritisation features are approved for implementation. They must preserve the existing YOLO, GPS, phone capture, CRI/GDI, incident creation, assignment, and resolution workflows.

- **Verified worker identities:** Add worker profiles for NGO workers and BBMP employees with username, display name, photo, bio, NGO/department, verification state, and opt-in discoverability. Assignments must use internal user IDs, never arbitrary email strings.
- **Role-specific operations:** NGO workers can claim Open tasks using their verified account; BBMP employees can claim/execute assigned tasks; BBMP officers retain assignment and resolution authority. Resolved incidents cannot be reassigned.
- **Certificates and badges:** When BBMP resolves an incident, eligible assigned workers receive an automated certificate record and threshold badges. Certificates include worker, NGO/department, incident, ward/location, completion date, BBMP verification, certificate number, and QR verification metadata.
- **Search, messaging, and notifications:** Add opt-in user/NGO search, incident-scoped conversations, persisted unread/read notifications, BBMP updates, assignment events, resolution events, certificate events, and optional email/Telegram delivery. Private email/phone details are never exposed by search.
- **Retention policy:** Keep incident metadata and audit history. Delete only resolved image files after a configurable retention period (demo default: 5 days), set `image_path` to null, record deletion time, and never delete active evidence automatically.
- **Demo employee accounts:** Provide three verified local BBMP employee accounts for demonstrations with a separate employee task view. Real deployments must replace demo credentials.
- **Priority queues:** Every incident list and map layer shows CRI score/band and sorts active incidents before resolved incidents, then Criticality (Critical → High → Medium → Low), higher CRI, and oldest report. Notifications and SLA indicators use the same priority.
- **Implementation order:** profiles/roles → assignment ownership → priority sorting → BBMP resolution rewards → notifications → search/messaging → retention cleanup → certificate/badge verification UI.

**Implementation status:** The approved scope is now implemented in the SQLite/API/unified portal pass. Existing citizen capture, GPS, YOLO detection, incident creation, map, BBMP resolution, and standalone dashboard paths were retained. Certificates are currently generated as verifiable database records with QR tokens; a polished downloadable certificate document can be added as a separate UI enhancement.

- **Worker cleanup closeout:** Assigned NGO workers and BBMP employees can generate a short-lived, one-use mobile link for the same camera/GPS/live-detection experience. A submitted cleanup image is checked against the incident geofence, baseline detection count, and same-scene visual similarity. Strong matches can auto-resolve; partial matches remain Assigned for BBMP review; mismatches are rejected. Citizen reporting and the existing BBMP verification workflow remain unchanged.

### Vision
1. **Detect & Quantify:** Run YOLO11 on roadside images/videos to estimate the **Garbage Density Index (GDI)** and a multi-factor **Criticality Rate Index (CRI)** (dry vs. wet/organic vs. hazardous, degradable vs. non-degradable, pollution vectors).
2. **Automate Bengaluru Civic Action:** Let citizens upload waste photo proof (with auto-GPS), route clustered incidents to the right **BBMP Ward**, notify crews via **In-App Dispatch + Email + Telegram**, and auto-close tickets on the Bengaluru map via **AI Before/After verification**.

---

## 1. Current Repository Status (Verified)

| Layer | Files | Status |
|---|---|---|
| **Core CV & GDI** | `src/config_loader.py`, `video_processor.py`, `detector.py`, `item_counter.py`, `gps_processor.py`, `gdi_calculator.py` | ✅ Working (`102` unit tests pass) |
| **Outputs & Alerts** | `src/map_generator.py`, `reporter.py`, `dashboard.py`, `alert_engine.py`, `waste_analytics.py` | ✅ Working locally (`Single Photo 5m` mode + `width="stretch"` fixed) |
| **Data Prep** | `src/dataset_prep.py`, `scripts/prepare_merged_dataset.py`, `autolabel_custom.py`, `02_yolo11_training.ipynb` | ✅ Ready (merged HF converter + clean `pLitterStreet` filter + auto-prelabeler) |
| **Model Weights** | `best_fine.pt` (fine-tuned checkpoint) + `weights/runs/litter_v1/weights/best.pt` (v1) | ✅ `best_fine.pt` is active; v1 remains available as a fallback/reference |
| **API & Role UIs** | `backend/api/main.py`, `backend/services/waste_service.py`, `frontend/web/`, `frontend/swmbs-dashboard/`, `frontend/ngo-dashboard/` | ✅ SQLite/RBAC/API workflow connected; dashboards retain demo fallback when API is offline |
| **Stubs** | `src/validator.py`, `scripts/export_report.py` | ⬜ Placeholders (`src/trainer.py` populated from `origin/main`) |

---

## 2. Target Architecture (Lean Stack)

- **CV & Analytics Core (`src/`):** Config, Video sampling, YOLO11 detection, SORT/ByteTrack tracking, GDI, CRI, GPS/EXIF, Map & Reports.
- **Backend API (`backend/`):** **FastAPI + SQLite (SQLAlchemy)** — handles auth (`citizen` vs `bbmp_officer` vs `volunteer`), photo uploads, YOLO/GDI/CRI inference, spatial clustering, BBMP ward lookup, and notifications. *(No Celery/Redis/Supabase/Alembic complexity needed for this phase.)*
- **Role-Based Login Dashboards (`frontend/`):**
  - **Citizen Portal (`frontend/web/app.py`):** Login → upload waste proof (auto-EXIF GPS / browser GPS / map pin) → view GDI & CRI scan → track live ticket status (`Open` → `Assigned` → `Resolved`) on Bengaluru map.
  - **BBMP Operations Dashboard (`frontend/swmbs-dashboard/app.py`):** Ward-filtered login → live alert queue & Bengaluru map → assign crews → upload **"After" photo** (≤50 m geo-fence) for AI auto-closeout.
  - **NGO / Volunteer Portal (`frontend/ngo-dashboard/app.py`):** Login → claim moderate cleanup tasks → upload Before/After proof.

---

## 3. Core Formulas: GDI + CRI (Side-by-Side)

### 3.1 Garbage Density Index (GDI — Surface Litter Quantity)
```text
GDI = (N / A) × 20     where A = L × W
Bands (provisional): [0,2) Very Clean | [2,5) Clean | [5,10) Moderate | [10,20) Dirty | [20,∞) Very Dirty
```
- `N` counts unique individual litter items only (piles reported separately; trash bins excluded).

### 3.2 Extended Classification & Criticality Rate Index (CRI — Environmental Harm)
CRI **runs alongside GDI** (does not replace it) and drives **dispatch priority**:
- **Layer 1 (YOLO11):** Detects visual litter classes (plastic bottle/bag/wrapper, styrofoam, glass, metal, paper/cardboard, food/organic waste, cigarette butt, e-waste/medical, waste pile, trash bin).
- **Layer 2 (`src/waste_taxonomy.py` + `src/cri_calculator.py`):** Maps visual classes via a **user-editable YAML (`config/waste_weights.yaml`)** to waste stream (`dry` / `wet` / `e_waste` / `hazardous`), degradability (`degradable` vs `non_degradable`), and pollution vectors (microplastics, drain blockage, toxicity/leachate, disease vectors).
```text
CRI = ( Σ_c (count_c × W_c) / A ) × K_cri × M_zone
Bands (provisional): < 4 Low | 4–7.99 Medium | 8–14.99 High | ≥ 15 Critical (or hazardous waste present)
```

---

## 4. Automated Citizen-to-BBMP Map & Alert Flow

```text
Citizen Upload (with Login)
  ├─► 1. Auto-Location: Photo EXIF GPS (Pillow) → Browser GPS → Bengaluru Map Pin
  ├─► 2. AI Gatekeeper: Blur faces/plates → YOLO11 + GDI + CRI (reject 0-trash spam)
  ├─► 3. Spatial Clustering: Merge reports within 30–50m & 24h into 1 pin (boost priority)
  ├─► 4. BBMP Ward Routing: Point-in-polygon via Bengaluru Ward GeoJSON → route to Ward Crew
  └─► 5. Real-Time Alerts: In-App Dispatch Board + Email (SMTP) + Telegram Bot
            │
            ▼
BBMP Officer Dashboard (with Login)
  └─► Clean site → Upload "After" photo (≤50m) → YOLO11 verifies ≥80% drop / clean → Pin turns Green (Resolved)
```

**Map Pin Colours:** 🔴 Open (Critical/Dirty) · 🟠 Assigned · 🔵 Volunteer Task · 🟢 Resolved (AI-Verified)

---

## 5. Dataset Strategy (No Manual Collection Needed)

| Dataset | Format & Size | Role |
|---|---|---|
| **`keremberke/garbage-object-detection`** *(Trained v1)* | YOLO / COCO, **10,464 imgs** (CC BY 4.0) | Provides `biodegradable`, `cardboard`, `glass`, `metal`, `paper`, `plastic` — separates **Dry vs. Wet/Biodegradable** & **Degradable vs. Non-degradable** |
| **Domestic Trash Dataset (DataCluster Labs, India)** *(Recommended Indian data)* | Roboflow / Kaggle, **9,000+ Indian imgs** | Real Indian urban/rural roadside garbage across 2,000+ locations — replaces manual photo collection |
| **GarbagePile / Trash Bag (Roboflow Universe & Kaggle)** *(Recommended pile/bag add-on)* | YOLO native | Outdoor **garbage piles/dumps** (`pile`) & **colored plastic/trash bags** (`plastic`) — fixes `paper` vs `plastic` confusion |
| **pLitterStreet (Clean Subset)** | COCO JSON, **1,096 clean imgs** (CC BY 4.0) | Street-level `plastic bag`, `pile`, `sachet`, `bottle`, `trash bin` without the 73.9% generic `"litter"` flood |

---

## 6. Execution Milestones (Only What Matters Now)

### Milestone 1 — Fix Stage 1 Object Detection *(v1 Done; Fine-Tune Remaining)*
- [x] `M1.1` Download `keremberke/garbage-object-detection`, unify 9-class taxonomy in `config/dataset_classes.yaml`, and generate `data/processed/data.yaml`.
- [x] `M1.2` Fine-tune **YOLO11n** on Google Colab (`50` epochs); place `best.pt` at `weights/runs/litter_v1/weights/best.pt` and wire `config/default.yaml`, `detector.py`, and `waste_analytics.py`.
- [x] `M1.3` Fine-tuned checkpoint is present at the project root as `best_fine.pt`; the v1 checkpoint remains under `weights/runs/litter_v1/weights/best.pt`.

### Milestone 2 — Tracking, Classification & CRI Engine *(Next)*
- [x] `M2.1a` Fix `src/dashboard.py` `width="stretch"` warning and add `Single Photo (5 m)` mode so single-image uploads compute realistic GDI.
- [x] `M2.1b` Add CRI, degradability (`degradable` vs `non_degradable`), and waste-stream metrics to `src/dashboard.py`.
- [x] `M2.2` Add opt-in IoU video tracking in `src/item_counter.py` so sampled frames do not double-count items.
- [x] `M2.3` Implement `config/waste_weights.yaml`, `src/waste_taxonomy.py`, and `src/cri_calculator.py`; wire CRI into `SegmentReport`, `reporter.py`, `map_generator.py`, and `alert_engine.py`.

### Milestone 3 — Citizen/BBMP Login, Bengaluru Map & Ward Automation
- [x] `M3.1` Create SQLite DB (`backend/db/`): `User`, `Incident`, `CitizenReport`, `Alert`, `CleanupVerification`.
- [x] `M3.2` Add RBAC login (`citizen`, `bbmp_officer`, `volunteer`) + FastAPI image upload (`/reports/upload`), incident list, assign, and resolve endpoints.
- [x] `M3.3` Add EXIF GPS extraction, PII face/plate blur, 50m spatial clustering, and optional Bengaluru BBMP Ward GeoJSON routing.
- [x] `M3.4` Build AI Before/After cleanup verification (≤50m geo-fence + YOLO drop check → auto-close incident).
- [x] `M3.5` Connect the Citizen, BBMP, and NGO Streamlit surfaces to the live API with demo fallbacks.

### Milestone 4 — Real-Time Alerts & Validation
- [x] `M4.1` Wire `backend/services/notification.py` to In-App Dispatch, optional Email (SMTP), and optional Telegram Bot (`sendPhoto` + `sendLocation` + CRI alert).
- [x] `M4.2` End-to-end test completed on five Bengaluru roadside images and one video; 106 automated tests pass. Model undercounting is documented in `output/bengaluru_validation/validation_report.md` and requires a future quality-tuning pass.

---

*Plan cleaned up: 2026-12-07. Trimmed duplicate/overkill Phase 7 infra (Celery, Redis, Supabase, Alembic, gamification badges) and focused on the 4 core milestones.*
