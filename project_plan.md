# Computer Vision-Based Roadside Garbage Density Estimation
## Clean Project Plan & Architecture

### Vision
1. **Detect & Quantify:** Run YOLO11 on roadside images/videos to estimate the **Garbage Density Index (GDI)** and a multi-factor **Criticality Rate Index (CRI)** (dry vs. wet/organic vs. hazardous, degradable vs. non-degradable, pollution vectors).
2. **Automate Bengaluru Civic Action:** Let citizens upload waste photo proof (with auto-GPS), route clustered incidents to the right **BBMP Ward**, notify crews via **In-App Dispatch + Email + Telegram**, and auto-close tickets on the Bengaluru map via **AI Before/After verification**.

---

## 1. Current Repository Status (Verified)

| Layer | Files | Status |
|---|---|---|
| **Core CV & GDI** | `src/config_loader.py`, `video_processor.py`, `detector.py`, `item_counter.py`, `gps_processor.py`, `gdi_calculator.py` | ✅ Working (`96` unit tests pass) |
| **Outputs & Alerts** | `src/map_generator.py`, `reporter.py`, `dashboard.py`, `alert_engine.py`, `waste_analytics.py` | ✅ Working locally (local JSON/HTML alerts; basic Dry/Wet/E-waste split) |
| **Data Prep** | `src/dataset_prep.py`, `scripts/download_*.py`, `prepare_pilot_yolo.py` | 🟡 Scripts ready; `data/processed/` & `data/pilot/` images are empty |
| **Model Weights** | `yolo11n.pt` (stock COCO 5.35 MB) | ❌ **Needs replacement** — live test showed `0` detections on roadside wrappers and `2` on an overflowing bin (`src/trainer.py` is a stub) |
| **API & Role UIs** | `backend/api/main.py`, `backend/services/waste_service.py`, `frontend/web/`, `frontend/swmbs-dashboard/`, `frontend/ngo-dashboard/` | 🟡 Scaffolds only (hardcoded demo rows, no DB, no auth, no image upload endpoint yet) |
| **Stubs** | `src/trainer.py`, `src/validator.py`, `scripts/export_report.py` | ⬜ Placeholders (2–3 lines each) |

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

## 5. Dataset Strategy (Fix Detection First)

| Dataset | Format & Size | Role |
|---|---|---|
| **`keremberke/garbage-object-detection`** *(Recommended #1)* | YOLO / COCO, **10,464 imgs** (CC BY 4.0) | Provides `biodegradable`, `cardboard`, `glass`, `metal`, `paper`, `plastic` — directly separates **Dry vs. Wet/Biodegradable** and **Degradable vs. Non-degradable** |
| **pLitterStreet** | COCO JSON, ~13k street imgs (CC BY 4.0) | Street-level perspective + `pile`, `trash_bin`, `sachet`, `plastic_bag`, `bottle` |
| **TACO** | COCO JSON, ~1,500+ imgs (CC BY 4.0) | Fine-grained litter in context |
| **Custom Bengaluru** | YOLO, 200–500 local photos | Local Indian road domain (sachets, food packets, dusty roads, mixed piles) |

---

## 6. Execution Milestones (Only What Matters Now)

### Milestone 1 — Fix Stage 1 Object Detection *(Immediate Priority)*
- [ ] `M1.1` Download `keremberke/garbage-object-detection` + `pLitterStreet` pilot subset; unify classes in `config/dataset_classes.yaml` and export `data/processed/data.yaml`.
- [ ] `M1.2` Fine-tune **YOLO11n / YOLO11s** on Google Colab (`50+` epochs); save `best.pt` to `weights/runs/` and point `config/default.yaml` to it.
- [ ] `M1.3` Re-test on the sample photos that failed with COCO weights; collect & annotate 200–300 Bengaluru roadside photos to close local gaps.

### Milestone 2 — Tracking, Classification & CRI Engine
- [ ] `M2.1` Fix `src/dashboard.py` UI polish (`width="stretch"` warning + sidebar layout) and add CRI / degradability charts.
- [ ] `M2.2` Add SORT/ByteTrack object tracking in `src/item_counter.py` so video frames do not double-count items.
- [ ] `M2.3` Implement `config/waste_weights.yaml`, `src/waste_taxonomy.py`, and `src/cri_calculator.py`; wire CRI into `SegmentReport`, `reporter.py`, `map_generator.py`, and `alert_engine.py`.

### Milestone 3 — Citizen/BBMP Login, Bengaluru Map & Ward Automation
- [ ] `M3.1` Create SQLite DB (`backend/db/`): `User`, `Incident`, `CitizenReport`, `Alert`, `CleanupVerification`.
- [ ] `M3.2` Add RBAC login (`citizen`, `bbmp_officer`, `volunteer`) + FastAPI image upload (`/reports/upload`), incident list, assign, and resolve endpoints.
- [ ] `M3.3` Add EXIF GPS extraction (`src/gps_processor.py`), PII face/plate blur (`src/video_processor.py`), 50m spatial clustering, and Bengaluru BBMP Ward GeoJSON routing.
- [ ] `M3.4` Build AI Before/After cleanup verification (≤50m geo-fence + YOLO drop check → auto-close incident).
- [ ] `M3.5` Connect **Citizen Portal** (`frontend/web/app.py`), **BBMP Dashboard** (`frontend/swmbs-dashboard/app.py`), and **NGO Portal** (`frontend/ngo-dashboard/app.py`) to the live API & Bengaluru map.

### Milestone 4 — Real-Time Alerts & Validation
- [ ] `M4.1` Wire `backend/services/notification.py` to **In-App Dispatch Board + Email (SMTP) + Telegram Bot** (`sendPhoto` + `sendLocation` + CRI alert).
- [ ] `M4.2` End-to-end test on real Bengaluru images/video + update unit tests (`pytest`).

---

*Plan cleaned up: 2026-12-07. Trimmed duplicate/overkill Phase 7 infra (Celery, Redis, Supabase, Alembic, gamification badges) and focused on the 4 core milestones.*
