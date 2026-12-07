# Computer Vision-Based Roadside Garbage Density Estimation
## Clean Project Plan & Architecture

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
| **Model Weights** | `weights/runs/litter_v1/weights/best.pt` (5.5 MB, 9 classes) | 🟡 Baseline v1 trained on `keremberke` (val mAP50 `0.538` / test `0.449`); detects trash on dumps (`10` items), needs Indian plastic-bag & `pile` fine-tune |
| **API & Role UIs** | `backend/api/main.py`, `backend/services/waste_service.py`, `frontend/web/`, `frontend/swmbs-dashboard/`, `frontend/ngo-dashboard/` | 🟡 Scaffolds only (hardcoded demo rows, no DB, no auth, no image upload endpoint yet) |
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
- [ ] `M1.3` Fine-tune `best.pt` (`20` epochs) with **Indian Domestic Trash (DataCluster Labs)** + **GarbagePile / Trash Bag (Roboflow)** + optional clean **pLitterStreet** subset to fix outdoor plastic bags (`paper` → `plastic`) and `pile` detection.

### Milestone 2 — Tracking, Classification & CRI Engine *(Next)*
- [x] `M2.1a` Fix `src/dashboard.py` `width="stretch"` warning and add `Single Photo (5 m)` mode so single-image uploads compute realistic GDI.
- [ ] `M2.1b` Add CRI, degradability (`degradable` vs `non_degradable`), and waste-stream charts to `src/dashboard.py` + fix sidebar layout.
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
