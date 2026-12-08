# EVS Civic Waste Intelligence Platform

EVS combines roadside litter detection with a Bengaluru civic-response workflow. It uses a fine-tuned YOLO model to detect waste, calculates GDI and CRI scores, stores GPS-tagged incidents, prioritises them for BBMP/NGO action, and verifies cleanup evidence.

The repository supports both the computer-vision pipeline and a local multi-role civic demo.

## Current status

| Area | Status |
|---|---|
| Fine-tuned waste detector | `best_fine.pt` is the active model; v1 remains a fallback/reference |
| GDI, CRI, degradability and waste taxonomy | Implemented in `src/` and `config/waste_weights.yaml` |
| Image/video inference and optional IoU tracking | Implemented |
| SQLite incidents, assignments and RBAC | Implemented |
| Citizen reporting with GPS/camera capture | Implemented |
| BBMP, NGO volunteer and BBMP employee workflows | Implemented |
| Bengaluru map, ward routing and priority queues | Implemented |
| Cleanup closeout with GPS/image checks | Implemented |
| Certificates, badges, notifications and profile records | Implemented |
| SMTP/Telegram dispatch | Optional integrations; credentials are environment-based |
| Downloadable certificate PDFs and production deployment | Future enhancement |

## What the system does

1. A citizen uploads a roadside image or captures one from a phone.
2. The API runs local YOLO inference, extracts GPS/EXIF data where available, calculates GDI and CRI, and creates an incident in SQLite.
3. The incident is shown on the Bengaluru map and sorted by active status, criticality, CRI, and age.
4. A BBMP officer assigns a verified NGO volunteer or BBMP employee.
5. The assigned worker can generate a short-lived mobile cleanup link, capture live camera/GPS evidence, and submit one final cleanup image.
6. The server compares the cleanup image with the original location and scene:
   - strong location, scene, and cleanliness improvement: automatic resolution;
   - partial improvement: remains assigned and is sent to BBMP for review;
   - mismatch or failed detection: rejected safely.
7. Resolution creates worker certificates/badges and notifications while retaining incident metadata and audit history.

Live preview frames are analyzed temporarily. Only an explicitly submitted final image creates or updates a civic record.

## Architecture

```mermaid
flowchart LR
    Citizen[Citizen phone or upload] --> Portal[Unified Streamlit portal]
    Worker[NGO/BBMP worker phone] --> Mobile[HTTPS mobile capture]
    Portal --> API[FastAPI API :8000]
    Mobile --> API
    API --> Detector[YOLO fine-tuned detector]
    Detector --> Metrics[GDI + CRI + taxonomy]
    Metrics --> DB[(SQLite civic database)]
    DB --> BBMP[BBMP officer workspace]
    DB --> NGO[NGO volunteer workspace]
    DB --> Employee[BBMP employee workspace]
    DB --> Map[Bengaluru incident map]
    BBMP --> Alerts[In-app / optional SMTP / Telegram]
    Worker --> Closeout[GPS + scene similarity + before/after verification]
    Closeout --> DB
```

### Main components

- `src/`: detector, video sampling, tracking, GDI, CRI, GPS/EXIF, blur, reports and maps.
- `backend/api/main.py`: FastAPI authentication, uploads, incidents, assignments, mobile sessions, cleanup verification, profiles and notifications.
- `backend/db/store.py`: SQLite schema, migrations, RBAC persistence, assignments, profiles, badges, certificates, notifications and retention cleanup.
- `frontend/portal/app.py`: unified role-based Streamlit entrypoint.
- `frontend/citizen-dashboard/`, `frontend/swmbs-dashboard/`, `frontend/ngo-dashboard/`, `frontend/web/`: standalone and fallback role surfaces.
- `config/`: model, civic, waste-weight and class configuration.
- `scripts/`: dataset preparation, inference, HTTPS certificate creation and validation utilities.
- `notebooks/03_finetune_street_litter.ipynb`: fine-tuning workflow used to produce `best_fine.pt`.
- `tests/`: unit and civic workflow tests.

## Role workflows

### Citizen

- Opens the Citizen workspace.
- Connects a phone on the same Wi-Fi/hotspot or uses manual upload.
- Allows camera and GPS permissions.
- Sees live detection previews and bounding boxes.
- Explicitly captures one final frame.
- Receives a full-screen upload confirmation with session, GPS, incident, GDI, CRI and detected-item details.
- Tracks the submitted incident and its status.

### NGO volunteer and BBMP employee

- Logs into the matching role workspace.
- Claims an Open incident with the authenticated account.
- Generates a one-use cleanup-proof link valid for 15 minutes.
- Opens the link on a phone connected to the same network.
- Sees live detection and bounding boxes, GPS, and a final capture button.
- Submits a cleanup image for server-side comparison.
- Receives the cleaned-area statistics and either an automatic-resolution result or BBMP-review result.

Workers cannot resolve incidents themselves. A cleanup link is bound to the incident and worker, and resolved incidents cannot be reassigned.

### BBMP officer

- Reviews the priority queue and Bengaluru map.
- Assigns only verified NGO volunteers or BBMP employees.
- Sees assignment history, cleanup submissions, notifications and GPS evidence.
- Manually resolves assigned incidents when review is required.
- Resolution awards completion certificates and threshold badges to involved workers.

### EVS Analysis

The analysis workspace retains the original image/video detection, GDI, CRI, class breakdown, tracking and dashboard functionality.

## GDI and CRI

For a surveyed road strip:

```text
Area A = segment length L x strip width W
GDI = (individual litter count N / A) x normalization factor
```

Piles and bins are reported separately from individual litter items. CRI combines waste type, degradability, hazard/pollution factors, count and area using `config/waste_weights.yaml`.

GDI grade bands are provisional and must be calibrated for the intended Bengaluru survey method. See `docs/gdi_definition.md` and `docs/validation_plan.md`.

## Setup

### Requirements

- Python 3.11 or later
- Git
- CPU is sufficient for local inference; GPU training is performed in Colab
- A phone and laptop on the same Wi-Fi/hotspot for mobile capture

```powershell
git clone <repository-url>
cd evs
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Copy the fine-tuned model checkpoint into the project root as:

```text
best_fine.pt
```

Model binaries are intentionally excluded from Git.

### Demo employee credentials

Fresh databases create the three BBMP employee accounts only when these environment variables are set:

```powershell
$env:EVS_BBMP_WORKER1_PASSWORD = "choose-a-strong-password"
$env:EVS_BBMP_WORKER2_PASSWORD = "choose-a-strong-password"
$env:EVS_BBMP_WORKER3_PASSWORD = "choose-a-strong-password"
```

The account emails are:

```text
bbmp.worker1@evs.local
bbmp.worker2@evs.local
bbmp.worker3@evs.local
```

`.env.example` documents the variables. Existing local database accounts retain their current password.

### Start the local demo

Use three terminals from the project root.

Terminal 1, API over local HTTPS:

```powershell
python scripts/create_local_https_cert.py <current-laptop-LAN-IP>
python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile .local_certs/key.pem --ssl-certfile .local_certs/cert.pem
```

Terminal 2, unified portal:

```powershell
streamlit run frontend/portal/app.py --server.port 8502
```

Open the portal at `http://localhost:8502`.

Terminal 3 is optional for the original standalone surfaces:

```powershell
streamlit run frontend/citizen-dashboard/app.py --server.port 8505
streamlit run frontend/swmbs-dashboard/app.py --server.port 8503
streamlit run frontend/ngo-dashboard/app.py --server.port 8504
```

For phone capture, open this on the phone:

```text
https://<current-laptop-LAN-IP>:8000/mobile
```

Accept the self-signed certificate warning and allow camera/location permissions. The unified portal detects the current LAN IP automatically. Set `EVS_MOBILE_URL` when a hotspot, VPN or multiple network adapters require an override.

## Important API routes

| Route | Purpose |
|---|---|
| `POST /auth/login` | Login and receive a bearer token |
| `POST /auth/register` | Citizen or NGO self-registration |
| `POST /reports/upload` | Citizen/volunteer roadside report |
| `GET /incidents` | Role-scoped, priority-sorted incident queue |
| `POST /incidents/{id}/assign` | BBMP assignment or worker claim |
| `POST /incidents/{id}/closeout-session` | Create a worker mobile cleanup link |
| `POST /incidents/{id}/closeout-upload` | Submit cleanup evidence |
| `PATCH /incidents/{id}/status` | BBMP status update |
| `POST /incidents/{id}/verify-upload` | Existing BBMP before/after verification |
| `GET /me/profile` | Profile, certificates and badges |
| `PATCH /me/profile` | Save profile fields |
| `POST /me/profile/photo` | Save profile photo |
| `GET /users/search` | Search discoverable verified profiles |
| `GET /notifications` | Read persisted notifications |
| `POST /messages` | Send an incident/community message |

## Data and retention

SQLite is created at `data/evs.sqlite3` during local use. Runtime evidence is stored under `data/uploads/` and profile photos under `data/profiles/`; these paths are ignored by Git.

Resolved incident image files are eligible for cleanup after the configured retention period, defaulting to five days through `EVS_RESOLVED_IMAGE_RETENTION_DAYS`. Incident metadata, assignment history, certificates, badges and audit records remain.

## Configuration

- `config/default.yaml`: detector, GDI and video settings; points to `best_fine.pt`.
- `config/waste_weights.yaml`: CRI material, degradability and hazard weights.
- `config/civic.yaml`: civic alert and dispatch thresholds.
- `EVS_API_BASE`: portal API URL override.
- `EVS_API_VERIFY=1`: enable TLS certificate verification for trusted certificates.
- `EVS_MOBILE_URL`: override the automatically detected phone URL.
- `EVS_RESOLVED_IMAGE_RETENTION_DAYS`: resolved-image retention period.
- `EVS_SMTP_*` and `EVS_TELEGRAM_BOT_TOKEN`: optional outbound notifications.

Do not commit `.env`, credentials, local certificates, databases, uploads, or model binaries.

## Datasets and training

The training workflow combines public litter datasets with custom/Indian street-litter data where available. See:

- `docs/dataset_sources.md`
- `docs/roadside_training_dataset_plan.md`
- `docs/local_training.md`
- `notebooks/03_finetune_street_litter.ipynb`

Datasets belong under `data/raw/` and are excluded from Git. The fine-tuned checkpoint is produced externally and copied into the project root as `best_fine.pt`.

## Tests

Run the full test suite:

```powershell
pytest -q --basetemp .pytest-tmp
```

The suite covers GDI, CRI, GPS, detector configuration, tracking/counting, alerts, civic persistence, assignments and cleanup verification.

## Roadmap

### Completed

- Core GDI pipeline, YOLO inference and fine-tuned model integration.
- CRI taxonomy, degradability metrics and optional video tracking.
- SQLite civic database with authentication and role-based access.
- Citizen upload, phone GPS/camera capture and Bengaluru map.
- BBMP assignment, NGO/employee task claiming and priority queues.
- Worker profiles, discoverability, messaging, notifications, certificates and badges.
- Cleanup closeout links with live detection, GPS geofencing, visual similarity and safe automatic/review outcomes.
- Resolved-image retention policy and local HTTPS support.

### Next enhancements

- Generate downloadable, branded certificate PDFs with QR codes.
- Improve model recall for small plastic, wrappers, styrofoam and mixed piles using more Bengaluru examples.
- Add production-grade password reset, persistent session management and deployment configuration.
- Add richer incident-scoped conversation history and notification read-state controls.
- Calibrate GDI/CRI thresholds with a larger labelled Bengaluru validation set.

## Limitations

- The fine-tuned detector can undercount or misclassify difficult litter scenes; its output should support, not replace, human review.
- GPS accuracy depends on the phone and environment. Cleanup verification uses a 50 m geofence.
- Scene similarity is a conservative computer-vision check, not proof of identity or legal evidence.
- Local HTTPS uses a self-signed certificate for the demo; it is not a production certificate.
- SMTP and Telegram integrations are optional and disabled unless configured.
- The local SQLite setup is intended for a controlled demo, not multi-instance production deployment.

## Licence

Source code: MIT Licence (see `LICENCE`). Dataset and imagery rights remain subject to their individual licences and ownership terms.
