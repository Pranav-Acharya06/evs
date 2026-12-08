# Computer Vision-Based Roadside Garbage Density Estimation

> Estimate roadside litter density using YOLO11 object detection, compute a
> normalised **Garbage Density Index (GDI)**, and visualise cleanliness
> hotspots on an interactive map.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture and Data Flow](#architecture-and-data-flow)
3. [GDI Formula](#gdi-formula)
4. [Directory Structure](#directory-structure)
5. [Setup](#setup)
6. [Running the Tests](#running-the-tests)
7. [Configuration](#configuration)
8. [Datasets](#datasets)
9. [Roadmap](#roadmap)
10. [Local vs. Colab](#local-vs-colab)
11. [Limitations and Caveats](#limitations-and-caveats)
12. [Licence](#licence)

---

## Project Overview

This project builds an end-to-end pipeline to:

1. Process roadside images or video with a YOLO11-based garbage detector.
2. Count unique garbage items per road segment (avoiding duplicate counting across frames).
3. Calculate the **Garbage Density Index (GDI)** for each segment.
4. Assign provisional cleanliness grades (Very Clean → Very Dirty).
5. Display results on an interactive Folium map and a Streamlit dashboard.

The project is designed to run inference on a CPU-only Windows laptop.
Model training requires a GPU and is performed on Google Colab.

---

## Architecture and Data Flow

```mermaid
flowchart LR
    A[Roadside image / video capture] --> B[Streamlit dashboard\nEVS / NGO / BBMP UI]
    B --> C[Backend API\nFastAPI endpoints]
    C --> D[YOLO11 detector\ntrained litter model]
    D --> E[Item counting\nclass aggregation]
    E --> F[GDI calculator\nN, A, grade]
    F --> G[Segment summary\nJSON / CSV]
    G --> H[Hotspot map\nFolium / Streamlit map]
    G --> I[NGO / BBMP prioritisation]
    G --> J[Alerts / review reports]

    K[Dataset sources\npLitterStreet, TACO, Bengaluru] --> L[COCO to YOLO conversion]
    L --> M[Training pipeline\nGPU on Colab]
    M --> N[best_fine.pt weights]
    N --> D

    style A fill:#1b2f2a,stroke:#6adf7d,color:#fff
    style B fill:#123124,stroke:#6adf7d,color:#fff
    style C fill:#0b2d2f,stroke:#6adf7d,color:#fff
    style D fill:#1d3c2e,stroke:#6adf7d,color:#fff
    style E fill:#1d3c2e,stroke:#6adf7d,color:#fff
    style F fill:#173f2b,stroke:#6adf7d,color:#fff
    style G fill:#173f2b,stroke:#6adf7d,color:#fff
    style H fill:#1d3c2e,stroke:#6adf7d,color:#fff
    style I fill:#1d3c2e,stroke:#6adf7d,color:#fff
    style J fill:#1d3c2e,stroke:#6adf7d,color:#fff
    style K fill:#0d2d2e,stroke:#7ae3b7,color:#fff
    style L fill:#0d2d2e,stroke:#7ae3b7,color:#fff
    style M fill:#0d2d2e,stroke:#7ae3b7,color:#fff
    style N fill:#0d2d2e,stroke:#7ae3b7,color:#fff
```

### System pipeline

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit UI
    participant API as FastAPI Service
    participant Model as YOLO11 Detector
    participant GDI as GDI Calculator
    participant Map as Hotspot Map / Reports

    User->>UI: Upload roadside image or video frame
    UI->>API: Send analysis request
    API->>Model: Run object detection
    Model-->>API: Detected litter objects
    API->>GDI: Count unique items, area, pile/bin details
    GDI-->>API: GDI score + grade
    API-->>UI: Segment result JSON
    UI->>Map: Render hotspot / summary view
    UI-->>User: GDI, class breakdown, and action summary
```

---

## GDI Formula

```
GDI = (N / A) × 20     where  A = L × W
```

| Symbol | Meaning | Default |
|--------|---------|---------|
| N | Unique **individual litter items** in segment; excludes piles and trash bins | — |
| L | Segment length | 100 m |
| W | Roadside strip width | 2 m (calibrate per camera) |
| A | Surveyed area (L × W) | 200 m² |

Counting rules:

- Individual litter items contribute to `N`.
- The same physical item must not be counted more than once across video frames
  or neighbouring segments.
- Waste piles are reported separately and do not contribute to `N`.
- Trash cans/bins are infrastructure context and are excluded from `N`.

**Grade bands (provisional):**

| Grade | GDI Range |
|-------|-----------|
| Very Clean | [0, 2) |
| Clean | [2, 5) |
| Moderate | [5, 10) |
| Dirty | [10, 20) |
| Very Dirty | [20, ∞) |

> ⚠️ Thresholds are adapted from the Clean Coast Index and are **not yet validated for Indian roads**.
> See `docs/gdi_definition.md` and `docs/validation_plan.md`.

---

## Directory Structure

```
evs/
├── config/              # YAML configuration files
├── data/                # Datasets — excluded from Git
├── docs/                # Documentation
├── notebooks/           # Google Colab training notebooks
├── scripts/             # CLI scripts
├── src/                 # Python source modules
├── tests/               # Unit tests
├── weights/             # Model weights — excluded from Git
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

---

## Setup

### Prerequisites

- Python 3.11 or later
- Git
- (Optional, for training) Google Colab account with Google Drive

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd evs
```

### 2. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For development (testing, linting):

```bash
pip install -r requirements-dev.txt
```

> **Note:** `ultralytics` installs a CPU build of PyTorch automatically on Windows.
> This is sufficient for inference. GPU training is done on Colab.

### Running the civic portal locally

The active detector weights are `best_fine.pt` (model binaries are intentionally excluded from Git). Start the API over local HTTPS and the unified role-based portal in separate terminals:

```powershell
python scripts/create_local_https_cert.py <current-laptop-LAN-IP>
python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile .local_certs/key.pem --ssl-certfile .local_certs/cert.pem
streamlit run frontend/portal/app.py --server.port 8502
```

Open `http://localhost:8502` on the laptop. For phone camera/GPS capture, open `https://<current-laptop-LAN-IP>:8000/mobile` on a phone connected to the same Wi-Fi or hotspot, accept the local certificate warning, and allow camera/location permissions. The portal detects the current LAN address automatically; set `EVS_MOBILE_URL` if the network has multiple adapters.

For a fresh database, set the three `EVS_BBMP_WORKER*_PASSWORD` variables in the shell before starting the API; `.env.example` is a template for those values. Demo worker passwords are intentionally not stored in source code. Existing local accounts keep their current database password.

---

## Running the Tests

```bash
pytest
```

All tests must pass before any new feature is merged.

```bash
pytest -v                         # verbose output
pytest tests/test_gdi_calculator.py  # single module
pytest --cov=src                  # with coverage report
```

---

## Configuration

All parameters are in [`config/default.yaml`](config/default.yaml).
Key settings:

| Key | Default | Description |
|-----|---------|-------------|
| `gdi.strip_width_m` | 2.0 | Roadside strip width — **calibrate per camera** |
| `gdi.normalization_factor` | 20 | GDI scalar multiplier |
| `video.sampling_interval` | 15 | Sample every N frames |
| `detector.model_variant` | yolo11n | YOLO11 variant |
| `detector.confidence_threshold` | 0.35 | Detection confidence cutoff |
| `detector.device` | cpu | `cpu` \| `cuda` \| `mps` |

**Do not hard-code any of these values in source code.**

---

## Datasets

| Dataset | Format | Licence | Size |
|---------|--------|---------|------|
| [pLitterStreet](https://zenodo.org/records/8288500) | COCO JSON | CC BY 4.0 | 13.7 GB images |
| [TACO](https://tacodataset.org) | COCO JSON | CC BY 4.0 | ~1,500+ images |
| Custom Bengaluru | YOLO | Team-owned | In progress |

See [`docs/dataset_sources.md`](docs/dataset_sources.md) for download instructions.

**Datasets are excluded from Git.** Download them into `data/raw/`.

---

## Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Setup, config, GDI core, unit tests | ✅ Complete |
| 1 | Data preparation and class mapping | 🟡 In progress (~85%; conversion/data.yaml pending) |
| 2 | Bengaluru data collection | ⬜ Not started |
| 3 | YOLO11 training and evaluation | ⬜ Not started |
| 4 | GDI pipeline and validation | 🟡 Implementation present; validation pending |
| 5 | Mapping and Streamlit dashboard | 🟡 Implemented locally; blurring/tests pending |
| 6 | Integration and final evaluation | ⬜ Not started |

---

## Local vs. Colab

| Task | Environment |
|------|-------------|
| All source code, tests, config | Local |
| Dataset preprocessing | Local |
| Model training (full) | Google Colab (GPU) |
| Inference, GDI, mapping, dashboard | Local (CPU) |

---

## Limitations and Caveats

- GDI grade thresholds are **provisional** and not validated for Indian roads.
- Frame-level sampling does **not guarantee unique item counts** — the same item may appear in multiple sampled frames.
- `N` counts only unique individual litter items; piles and trash bins are reported separately.
- Pretrained COCO weights do not reliably detect project-specific classes such as `pile` and `trash_bin`; custom garbage-trained weights are required for those classes.
- Strip width W is a configurable constant; it must be calibrated for each camera setup.
- The detector is trained on publicly available datasets; performance on Bengaluru roads may be lower than reported mAP.
- GPS mapping requires real coordinates; do not fabricate GPS data.

---

## Licence

Source code: MIT Licence (see `LICENCE`).  
Datasets: see individual dataset licences above.  
Custom Bengaluru imagery: owned by the project team.
