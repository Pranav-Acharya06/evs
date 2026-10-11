# Dataset Sources, Licences, and Download Instructions

## 1. pLitterStreet

| Field | Value |
|-------|-------|
| Full name | pLitterStreet — Street Level Plastic Litter Detection Dataset |
| Version | 1.0.0 |
| Published | March 31, 2022 |
| DOI | 10.5281/zenodo.8288500 |
| URL | https://zenodo.org/records/8288500 |
| Images | ~13,000 (vehicle-mounted, street-facing camera) |
| Annotation format | COCO JSON (`annotations_train.json`, `annotations_val.json`) |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Image archive | `images.zip` — **13.7 GB** |
| Annotation archive | `annotations.zip` — 8.8 MB |

### Required citation
> Mandhati, S. R., Deshapriya, L., Mendis, C. L., Gunasekara, K., Yrle, F., & Chaksan, A. (2022). *pLitterStreet — Street Level Plastic Litter Detection Dataset* (Version 1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8288500

### Download procedure
1. Download `annotations.zip` first (8.8 MB) and inspect the class list.
2. Select a pilot subset (~500–1,000 images) using image IDs from `annotations_train.json`.
3. Download only the required images from `images.zip` using the Zenodo API or partial extraction.
4. **Do not commit images or weights to Git.**

### Class mapping status
**PLACEHOLDER — fill in `config/dataset_classes.yaml` after inspecting `annotations_train.json`.**

---

## 2. TACO

| Field | Value |
|-------|-------|
| Full name | Trash Annotations in Context (TACO) |
| URL | https://tacodataset.org / https://github.com/pedropro/TACO |
| Images | ~1,500 (open-source) + larger set via download script |
| Annotation format | COCO JSON |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Classes | 60 fine-grained categories |

### Download procedure
```bash
git clone https://github.com/pedropro/TACO.git
cd TACO
pip install -r requirements.txt
python download.py
```

### Class mapping status
**DRAFT** — see `config/dataset_classes.yaml`. Verify against downloaded `annotations.json`.

---

## 3. Custom Bengaluru Dataset

| Field | Value |
|-------|-------|
| Status | Not yet collected |
| Collection protocol | See `docs/collection_protocol.md` |
| Annotation tool | Label Studio or Roboflow (TBD) |
| Annotation format | YOLO (native, canonical class IDs) |
| Licence | Owned by the project team |

---

## 4. Optional Roboflow Dataset

- Browse https://universe.roboflow.com and search for "litter", "garbage", "trash".
- Check licence before use (many are CC BY 4.0; some are non-commercial only).
- Download directly in YOLO format — no conversion needed.
- Record the dataset name, version, and URL here when selected.

---

## General Rules

- Raw datasets go in `data/raw/` — **excluded from Git via `.gitignore`**.
- Keep a download log with: dataset name, version, download date, file checksums.
- Never fabricate download statistics or evaluation results.
