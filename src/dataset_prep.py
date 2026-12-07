"""
dataset_prep.py
===============
Module 2 — Dataset download helpers, annotation inspection,
class remapping, and YOLO-format export.

Responsibilities
----------------
1. Verify a downloaded annotation file (COCO JSON).
2. Inspect and report class distributions.
3. Remap source class IDs/names → canonical project class IDs.
4. Convert COCO bounding boxes → YOLO format (normalised cx, cy, w, h).
5. Export images + labels into the YOLO directory structure.
6. Generate a data.yaml for Ultralytics training.

COCO → YOLO bounding box conversion
-------------------------------------
COCO stores boxes as  [x_min, y_min, width, height]  (absolute pixels).
YOLO expects           [cx, cy, w, h]                 (normalised 0–1).

    cx = (x_min + w/2) / img_width
    cy = (y_min + h/2) / img_height
    w  = width  / img_width
    h  = height / img_height

This module does NOT download large image archives.
Use scripts/download_pilot.py for that.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

# Canonical class list — must match config/dataset_classes.yaml
CANONICAL_CLASSES: list[str] = [
    "plastic",         # 0
    "paper",           # 1
    "cardboard",       # 2
    "glass",           # 3
    "metal",           # 4
    "biodegradable",   # 5
    "pile",            # 6
    "trash_bin",       # 7
    "other_litter",    # 8
]

NUM_CLASSES = len(CANONICAL_CLASSES)


# ---------------------------------------------------------------------------
# COCO annotation inspection
# ---------------------------------------------------------------------------

def load_coco_annotations(json_path: Path) -> dict:
    """
    Load and minimally validate a COCO JSON annotation file.

    Parameters
    ----------
    json_path : Path
        Path to the COCO JSON file.

    Returns
    -------
    dict
        Parsed COCO annotation dict with keys:
        'images', 'annotations', 'categories'.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required COCO keys are missing.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {json_path}")

    logger.info("Loading COCO annotations from %s", json_path)

    with json_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    required_keys = {"images", "annotations", "categories"}
    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(
            f"COCO JSON is missing required keys: {missing}\n"
            f"Found keys: {set(data.keys())}"
        )

    logger.info(
        "Loaded: %d images, %d annotations, %d categories",
        len(data["images"]),
        len(data["annotations"]),
        len(data["categories"]),
    )
    return data


def inspect_coco_classes(coco_data: dict) -> dict:
    """
    Report class names and annotation counts in a COCO dataset.

    Parameters
    ----------
    coco_data : dict
        Parsed COCO annotation dict.

    Returns
    -------
    dict
        {
          "categories": list of {id, name, supercategory},
          "annotation_counts": {category_name: count},
          "total_images": int,
          "total_annotations": int,
          "images_without_annotations": int,
        }
    """
    categories = {cat["id"]: cat for cat in coco_data["categories"]}
    ann_counts: Counter = Counter()

    for ann in coco_data["annotations"]:
        cat_id = ann.get("category_id")
        if cat_id in categories:
            ann_counts[categories[cat_id]["name"]] += 1

    annotated_image_ids = {ann["image_id"] for ann in coco_data["annotations"]}
    images_without_ann = len(coco_data["images"]) - len(annotated_image_ids)

    return {
        "categories": [
            {
                "id": cat["id"],
                "name": cat["name"],
                "supercategory": cat.get("supercategory", ""),
            }
            for cat in sorted(categories.values(), key=lambda c: c["id"])
        ],
        "annotation_counts": dict(ann_counts.most_common()),
        "total_images": len(coco_data["images"]),
        "total_annotations": len(coco_data["annotations"]),
        "images_without_annotations": images_without_ann,
    }


def print_class_report(report: dict, dataset_name: str = "Dataset") -> None:
    """Print a human-readable class distribution report to stdout."""
    print(f"\n{'='*60}")
    print(f"  {dataset_name} — Class Distribution Report")
    print(f"{'='*60}")
    print(f"  Total images      : {report['total_images']:,}")
    print(f"  Total annotations : {report['total_annotations']:,}")
    print(f"  Images with no annotation: {report['images_without_annotations']:,}")
    print(f"\n  {'Class':<35} {'Annotations':>12}")
    print(f"  {'-'*35} {'-'*12}")
    for name, count in report["annotation_counts"].items():
        pct = 100 * count / max(report["total_annotations"], 1)
        print(f"  {name:<35} {count:>8,}  ({pct:5.1f}%)")
    print(f"{'='*60}\n")


def select_pilot_images(
    coco_data: dict,
    *,
    n: int = 500,
    seed: int = 42,
    preferred_classes: Optional[list[str]] = None,
) -> list[int]:
    """Select a balanced pilot subset of annotated images.

    The selection prefers images with classes that are useful for waste detection,
    while still keeping a small number of background/clean examples. This is a
    lightweight strategy for early-phase training on a subset of the full dataset.
    """
    if n <= 0:
        return []

    if preferred_classes is None:
        preferred_classes = [
            "litter",
            "plastic bag",
            "sachet",
            "bottle",
            "straw",
            "pile",
        ]

    categories = {cat["id"]: cat["name"] for cat in coco_data.get("categories", [])}
    image_labels: dict[int, list[str]] = defaultdict(list)
    for ann in coco_data.get("annotations", []):
        cat_name = categories.get(ann.get("category_id"))
        if cat_name:
            image_labels[ann["image_id"]].append(cat_name)

    annotated_image_ids = sorted(image_labels.keys())
    if not annotated_image_ids:
        logger.warning("No annotated images found in the COCO data; returning empty pilot subset.")
        return []

    if n >= len(annotated_image_ids):
        return annotated_image_ids

    def image_score(image_id: int) -> tuple[int, int]:
        labels = image_labels.get(image_id, [])
        score = 0
        for label in labels:
            if label in preferred_classes:
                score += 3
            elif label in {"cup", "rope", "trash bin", "face mask"}:
                score += 1
        score += min(len(labels), 5)
        return score, image_id

    rng = random.Random(seed)
    ranked = sorted(annotated_image_ids, key=lambda image_id: image_score(image_id), reverse=True)
    # Add a little randomness for ties while preserving overall ranking.
    ranked = sorted(ranked, key=lambda image_id: (image_score(image_id)[0], rng.random()), reverse=True)
    return ranked[:n]


def build_pilot_coco_subset(coco_data: dict, image_ids: list[int]) -> dict:
    """Build a COCO dict containing only the selected pilot images and their annotations."""
    selected_set = set(image_ids)
    selected_images = [img for img in coco_data.get("images", []) if img["id"] in selected_set]
    selected_annotations = [
        ann for ann in coco_data.get("annotations", []) if ann.get("image_id") in selected_set
    ]

    return {
        "images": selected_images,
        "annotations": selected_annotations,
        "categories": coco_data.get("categories", []),
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
    }


def filter_clean_coco_subset(
    coco_data: dict,
    *,
    include_classes: set[str],
    exclude_classes: Optional[set[str]] = None,
    max_images: Optional[int] = None,
) -> dict:
    """Keep only COCO images containing *include_classes* and zero *exclude_classes*.

    Prevents generic catch-all classes (e.g. pLitterStreet's ``litter`` which
    makes up 73.9% of boxes) from flooding fine-grained training splits.
    """
    categories = {cat["id"]: cat["name"] for cat in coco_data.get("categories", [])}
    excluded = exclude_classes or set()

    labels_by_image: dict[int, set[str]] = defaultdict(set)
    for ann in coco_data.get("annotations", []):
        cat_name = categories.get(ann.get("category_id"))
        if cat_name:
            labels_by_image[ann["image_id"]].add(cat_name)

    selected_ids = [
        img_id
        for img_id, names in labels_by_image.items()
        if (names & include_classes) and not (names & excluded)
    ]
    selected_ids.sort()
    if max_images is not None:
        selected_ids = selected_ids[:max_images]

    return build_pilot_coco_subset(coco_data, selected_ids)


def split_coco_dataset(
    coco_data: dict,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, dict]:
    """Deterministically split a single COCO dataset into train/val/test dicts."""
    image_ids = [img["id"] for img in coco_data.get("images", [])]
    rng = random.Random(seed)
    rng.shuffle(image_ids)

    n_total = len(image_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    return {
        "train": build_pilot_coco_subset(coco_data, image_ids[:n_train]),
        "val": build_pilot_coco_subset(coco_data, image_ids[n_train : n_train + n_val]),
        "test": build_pilot_coco_subset(coco_data, image_ids[n_train + n_val :]),
    }


def merge_yolo_dataset(
    source_dir: Path,
    output_dir: Path,
    synonym_map: dict[str, int],
    *,
    prefix: str = "rf_",
    fallback_id: Optional[int] = None,
) -> dict[str, int]:
    """Remap an exported YOLO dataset (e.g. Roboflow) into canonical IDs 0-8."""
    data_yaml = source_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found in YOLO dataset: {source_dir}")

    meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    raw_names = meta.get("names", [])
    if isinstance(raw_names, dict):
        src_names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        src_names = {idx: str(name) for idx, name in enumerate(raw_names)}

    default_id = (
        fallback_id
        if fallback_id is not None
        else CANONICAL_CLASSES.index("other_litter")
    )
    normalized_synonyms = {k.lower().strip(): int(v) for k, v in synonym_map.items()}
    id_remap: dict[int, int] = {}
    for src_id, src_name in src_names.items():
        key = src_name.lower().strip()
        id_remap[src_id] = normalized_synonyms.get(key, default_id)

    split_aliases = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    merged_counts: dict[str, int] = {}

    for src_split, dst_split in split_aliases.items():
        src_img_dir = source_dir / src_split / "images"
        src_lbl_dir = source_dir / src_split / "labels"
        if not src_img_dir.exists():
            src_img_dir = source_dir / "images" / src_split
            src_lbl_dir = source_dir / "labels" / src_split
        if not src_img_dir.exists():
            continue

        dst_img_dir = output_dir / "images" / dst_split
        dst_lbl_dir = output_dir / "labels" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in image_exts:
                continue
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            remapped_lines: list[str] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    new_cls = id_remap.get(int(parts[0]), default_id)
                    remapped_lines.append(" ".join([str(new_cls), *parts[1:]]))

            out_stem = f"{prefix}{img_path.stem}"
            shutil.copy2(img_path, dst_img_dir / f"{out_stem}{img_path.suffix}")
            (dst_lbl_dir / f"{out_stem}.txt").write_text(
                "\n".join(remapped_lines), encoding="utf-8"
            )
            count += 1

        if count:
            merged_counts[dst_split] = merged_counts.get(dst_split, 0) + count

    return merged_counts


# ---------------------------------------------------------------------------
# Class remapping
# ---------------------------------------------------------------------------

def load_class_map(class_map_path: Path) -> dict[str, Optional[int]]:
    """
    Load the source-dataset → canonical class mapping from YAML.

    Parameters
    ----------
    class_map_path : Path
        Path to config/dataset_classes.yaml.

    Returns
    -------
    dict[str, Optional[int]]
        Maps source class name → canonical class ID.
        Returns None for source classes that are intentionally excluded.

    Raises
    ------
    FileNotFoundError, ValueError
    """
    if not class_map_path.exists():
        raise FileNotFoundError(f"Class map not found: {class_map_path}")

    with class_map_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    return data


def build_coco_to_canonical_map(
    coco_data: dict,
    source_name: str,
    class_map_config: dict,
) -> dict[int, Optional[int]]:
    """
    Build a mapping from COCO category_id → canonical class_id.

    Parameters
    ----------
    coco_data : dict
        Parsed COCO annotation dict.
    source_name : str
        Key in class_map_config (e.g. "taco" or "plitterstreet").
    class_map_config : dict
        Parsed contents of config/dataset_classes.yaml.

    Returns
    -------
    dict[int, Optional[int]]
        {coco_category_id: canonical_class_id or None (=exclude)}.
    """
    source_cfg = class_map_config.get(source_name, {})
    status = source_cfg.get("status", "")

    if "PLACEHOLDER" in status or "DRAFT" in status:
        logger.warning(
            "Class map for '%s' has status: %s\n"
            "Verify the mapping before running training.",
            source_name,
            status,
        )

    name_to_canonical: dict[str, Optional[int]] = source_cfg.get("mapping", {})
    coco_categories = {cat["name"]: cat["id"] for cat in coco_data["categories"]}

    result: dict[int, Optional[int]] = {}
    unmapped: list[str] = []

    fallback_id = CANONICAL_CLASSES.index("other_litter")
    for cat_name, cat_id in coco_categories.items():
        if cat_name in name_to_canonical:
            result[cat_id] = name_to_canonical[cat_name]
        else:
            unmapped.append(cat_name)
            result[cat_id] = fallback_id  # default → other_litter

    if unmapped:
        logger.warning(
            "The following %d classes from '%s' are not in the mapping "
            "and will be assigned to 'other_litter' (id=%d):\n  %s",
            len(unmapped),
            source_name,
            fallback_id,
            "\n  ".join(unmapped),
        )

    return result


# ---------------------------------------------------------------------------
# COCO → YOLO conversion
# ---------------------------------------------------------------------------

def coco_bbox_to_yolo(
    bbox: list[float],
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float]:
    """
    Convert a COCO bounding box to YOLO normalised format.

    COCO: [x_min, y_min, width, height]  (absolute pixels)
    YOLO: [cx, cy, w, h]                 (normalised 0–1)

    Parameters
    ----------
    bbox : list[float]
        COCO bounding box [x_min, y_min, width, height].
    img_width : int
        Image width in pixels.
    img_height : int
        Image height in pixels.

    Returns
    -------
    tuple[float, float, float, float]
        (cx, cy, w, h) all normalised to [0, 1].

    Raises
    ------
    ValueError
        If the resulting box is degenerate or out of bounds.
    """
    x_min, y_min, bw, bh = bbox

    cx = (x_min + bw / 2) / img_width
    cy = (y_min + bh / 2) / img_height
    w = bw / img_width
    h = bh / img_height

    # Clamp to [0, 1] to handle minor annotation boundary violations
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))

    if w <= 0 or h <= 0:
        raise ValueError(
            f"Degenerate bounding box after conversion: "
            f"bbox={bbox}, img=({img_width}×{img_height})"
        )

    return cx, cy, w, h


def convert_coco_to_yolo(
    coco_data: dict,
    image_source_dir: Path,
    output_dir: Path,
    category_id_to_canonical: dict[int, Optional[int]],
    split: str = "train",
    max_images: Optional[int] = None,
    filename_prefix: str = "",
) -> dict:
    """
    Convert a COCO-annotated dataset to YOLO directory format.

    Output structure:
        output_dir/
            images/<split>/
            labels/<split>/

    Parameters
    ----------
    coco_data : dict
        Parsed COCO annotation dict.
    image_source_dir : Path
        Directory containing the original images.
    output_dir : Path
        Root output directory for YOLO-format data.
    category_id_to_canonical : dict
        Mapping from COCO category_id to canonical class_id.
        None values mean the annotation should be skipped.
    split : str
        "train", "val", or "test".
    max_images : int, optional
        If set, process only the first N images (for pilot subsets).

    Returns
    -------
    dict
        Conversion statistics:
        {
          "images_processed": int,
          "images_skipped_not_found": int,
          "annotations_converted": int,
          "annotations_skipped_excluded_class": int,
          "annotations_skipped_degenerate": int,
        }
    """
    img_dir = output_dir / "images" / split
    lbl_dir = output_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # Build image_id → image metadata lookup
    image_lookup: dict[int, dict] = {img["id"]: img for img in coco_data["images"]}

    # Build image_id → list of annotations
    ann_by_image: dict[int, list] = defaultdict(list)
    for ann in coco_data["annotations"]:
        ann_by_image[ann["image_id"]].append(ann)

    stats = {
        "images_processed": 0,
        "images_skipped_not_found": 0,
        "annotations_converted": 0,
        "annotations_skipped_excluded_class": 0,
        "annotations_skipped_degenerate": 0,
    }

    image_ids = list(image_lookup.keys())
    if max_images is not None:
        image_ids = image_ids[:max_images]
        logger.info("Pilot mode: processing %d of %d images.", max_images, len(image_lookup))

    for img_id in image_ids:
        img_meta = image_lookup[img_id]
        file_name = img_meta["file_name"]
        src_img = image_source_dir / file_name
        if not src_img.exists():
            alt_img = image_source_dir / Path(file_name).name
            if alt_img.exists():
                src_img = alt_img

        if not src_img.exists():
            logger.debug("Image not found, skipping: %s", src_img)
            stats["images_skipped_not_found"] += 1
            continue

        img_width = img_meta["width"]
        img_height = img_meta["height"]
        annotations = ann_by_image.get(img_id, [])

        yolo_lines: list[str] = []
        for ann in annotations:
            cat_id = ann.get("category_id")
            canonical_id = category_id_to_canonical.get(cat_id)

            if canonical_id is None:
                stats["annotations_skipped_excluded_class"] += 1
                continue

            try:
                cx, cy, w, h = coco_bbox_to_yolo(ann["bbox"], img_width, img_height)
            except ValueError as exc:
                logger.warning("Skipping degenerate annotation %d: %s", ann["id"], exc)
                stats["annotations_skipped_degenerate"] += 1
                continue

            yolo_lines.append(f"{canonical_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            stats["annotations_converted"] += 1

        # Copy image with optional prefix so merged datasets never collide
        safe_rel = Path(file_name).as_posix().replace("/", "_")
        out_name = f"{filename_prefix}{safe_rel}" if filename_prefix else src_img.name
        dst_img = img_dir / out_name
        shutil.copy2(src_img, dst_img)

        # Write label file (empty file = background image, which is valid)
        stem = dst_img.stem
        lbl_file = lbl_dir / f"{stem}.txt"
        lbl_file.write_text("\n".join(yolo_lines), encoding="utf-8")

        stats["images_processed"] += 1

    logger.info(
        "Conversion complete [%s]: %d images, %d annotations converted.",
        split,
        stats["images_processed"],
        stats["annotations_converted"],
    )
    return stats


# ---------------------------------------------------------------------------
# data.yaml generation
# ---------------------------------------------------------------------------

def generate_data_yaml(
    output_dir: Path,
    train_path: str,
    val_path: str,
    test_path: Optional[str] = None,
    class_names: Optional[list[str]] = None,
) -> Path:
    """
    Generate a data.yaml file for Ultralytics YOLO training.

    Parameters
    ----------
    output_dir : Path
        Directory to write data.yaml into.
    train_path : str
        Absolute or relative path to the training images directory.
    val_path : str
        Absolute or relative path to the validation images directory.
    test_path : str, optional
        Absolute or relative path to the test images directory.
    class_names : list[str], optional
        Class name list.  Defaults to CANONICAL_CLASSES.

    Returns
    -------
    Path
        Path to the generated data.yaml file.
    """
    names = class_names if class_names is not None else CANONICAL_CLASSES

    content = {
        "path": str(output_dir.resolve()),
        "train": train_path,
        "val": val_path,
        "nc": len(names),
        "names": names,
    }
    if test_path is not None:
        content["test"] = test_path

    yaml_path = output_dir / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.dump(content, fh, default_flow_style=False, sort_keys=False)

    logger.info("data.yaml written to %s", yaml_path)
    return yaml_path
