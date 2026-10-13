"""
scripts/prepare_and_train_local.py
===================================
One-shot script to:
  1. Convert pLitterStreet COCO annotations → YOLO format  (full dataset)
  2. Generate data/processed/data.yaml
  3. Train YOLO11n on your local GPU (RTX 3050, CUDA)

Run from the project root:
    python scripts/prepare_and_train_local.py

Flags (edit below):
  PILOT_MODE  = True  → use 500 train + 100 val images (fast smoke-test)
  PILOT_MODE  = False → use the full 9,798 train images
"""

from __future__ import annotations
import sys
import json
from pathlib import Path

# ── Make src importable ───────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# ── Configuration — edit these ────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR    = ROOT / "data/raw/plitter"         # where annotations/ and images/ live
PROCESSED  = ROOT / "data/processed"           # output: images/, labels/, data.yaml
PILOT_MODE = False                              # True = 500 imgs (smoke test), False = full

TRAIN_ARGS = dict(
    model_variant  = "yolo11n",   # yolo11n (fastest) or yolo11s (better mAP)
    epochs         = 50,          # 50 for pilot; bump to 100-150 for full run
    imgsz          = 640,
    batch          = 8,           # RTX 3050 6GB: safe at batch=8 with 640px
    device         = "0",         # "0" = first GPU; "cpu" = CPU fallback
    workers        = 4,
    lr0            = 0.01,
    patience       = 5,           # stop after 5 epochs without validation improvement
    project        = str(ROOT / "weights/runs"),
    name           = "pilot_train" if PILOT_MODE else "full_train",
    exist_ok       = False,
    save_period    = 10,
)
# ── End configuration ─────────────────────────────────────────────────────────


def check_prerequisites() -> tuple[Path, Path]:
    """Verify raw data is in place before starting."""
    ann_train = RAW_DIR / "annotations/10_class_splits/annotations_train.json"
    img_dir   = RAW_DIR / "images"

    if not ann_train.exists():
        raise FileNotFoundError(
            f"Annotations not found: {ann_train}\n"
            "Extract annotations.zip to data/raw/plitter/ first."
        )
    if not img_dir.exists() or not any(img_dir.rglob("*.jpg")):
        raise FileNotFoundError(
            f"Images not found under: {img_dir}\n"
            "Extract images.zip to data/raw/plitter/ first.\n"
            "This takes a while — wait for extraction to complete."
        )

    n_images = sum(1 for _ in img_dir.rglob("*.jpg"))
    print(f"  Raw images found : {n_images:,}")
    for split in ("train", "val", "test"):
        ann_file = RAW_DIR / f"annotations/10_class_splits/annotations_{split}.json"
        coco = json.loads(ann_file.read_text(encoding="utf-8"))
        missing = [img["file_name"] for img in coco["images"]
                   if not (img_dir / img["file_name"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} missing images: {missing[:3]}")
    import torch
    if TRAIN_ARGS["device"] != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    return ann_train, img_dir


def convert_dataset(img_dir: Path) -> None:
    """Run COCO → YOLO conversion for train, val, and test splits."""
    from dataset_prep import (
        load_coco_annotations,
        load_class_map,
        convert_coco_to_yolo,
        generate_data_yaml,
    )

    class_map_path = ROOT / "config/dataset_classes.yaml"
    class_map_config = load_class_map(class_map_path)
    source = class_map_config["plitterstreet"]
    classes = sorted(source["training_classes"], key=lambda item: item["id"])
    class_names = [item["label"] for item in classes]
    cat_map = source["coco_to_yolo_map"]
    if [item["id"] for item in classes] != list(range(len(classes))):
        raise ValueError("Training class IDs must be contiguous from zero.")
    if cat_map != {item["coco_id"]: item["id"] for item in classes}:
        raise ValueError("COCO mapping disagrees with training classes.")

    splits = [
        ("train", None if not PILOT_MODE else 500),
        ("val",   None if not PILOT_MODE else 100),
        ("test",  None),
    ]

    for split_name, max_imgs in splits:
        ann_file = (
            RAW_DIR / "annotations/10_class_splits"
            / f"annotations_{split_name}.json"
        )
        if not ann_file.exists():
            print(f"  Skipping {split_name} — annotation file not found: {ann_file}")
            continue

        print(f"\n  Converting {split_name} split"
              + (f" (pilot: {max_imgs} images)" if max_imgs else f" (full dataset)") + "...")

        coco_data = load_coco_annotations(ann_file)
        if {cat["id"] for cat in coco_data["categories"]} != set(cat_map):
            raise ValueError(f"Unexpected COCO categories in {ann_file}")

        stats = convert_coco_to_yolo(
            coco_data              = coco_data,
            image_source_dir       = img_dir,
            output_dir             = PROCESSED,
            category_id_to_canonical = cat_map,
            split                  = split_name,
            max_images             = max_imgs,
        )
        print(f"    images_converted : {stats['images_processed']:,}")
        print(f"    images_skipped   : {stats.get('images_skipped_not_found', '?'):,}")
        print(f"    annotations_kept : {stats['annotations_converted']:,}")
        if stats["images_skipped_not_found"] or stats["annotations_skipped_degenerate"]:
            raise RuntimeError(f"Incomplete conversion for {split_name}: {stats}")

    # Generate data.yaml
    yaml_path = generate_data_yaml(
        output_dir = PROCESSED,
        train_path = "images/train",
        val_path   = "images/val",
        test_path  = "images/test",
        class_names = class_names,
    )
    print(f"\n  data.yaml written → {yaml_path}")
    print(yaml_path.read_text())


def verify_conversion() -> None:
    """Quick sanity check on converted files."""
    import yaml
    classes = yaml.safe_load((ROOT / "config/dataset_classes.yaml").read_text(encoding="utf-8"))["plitterstreet"]["training_classes"]
    expected_names = [item["label"] for item in sorted(classes, key=lambda item: item["id"])]
    actual = yaml.safe_load((PROCESSED / "data.yaml").read_text(encoding="utf-8"))
    if actual["names"] != expected_names:
        raise ValueError("Existing data.yaml has incorrect class names; reconvert the dataset.")
    issues = []
    for split in ["train", "val", "test"]:
        coco = json.loads((RAW_DIR / f"annotations/10_class_splits/annotations_{split}.json").read_text(encoding="utf-8"))
        selected = coco["images"]
        if PILOT_MODE and split in ("train", "val"):
            selected = selected[:500 if split == "train" else 100]
        expected = {Path(img["file_name"]).name for img in selected}
        imgs = [p for p in (PROCESSED / "images" / split).iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        lbls = list((PROCESSED / "labels" / split).glob("*.txt"))
        status = "OK" if (expected and {p.name for p in imgs} == expected
                          and {p.stem for p in lbls} == {p.stem for p in imgs}
                          and len(imgs) == len(lbls)) else "MISMATCH"
        print(f"  {split}: {len(imgs)} images, {len(lbls)} labels  [{status}]")
        if status != "OK":
            issues.append(split)

    if issues:
        raise RuntimeError(f"Incomplete converted dataset in splits: {issues}")
    else:
        print("\n  All splits look good.")


def run_training(resume: str | None = None) -> None:
    """Kick off YOLO11 training using src/trainer.py."""
    from trainer import Trainer

    data_yaml = PROCESSED / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml not found at {data_yaml}. Run conversion step first."
        )

    trainer = Trainer(config=None, data_yaml=data_yaml, **TRAIN_ARGS)

    print(f"\n  model  : {TRAIN_ARGS['model_variant']}")
    print(f"  epochs : {TRAIN_ARGS['epochs']}")
    print(f"  batch  : {TRAIN_ARGS['batch']}")
    print(f"  device : {TRAIN_ARGS['device']}")
    print(f"  data   : {data_yaml}")
    print("=" * 60)

    summary = trainer.train(resume=resume)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"  Best weights : {summary['best_weights']}")
    print(f"  Elapsed      : {summary['elapsed_s']:.0f} s  ({summary['elapsed_s']/3600:.2f} h)")
    print(f"  mAP@0.5      : {summary.get('map50', 'N/A')}")
    print(f"  mAP@0.5:0.95 : {summary.get('map50_95', 'N/A')}")
    print(f"  Precision    : {summary.get('precision', 'N/A')}")
    print(f"  Recall       : {summary.get('recall', 'N/A')}")
    print(f"  F1           : {summary.get('f1', 'N/A')}")

    # Copy best.pt to weights/ root for easy access
    import shutil
    best = Path(summary["best_weights"])
    dest = ROOT / "weights" / f"{TRAIN_ARGS['name']}_best.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    print(f"\n  Copied best weights → {dest}")
    print("\nNext: update config/default.yaml → detector.weights_path to this path.")

    # Evaluate on test split
    print("\nRunning test-split evaluation...")
    test_metrics = trainer.evaluate(split="test")
    print(f"  Test mAP@0.5      : {test_metrics.get('map50', 'N/A')}")
    print(f"  Test mAP@0.5:0.95 : {test_metrics.get('map50_95', 'N/A')}")
    print(f"  Test Precision    : {test_metrics.get('precision', 'N/A')}")
    print(f"  Test Recall       : {test_metrics.get('recall', 'N/A')}")
    print(f"  Test F1           : {test_metrics.get('f1', 'N/A')}")


def main() -> None:
    import argparse
    import os
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", metavar="CHECKPOINT", help="Resume an interrupted run from last.pt")
    args = parser.parse_args()
    print("=" * 60)
    print("pLitterStreet → YOLO11 Local Training Pipeline")
    print("=" * 60)

    # ── Step 1: verify raw data ───────────────────────────────────────────────
    print("\n[1/4] Checking prerequisites...")
    ann_train, img_dir = check_prerequisites()
    print("  Annotations found.")

    # ── Step 2: convert if data.yaml doesn't already exist ───────────────────
    data_yaml = PROCESSED / "data.yaml"
    if data_yaml.exists():
        print(f"\n[2/4] data.yaml already exists at {data_yaml}.")
        print("  Skipping conversion. Delete data/processed/ to force re-run.")
    else:
        print("\n[2/4] Converting COCO → YOLO format...")
        PROCESSED.mkdir(parents=True, exist_ok=True)
        convert_dataset(img_dir)

    # ── Step 3: verify converted files ───────────────────────────────────────
    print("\n[3/4] Verifying converted dataset...")
    verify_conversion()

    # ── Step 4: train ─────────────────────────────────────────────────────────
    print("\n[4/4] Starting training...")
    run_training(resume=args.resume)


if __name__ == "__main__":
    main()
