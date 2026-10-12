"""Prepare a pLitterStreet pilot subset for Ultralytics YOLO training.

This script takes a COCO annotation JSON for the pilot subset, copies the
selected images into a YOLO-style directory structure, converts the COCO
boxes to YOLO labels, and writes a `data.yaml` file for training.

Example:
    python scripts/prepare_pilot_yolo.py \
      --annotation data/pilot/annotations_pilot_20.json \
      --images-dir data/raw/plitter/images \
      --output-dir data/pilot/yolo_pilot_20 \
      --split train

For Colab training, run:
    !python scripts/prepare_pilot_yolo.py \
        --annotation /content/evs/data/pilot/annotations_pilot_20.json \
        --images-dir /content/evs/data/raw/plitter/images \
        --output-dir /content/evs/data/pilot/yolo_pilot_20

    !yolo task=detect mode=train model=yolo11n.pt data=/content/evs/data/pilot/yolo_pilot_20/data.yaml \
        epochs=20 imgsz=640 batch=8 project=/content/evs/weights runs_dir=pilot_run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_prep import (
    CANONICAL_CLASSES,
    build_pilot_coco_subset,
    convert_coco_to_yolo,
    generate_data_yaml,
    load_coco_annotations,
    select_pilot_images,
)


def _build_mapping() -> dict[int, int]:
    """Use the verified pLitterStreet mapping from config/dataset_classes.yaml."""
    # This keeps training labels aligned with the native dataset taxonomy.
    return {
        1: 0,  # litter
        2: 1,  # pile
        3: 2,  # face_mask
        4: 3,  # trash_bin
        5: 4,  # plastic_bag
        6: 5,  # bottle
        7: 6,  # cup
        8: 7,  # rope
        9: 8,  # sachet
        10: 9,  # straw
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a pilot COCO subset into a YOLO dataset.")
    parser.add_argument("--annotation", type=Path, help="Path to a single COCO JSON file to process as the train split.")
    parser.add_argument("--train-annotation", type=Path, help="Path to the training COCO JSON file.")
    parser.add_argument("--val-annotation", type=Path, help="Path to the validation COCO JSON file.")
    parser.add_argument("--test-annotation", type=Path, help="Path to the test COCO JSON file.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing the original source images.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/pilot/yolo_pilot"), help="Directory to write YOLO files.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap when preparing a very small pilot subset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_annotation is None and args.annotation is not None:
        args.train_annotation = args.annotation
    if args.train_annotation is None:
        raise SystemExit("Provide either --annotation or --train-annotation.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    map_for_training = _build_mapping()

    split_stats = {}
    for split_name, ann_path in {
        "train": args.train_annotation,
        "val": args.val_annotation,
        "test": args.test_annotation,
    }.items():
        if ann_path is None:
            continue
        coco_data = load_coco_annotations(ann_path)
        stats = convert_coco_to_yolo(
            coco_data,
            image_source_dir=args.images_dir,
            output_dir=output_dir,
            category_id_to_canonical=map_for_training,
            split=split_name,
            max_images=args.max_images,
        )
        split_stats[split_name] = stats

    train_path = str((output_dir / "images" / "train").resolve())
    val_path = str((output_dir / "images" / "val").resolve())
    test_path = str((output_dir / "images" / "test").resolve())

    yaml_path = generate_data_yaml(
        output_dir,
        train_path=train_path if (output_dir / "images" / "train").exists() else "images/train",
        val_path=val_path if (output_dir / "images" / "val").exists() else "images/val",
        test_path=test_path if (output_dir / "images" / "test").exists() else None,
        class_names=CANONICAL_CLASSES,
    )

    summary_path = output_dir / "conversion_summary.json"
    summary_path.write_text(
        json.dumps({
            "train_annotation": str(args.train_annotation),
            "val_annotation": str(args.val_annotation) if args.val_annotation else None,
            "test_annotation": str(args.test_annotation) if args.test_annotation else None,
            "images_dir": str(args.images_dir),
            "stats": split_stats,
            "data_yaml": str(yaml_path),
        }, indent=2),
        encoding="utf-8",
    )

    print("\nYOLO conversion complete.")
    print(f"Data YAML: {yaml_path}")
    print(f"Summary: {summary_path}")
    for split_name, stats in split_stats.items():
        print(f"[{split_name}] {json.dumps(stats, sort_keys=True)}")


if __name__ == "__main__":
    main()
