"""Select a balanced pilot subset from a COCO annotation JSON.

This is the Phase 1 helper for pLitterStreet and similar datasets. It:
- loads a COCO JSON annotation file
- prefers annotated images with important waste classes
- writes a compact pilot subset JSON and image-id list

Example:
    python scripts/select_pilot_subset.py \
      --annotation data/raw/plitter/annotations/10_class_splits/annotations_train.json \
      --output-dir data/pilot \
      --n 500 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_prep import build_pilot_coco_subset, inspect_coco_classes, load_coco_annotations, print_class_report, select_pilot_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select a balanced pilot subset from a COCO annotation file.")
    parser.add_argument("--annotation", type=Path, required=True, help="Path to the source COCO JSON file.")
    parser.add_argument("--n", type=int, default=500, help="Number of pilot images to keep.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic ordering.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/pilot"), help="Directory to write the pilot subset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_data = load_coco_annotations(args.annotation)
    report = inspect_coco_classes(coco_data)
    print_class_report(report, dataset_name="Source dataset")

    selected_ids = select_pilot_images(coco_data, n=args.n, seed=args.seed)
    pilot = build_pilot_coco_subset(coco_data, selected_ids)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    subset_path = args.output_dir / f"annotations_pilot_{args.n}.json"
    ids_path = args.output_dir / f"pilot_image_ids_{args.n}.json"

    subset_path.write_text(json.dumps(pilot, indent=2), encoding="utf-8")
    ids_path.write_text(json.dumps({"image_ids": selected_ids}, indent=2), encoding="utf-8")

    print(f"\nSelected {len(selected_ids)} pilot images.")
    print(f"Pilot annotation subset written to: {subset_path}")
    print(f"Pilot image ids written to: {ids_path}")


if __name__ == "__main__":
    main()
