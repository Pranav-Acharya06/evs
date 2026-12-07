"""Auto-prelabel raw Bengaluru roadside photos using the trained YOLO11 model.

Speeds up manual annotation (Roboflow / Label Studio) by 3-5x: runs the
current best.pt model on unlabeled photos and generates YOLO-format .txt label
files + classes.txt so you only fix mislabeled boxes (e.g. paper -> plastic)
and add missing 'pile' boxes instead of drawing every box from scratch.

Usage:
  1. Put raw photos into: data/raw/custom_bengaluru/unlabeled/
  2. Run:
       python scripts/autolabel_custom.py
  3. Upload data/raw/custom_bengaluru/prelabeled/ (images + labels + classes.txt)
     to Roboflow or Label Studio, review & export YOLO train/val splits into
     data/raw/custom_bengaluru/{images,labels}/{train,val}/.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config  # noqa: E402
from src.dataset_prep import CANONICAL_CLASSES  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.video_processor import _IMAGE_EXTENSIONS  # noqa: E402

try:
    from PIL import Image
except ImportError as exc:
    raise ImportError("Pillow is required. Run: pip install Pillow") from exc


def xyxy_to_yolo(
    xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert pixel (x1, y1, x2, y2) to normalised (cx, cy, w, h)."""
    x1, y1, x2, y2 = xyxy
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = max(0.0, min(1.0, (x1 + bw / 2.0) / img_w))
    cy = max(0.0, min(1.0, (y1 + bh / 2.0) / img_h))
    nw = max(0.0, min(1.0, bw / img_w))
    nh = max(0.0, min(1.0, bh / img_h))
    return cx, cy, nw, nh


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-prelabel raw Bengaluru photos for faster Roboflow/Label Studio annotation."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "custom_bengaluru" / "unlabeled",
        help="Folder containing raw Bengaluru photos.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "custom_bengaluru" / "prelabeled",
        help="Destination folder for images + YOLO .txt pre-labels + classes.txt.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.20,
        help="Lower confidence threshold to capture more boxes for review (default: 0.20).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.input_dir.is_dir():
        print(
            f"Input folder does not exist: {args.input_dir}\n"
            "Create it and drop 100-200 Bengaluru roadside photos inside first."
        )
        return 1

    images = sorted(
        p for p in args.input_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not images:
        print(f"No images found in {args.input_dir}.")
        return 1

    cfg = load_config()

    class _PrelabelCfg:
        weights_path = cfg.detector.weights_path
        confidence_threshold = args.conf
        iou_threshold = cfg.detector.iou_threshold
        device = cfg.detector.device
        inference_size = cfg.video.inference_size

    detector = Detector(_PrelabelCfg(), garbage_only=False)

    out_imgs = args.output_dir / "images"
    out_lbls = args.output_dir / "labels"
    out_imgs.mkdir(parents=True, exist_ok=True)
    out_lbls.mkdir(parents=True, exist_ok=True)

    # Write classes.txt so Roboflow / Label Studio auto-maps IDs 0-8
    (args.output_dir / "classes.txt").write_text(
        "\n".join(CANONICAL_CLASSES) + "\n", encoding="utf-8"
    )

    total_boxes = 0
    for img_path in images:
        with Image.open(img_path) as im:
            w, h = im.size

        dets = detector.run(img_path)
        lines = []
        for det in dets:
            cx, cy, nw, nh = xyxy_to_yolo(det.bbox_xyxy, w, h)
            if nw > 0 and nh > 0:
                lines.append(f"{det.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        shutil.copy2(img_path, out_imgs / img_path.name)
        (out_lbls / f"{img_path.stem}.txt").write_text(
            "\n".join(lines), encoding="utf-8"
        )
        total_boxes += len(lines)

    print(
        f"Pre-labeled {len(images)} images with {total_boxes} boxes -> {args.output_dir}\n"
        "Next: upload 'images/', 'labels/', and 'classes.txt' to Roboflow to review & fix boxes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
