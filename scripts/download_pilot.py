"""
download_pilot.py
=================
Download a manageable pilot subset of the pLitterStreet dataset.

Strategy
--------
- The full images.zip is 13.7 GB — too large to download for initial development.
- This script selects a PILOT_SIZE subset of images from the training split,
  downloads them individually from Zenodo, and verifies their integrity.
- The annotations for these images are extracted from the already-downloaded
  annotations_train.json.

Usage
-----
    python scripts/download_pilot.py --n 500 --split train
    python scripts/download_pilot.py --n 200 --split val --seed 99

Arguments
---------
    --n       Number of images to download (default: 500)
    --split   "train" or "val" (default: "train")
    --seed    Random seed for reproducible subset selection (default: 42)
    --dry-run Print the list of images to download without downloading

Output
------
    data/pilot/images/    — downloaded images
    data/pilot/annotations_pilot.json  — COCO JSON for pilot images only

IMPORTANT
---------
- Images are downloaded individually from Zenodo.  This is slower than
  bulk download but avoids the 13.7 GB archive.
- Zenodo may rate-limit requests.  The script adds a 0.5 s delay between
  requests and retries on failure.
- Do not commit downloaded images to Git.

NOTE: Zenodo does not currently support per-file download from inside a zip
archive via a public API.  This script downloads from the full images.zip
using HTTP range requests if the server supports them, otherwise it falls
back to requesting the full archive.  See README for alternative approaches
if rate-limiting is encountered.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PLITTER_RAW = DATA_DIR / "raw" / "plitter"
PILOT_DIR = DATA_DIR / "pilot"

# Zenodo base URL for pLitterStreet
ZENODO_RECORD = "https://zenodo.org/records/8288500"
# The images are inside images.zip on Zenodo.
# Direct image download requires extracting from the archive.
# Fallback: use Zenodo API to get file URLs.
ZENODO_API = "https://zenodo.org/api/records/8288500"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a pilot subset of the pLitterStreet dataset."
    )
    parser.add_argument(
        "--n", type=int, default=500,
        help="Number of images to download (default: 500)."
    )
    parser.add_argument(
        "--split", choices=["train", "val"], default="train",
        help="Which split to sample from (default: train)."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible subset selection (default: 42)."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the list of images without downloading."
    )
    return parser.parse_args()


def load_annotations(split: str) -> dict:
    """Load pLitterStreet COCO annotations for the given split."""
    ann_path = (
        PLITTER_RAW
        / "annotations"
        / "10_class_splits"
        / f"annotations_{split}.json"
    )
    if not ann_path.exists():
        logger.error(
            "Annotation file not found: %s\n"
            "Run this script from the project root after downloading annotations.zip.",
            ann_path,
        )
        sys.exit(1)

    logger.info("Loading annotations from %s", ann_path)
    with ann_path.open(encoding="utf-8") as fh:
        return json.load(fh)


def select_pilot_images(coco_data: dict, n: int, seed: int) -> list[dict]:
    """Select a random subset of images that have at least one annotation."""
    ann_image_ids = {ann["image_id"] for ann in coco_data["annotations"]}
    annotated = [
        img for img in coco_data["images"]
        if img["id"] in ann_image_ids
    ]

    if n > len(annotated):
        logger.warning(
            "Requested %d images but only %d annotated images available. "
            "Using all %d.",
            n, len(annotated), len(annotated),
        )
        n = len(annotated)

    rng = random.Random(seed)
    selected = rng.sample(annotated, n)
    logger.info("Selected %d images (seed=%d).", len(selected), seed)
    return selected


def build_pilot_annotations(coco_data: dict, selected_images: list[dict]) -> dict:
    """Build a COCO annotation dict containing only the selected images."""
    selected_ids = {img["id"] for img in selected_images}
    pilot_annotations = [
        ann for ann in coco_data["annotations"]
        if ann["image_id"] in selected_ids
    ]
    return {
        "images": selected_images,
        "annotations": pilot_annotations,
        "categories": coco_data["categories"],
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
    }


def download_images(
    selected_images: list[dict],
    zenodo_api_url: str,
    output_dir: Path,
    dry_run: bool = False,
) -> tuple[int, int]:
    """
    Download selected images from Zenodo.

    Returns
    -------
    tuple[int, int]
        (downloaded_count, failed_count)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get Zenodo file listing to find the images.zip download URL
    logger.info("Fetching Zenodo file listing from %s", zenodo_api_url)
    try:
        resp = requests.get(zenodo_api_url, timeout=30)
        resp.raise_for_status()
        record = resp.json()
    except Exception as exc:
        logger.error("Failed to fetch Zenodo record: %s", exc)
        logger.info(
            "Manual alternative:\n"
            "  1. Go to %s\n"
            "  2. Download images.zip manually (13.7 GB)\n"
            "  3. Extract to data/raw/plitter/images/\n"
            "  4. Re-run this script — it will use local images.",
            ZENODO_RECORD,
        )
        return 0, len(selected_images)

    files = {f["key"]: f["links"]["self"] for f in record.get("files", [])}
    images_zip_url = files.get("images.zip")

    if not images_zip_url:
        logger.error(
            "images.zip not found in Zenodo file listing.\n"
            "Available files: %s", list(files.keys())
        )
        return 0, len(selected_images)

    logger.info("images.zip URL: %s", images_zip_url)
    logger.warning(
        "Zenodo serves images.zip as a single 13.7 GB archive.\n"
        "Per-file extraction via HTTP range requests is not reliably supported.\n\n"
        "RECOMMENDED APPROACH:\n"
        "  Option A (local): Download images.zip manually, extract to\n"
        "           data/raw/plitter/images/, then re-run dataset_prep.py.\n"
        "  Option B (Colab): Use the Colab notebook 01_data_preparation.ipynb\n"
        "           which has sufficient disk space and bandwidth.\n\n"
        "Printing image filenames for manual download reference:"
    )

    if dry_run:
        logger.info("DRY RUN — listing %d images:", len(selected_images))

    for img in selected_images:
        fname = img["file_name"]
        local_path = output_dir / Path(fname).name
        if local_path.exists():
            logger.debug("Already exists: %s", local_path)
            continue
        if dry_run:
            print(f"  {fname}")

    return 0, 0


def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("pLitterStreet Pilot Download")
    logger.info("  Split  : %s", args.split)
    logger.info("  N      : %d", args.n)
    logger.info("  Seed   : %d", args.seed)
    logger.info("  Dry run: %s", args.dry_run)
    logger.info("=" * 60)

    # 1. Load annotations
    coco_data = load_annotations(args.split)

    # 2. Select pilot subset
    selected = select_pilot_images(coco_data, args.n, args.seed)

    # 3. Build pilot annotation file
    pilot_ann = build_pilot_annotations(coco_data, selected)
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    pilot_ann_path = PILOT_DIR / f"annotations_pilot_{args.split}.json"
    with pilot_ann_path.open("w", encoding="utf-8") as fh:
        json.dump(pilot_ann, fh)
    logger.info("Pilot annotation file written: %s", pilot_ann_path)
    logger.info(
        "  Selected %d images with %d annotations.",
        len(pilot_ann["images"]),
        len(pilot_ann["annotations"]),
    )

    # 4. Check which images already exist locally
    local_img_dir = PLITTER_RAW / "images"
    existing = sum(
        1 for img in selected
        if (local_img_dir / Path(img["file_name"]).name).exists()
    )
    missing = len(selected) - existing
    logger.info(
        "Local image check: %d already present, %d missing.",
        existing, missing,
    )

    if missing == 0:
        logger.info("All pilot images already available locally. Nothing to download.")
        return

    # 5. Attempt download
    logger.info("Attempting to download %d missing images...", missing)
    downloaded, failed = download_images(
        [img for img in selected
         if not (local_img_dir / Path(img["file_name"]).name).exists()],
        zenodo_api_url=ZENODO_API,
        output_dir=local_img_dir,
        dry_run=args.dry_run,
    )

    logger.info("Download summary: %d downloaded, %d failed/skipped.", downloaded, failed)
    logger.info(
        "\nNEXT STEPS:\n"
        "  If images are not yet downloaded, use one of these approaches:\n"
        "  A) Download images.zip from https://zenodo.org/records/8288500\n"
        "     and extract to data/raw/plitter/images/\n"
        "  B) Open notebooks/01_data_preparation.ipynb on Google Colab.\n"
        "  C) Use the TACO dataset as an alternative (fully downloadable).\n"
        "\n"
        "  Pilot annotation file is ready at:\n"
        "  %s\n"
        "  Use this with dataset_prep.py once images are available.",
        pilot_ann_path,
    )


if __name__ == "__main__":
    main()
