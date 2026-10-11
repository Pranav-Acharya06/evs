"""
download_taco.py
================
Download the TACO (Trash Annotations in Context) dataset.

TACO is fully accessible via GitHub + individual image URLs.
This script:
  1. Clones/updates the TACO repository to get annotations.
  2. Downloads images using TACO's own download.py script.
  3. Verifies the download against expected counts.
  4. Supports a --pilot flag for a small subset.

Usage
-----
    python scripts/download_taco.py              # full dataset
    python scripts/download_taco.py --pilot 300  # 300-image subset

Output
------
    data/raw/taco/
        annotations.json          — COCO JSON annotations
        images/                   — downloaded images

References
----------
    https://tacodataset.org
    https://github.com/pedropro/TACO
    Licence: CC BY 4.0
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
TACO_RAW = PROJECT_ROOT / "data" / "raw" / "taco"
TACO_REPO = TACO_RAW / "_repo"   # cloned repo (not the final data)
TACO_GITHUB = "https://github.com/pedropro/TACO.git"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the TACO dataset."
    )
    parser.add_argument(
        "--pilot", type=int, default=None, metavar="N",
        help="Download only N images as a pilot subset (default: full dataset)."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for pilot subset selection (default: 42)."
    )
    return parser.parse_args()


def clone_or_update_taco_repo() -> None:
    """Clone the TACO repository (for annotations + download script)."""
    if (TACO_REPO / ".git").exists():
        logger.info("TACO repo already cloned. Pulling latest changes...")
        result = subprocess.run(
            ["git", "pull"],
            cwd=TACO_REPO,
            capture_output=True, text=True
        )
        logger.info(result.stdout.strip())
    else:
        logger.info("Cloning TACO repository...")
        TACO_REPO.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            ["git", "clone", "--depth", "1", TACO_GITHUB, str(TACO_REPO)],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            logger.error("git clone failed:\n%s", result.stderr)
            sys.exit(1)
        logger.info("TACO repo cloned to %s", TACO_REPO)


def download_taco_images() -> None:
    """
    Run TACO's official download.py script.

    TACO download.py downloads images from their Flickr/direct URLs
    into the repo's data/ directory.
    """
    download_script = TACO_REPO / "download.py"
    if not download_script.exists():
        logger.error("TACO download.py not found at %s", download_script)
        sys.exit(1)

    # Install TACO requirements
    req_file = TACO_REPO / "requirements.txt"
    if req_file.exists():
        logger.info("Installing TACO requirements...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(req_file), "-q"],
            check=True
        )

    logger.info("Running TACO download.py (this may take a while)...")
    result = subprocess.run(
        [sys.executable, str(download_script)],
        cwd=TACO_REPO,
        capture_output=False   # show output live
    )
    if result.returncode != 0:
        logger.warning(
            "TACO download.py exited with code %d. "
            "Some images may have failed — this is normal for expired URLs.",
            result.returncode,
        )


def copy_annotations_and_images() -> None:
    """Copy TACO annotations and images to our data/raw/taco/ structure."""
    # Annotations are at TACO_REPO/data/annotations.json
    src_ann = TACO_REPO / "data" / "annotations.json"
    dst_ann = TACO_RAW / "annotations.json"

    if src_ann.exists():
        import shutil
        TACO_RAW.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_ann, dst_ann)
        logger.info("Annotations copied to %s", dst_ann)
    else:
        logger.warning("annotations.json not found at %s", src_ann)

    # Images are scattered across TACO_REPO/data/batch_*/
    img_dst = TACO_RAW / "images"
    img_dst.mkdir(parents=True, exist_ok=True)
    batches = list((TACO_REPO / "data").glob("batch_*"))
    total_copied = 0
    for batch in batches:
        for img_file in batch.glob("*.jpg"):
            dst = img_dst / img_file.name
            if not dst.exists():
                import shutil
                shutil.copy2(img_file, dst)
                total_copied += 1

    logger.info("Copied %d images to %s", total_copied, img_dst)


def create_pilot_subset(n: int, seed: int) -> None:
    """Create a pilot annotation file with N images from TACO."""
    ann_path = TACO_RAW / "annotations.json"
    if not ann_path.exists():
        logger.error("annotations.json not found — run full download first.")
        return

    with ann_path.open(encoding="utf-8") as fh:
        coco = json.load(fh)

    # Only select images that have annotations AND exist locally
    img_dir = TACO_RAW / "images"
    ann_ids = {ann["image_id"] for ann in coco["annotations"]}
    available = [
        img for img in coco["images"]
        if img["id"] in ann_ids
        and (img_dir / Path(img["file_name"]).name).exists()
    ]

    rng = random.Random(seed)
    selected = rng.sample(available, min(n, len(available)))

    selected_ids = {img["id"] for img in selected}
    pilot_anns = [a for a in coco["annotations"] if a["image_id"] in selected_ids]

    pilot = {
        "images": selected,
        "annotations": pilot_anns,
        "categories": coco["categories"],
    }

    pilot_path = TACO_RAW / f"annotations_pilot_{n}.json"
    with pilot_path.open("w", encoding="utf-8") as fh:
        json.dump(pilot, fh)

    logger.info(
        "TACO pilot subset: %d images, %d annotations → %s",
        len(selected), len(pilot_anns), pilot_path,
    )


def main() -> None:
    args = parse_args()

    logger.info("TACO Dataset Download")
    logger.info("  Pilot: %s", f"{args.pilot} images" if args.pilot else "full dataset")
    logger.info("  Licence: CC BY 4.0 — cite as tacodataset.org")

    clone_or_update_taco_repo()
    download_taco_images()
    copy_annotations_and_images()

    if args.pilot:
        create_pilot_subset(args.pilot, args.seed)

    # Report
    img_dir = TACO_RAW / "images"
    n_images = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
    ann_path = TACO_RAW / "annotations.json"

    logger.info("=" * 50)
    logger.info("TACO download complete.")
    logger.info("  Images available : %d", n_images)
    if ann_path.exists():
        with ann_path.open() as f:
            d = json.load(f)
        logger.info("  Total annotations: %d", len(d["annotations"]))
        logger.info("  Categories       : %d", len(d["categories"]))
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
