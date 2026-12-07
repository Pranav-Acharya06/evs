"""Prepare a merged multi-source YOLO dataset in data/processed/.

Downloads and converts:
  1. keremberke/garbage-object-detection (Hugging Face / Roboflow, CC BY 4.0)
     — 10,464 bounding-box images across plastic, paper, cardboard, glass,
       metal, and biodegradable (wet/organic).
  2. pLitterStreet (optional / auto-merged when images are present locally)
     — adds street-level perspective, pile, trash_bin, plastic bag, sachet.
  3. Custom Bengaluru YOLO labels (optional / auto-merged when present in
     data/raw/custom_bengaluru/images + labels).

Outputs:
  data/processed/images/{train,val,test}/
  data/processed/labels/{train,val,test}/
  data/processed/data.yaml
  data/processed/dataset_summary.json

Usage:
  python scripts/prepare_merged_dataset.py
  python scripts/prepare_merged_dataset.py --max-per-split 50   # quick smoke test
  python scripts/prepare_merged_dataset.py --skip-download      # convert existing raw zips
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, Optional

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_prep import (  # noqa: E402
    CANONICAL_CLASSES,
    build_coco_to_canonical_map,
    convert_coco_to_yolo,
    filter_clean_coco_subset,
    generate_data_yaml,
    load_class_map,
    load_coco_annotations,
    merge_yolo_dataset,
    split_coco_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("prepare_merged_dataset")

HF_BASE_URL = (
    "https://huggingface.co/datasets/keremberke/garbage-object-detection/resolve/main/data"
)
HF_SPLITS: dict[str, str] = {
    "train": "train.zip",
    "val": "valid.zip",
    "test": "test.zip",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_file(url: str, dest: Path) -> Path:
    """Stream-download a file with progress bar if not already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Using cached archive: %s", dest)
        return dest

    logger.info("Downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        tmp_dest = dest.with_suffix(".part")
        with tmp_dest.open("wb") as fh, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
                    bar.update(len(chunk))
        tmp_dest.replace(dest)
    return dest


def extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract a zip archive if its annotation JSON is not yet extracted."""
    existing = list(extract_dir.rglob("_annotations.coco.json"))
    if existing:
        logger.info("Already extracted: %s", extract_dir)
        return extract_dir

    extract_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s -> %s", zip_path.name, extract_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def prepare_keremberke(
    raw_dir: Path,
    output_dir: Path,
    class_map_cfg: dict,
    *,
    skip_download: bool = False,
    max_per_split: Optional[int] = None,
) -> Dict[str, dict]:
    """Download, extract, and convert keremberke/garbage-object-detection."""
    stats_by_split: Dict[str, dict] = {}
    archives_dir = raw_dir / "archives"
    extracted_root = raw_dir / "extracted"

    for split_name, zip_name in HF_SPLITS.items():
        zip_path = archives_dir / zip_name
        split_extract_dir = extracted_root / split_name

        if not skip_download:
            download_file(f"{HF_BASE_URL}/{zip_name}", zip_path)
        elif not zip_path.exists() and not split_extract_dir.exists():
            raise FileNotFoundError(
                f"Archive missing with --skip-download: {zip_path}"
            )

        if zip_path.exists():
            extract_zip(zip_path, split_extract_dir)

        ann_files = list(split_extract_dir.rglob("_annotations.coco.json"))
        if not ann_files:
            raise FileNotFoundError(
                f"Could not find _annotations.coco.json inside {split_extract_dir}"
            )

        ann_path = ann_files[0]
        coco_data = load_coco_annotations(ann_path)
        mapping = build_coco_to_canonical_map(
            coco_data, "keremberke_garbage", class_map_cfg
        )
        stats_by_split[split_name] = convert_coco_to_yolo(
            coco_data,
            image_source_dir=ann_path.parent,
            output_dir=output_dir,
            category_id_to_canonical=mapping,
            split=split_name,
            max_images=max_per_split,
            filename_prefix="kb_",
        )

    return stats_by_split


def prepare_taco_hf(
    taco_dir: Path,
    output_dir: Path,
    class_map_cfg: dict,
    *,
    skip_download: bool = False,
    max_per_split: Optional[int] = None,
) -> Dict[str, dict]:
    """Download & convert RandyHuynh5815/TACO-Waste-Recognition (1,500 outdoor imgs)."""
    if not skip_download:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for --include-taco. Run: pip install huggingface_hub"
            ) from exc

        logger.info("Fetching TACO dataset from Hugging Face (1,500 outdoor litter imgs)...")
        snapshot_download(
            repo_id="RandyHuynh5815/TACO-Waste-Recognition",
            repo_type="dataset",
            local_dir=str(taco_dir),
        )

    ann_path = taco_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"TACO annotations.json not found in {taco_dir}")

    coco_data = load_coco_annotations(ann_path)
    mapping = build_coco_to_canonical_map(coco_data, "taco", class_map_cfg)
    splits = split_coco_dataset(coco_data, train_ratio=0.8, val_ratio=0.1, seed=42)

    stats_by_split: Dict[str, dict] = {}
    for split_name, split_coco in splits.items():
        stats_by_split[split_name] = convert_coco_to_yolo(
            split_coco,
            image_source_dir=taco_dir,
            output_dir=output_dir,
            category_id_to_canonical=mapping,
            split=split_name,
            max_images=max_per_split,
            filename_prefix="taco_",
        )
    return stats_by_split


def merge_roboflow_exports(
    roboflow_dir: Path,
    output_dir: Path,
    class_map_cfg: dict,
) -> Dict[str, dict]:
    """Auto-merge any Roboflow YOLO zips or folders placed under data/raw/roboflow/."""
    if not roboflow_dir.exists():
        return {}

    synonyms = class_map_cfg.get("roboflow_synonyms", {})
    extracted_root = roboflow_dir / "_extracted"
    for zf_path in sorted(roboflow_dir.glob("*.zip")):
        target = extracted_root / zf_path.stem
        if not (target / "data.yaml").exists():
            target.mkdir(parents=True, exist_ok=True)
            logger.info("Extracting Roboflow zip: %s", zf_path.name)
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(target)

    merged: Dict[str, dict] = {}
    candidate_dirs = [p.parent for p in roboflow_dir.rglob("data.yaml")]
    for idx, ds_dir in enumerate(sorted(set(candidate_dirs))):
        prefix = f"rf{idx}_{ds_dir.name[:12]}_"
        counts = merge_yolo_dataset(
            ds_dir, output_dir, synonyms, prefix=prefix
        )
        if counts:
            merged[ds_dir.name] = counts
            logger.info("Merged Roboflow export '%s': %s", ds_dir.name, counts)
    return merged


def merge_plitterstreet(
    plitter_dir: Path,
    output_dir: Path,
    class_map_cfg: dict,
    *,
    max_per_split: Optional[int] = None,
    clean_only: bool = True,
) -> Dict[str, dict]:
    """Convert any available pLitterStreet images into the merged YOLO folder."""
    images_dir = plitter_dir / "images"
    splits_dir = plitter_dir / "annotations" / "10_class_splits"
    if not images_dir.exists() or not any(images_dir.iterdir()):
        logger.info("No pLitterStreet images found in %s — skipping.", images_dir)
        return {}

    target_classes = {"plastic bag", "bottle", "sachet", "pile", "trash bin", "cup", "straw"}
    stats_by_split: Dict[str, dict] = {}
    for split_name, ann_file in {
        "train": splits_dir / "annotations_train.json",
        "val": splits_dir / "annotations_val.json",
        "test": splits_dir / "annotations_test.json",
    }.items():
        if not ann_file.exists():
            continue
        coco_data = load_coco_annotations(ann_file)
        if clean_only:
            coco_data = filter_clean_coco_subset(
                coco_data,
                include_classes=target_classes,
                exclude_classes={"litter"},
                max_images=max_per_split,
            )
            logger.info(
                "pLitterStreet [%s] clean filter kept %d images.",
                split_name,
                len(coco_data["images"]),
            )
        mapping = build_coco_to_canonical_map(
            coco_data, "plitterstreet", class_map_cfg
        )
        stats_by_split[split_name] = convert_coco_to_yolo(
            coco_data,
            image_source_dir=images_dir,
            output_dir=output_dir,
            category_id_to_canonical=mapping,
            split=split_name,
            max_images=max_per_split,
            filename_prefix="pl_",
        )

    return stats_by_split


def prepare_taco_hf(
    taco_dir: Path,
    output_dir: Path,
    class_map_cfg: dict,
    *,
    skip_download: bool = False,
    max_per_split: Optional[int] = None,
) -> Dict[str, dict]:
    """Download & convert RandyHuynh5815/TACO-Waste-Recognition (1,500 outdoor imgs)."""
    if not skip_download:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for --include-taco. Run: pip install huggingface_hub"
            ) from exc

        logger.info("Fetching TACO dataset from Hugging Face (1,500 outdoor litter imgs)...")
        snapshot_download(
            repo_id="RandyHuynh5815/TACO-Waste-Recognition",
            repo_type="dataset",
            local_dir=str(taco_dir),
        )

    ann_path = taco_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"TACO annotations.json not found in {taco_dir}")

    coco_data = load_coco_annotations(ann_path)
    mapping = build_coco_to_canonical_map(coco_data, "taco", class_map_cfg)
    splits = split_coco_dataset(coco_data, train_ratio=0.8, val_ratio=0.1, seed=42)

    stats_by_split: Dict[str, dict] = {}
    for split_name, split_coco in splits.items():
        stats_by_split[split_name] = convert_coco_to_yolo(
            split_coco,
            image_source_dir=taco_dir,
            output_dir=output_dir,
            category_id_to_canonical=mapping,
            split=split_name,
            max_images=max_per_split,
            filename_prefix="taco_",
        )
    return stats_by_split


def merge_roboflow_exports(
    roboflow_dir: Path,
    output_dir: Path,
    class_map_cfg: dict,
) -> Dict[str, dict]:
    """Auto-merge any Roboflow YOLO zips or folders placed under data/raw/roboflow/."""
    if not roboflow_dir.exists():
        return {}

    synonyms = class_map_cfg.get("roboflow_synonyms", {})
    extracted_root = roboflow_dir / "_extracted"
    for zf_path in sorted(roboflow_dir.glob("*.zip")):
        target = extracted_root / zf_path.stem
        if not (target / "data.yaml").exists():
            target.mkdir(parents=True, exist_ok=True)
            logger.info("Extracting Roboflow zip: %s", zf_path.name)
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(target)

    merged: Dict[str, dict] = {}
    candidate_dirs = [p.parent for p in roboflow_dir.rglob("data.yaml")]
    for idx, ds_dir in enumerate(sorted(set(candidate_dirs))):
        prefix = f"rf{idx}_{ds_dir.name[:12]}_"
        counts = merge_yolo_dataset(
            ds_dir, output_dir, synonyms, prefix=prefix
        )
        if counts:
            merged[ds_dir.name] = counts
            logger.info("Merged Roboflow export '%s': %s", ds_dir.name, counts)
    return merged


def merge_custom_yolo(
    custom_dir: Path,
    output_dir: Path,
    *,
    prefix: str = "blr_",
) -> Dict[str, int]:
    """Merge pre-annotated YOLO images/labels (e.g. Custom Bengaluru) if present."""
    counts: Dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        src_img_dir = custom_dir / "images" / split_name
        src_lbl_dir = custom_dir / "labels" / split_name
        if not src_img_dir.exists():
            continue

        dst_img_dir = output_dir / "images" / split_name
        dst_lbl_dir = output_dir / "labels" / split_name
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            out_stem = f"{prefix}{img_path.stem}"
            shutil.copy2(img_path, dst_img_dir / f"{out_stem}{img_path.suffix}")
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            lbl_text = lbl_path.read_text(encoding="utf-8") if lbl_path.exists() else ""
            (dst_lbl_dir / f"{out_stem}.txt").write_text(lbl_text, encoding="utf-8")
            copied += 1

        if copied:
            counts[split_name] = copied
            logger.info("Merged %d custom images into %s.", copied, split_name)
    return counts


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare merged YOLO dataset in data/processed/."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed",
        help="Destination YOLO dataset directory (default: data/processed).",
    )
    parser.add_argument(
        "--raw-keremberke",
        type=Path,
        default=ROOT / "data" / "raw" / "keremberke_garbage",
        help="Directory to cache keremberke archives and extracted splits.",
    )
    parser.add_argument(
        "--plitter-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "plitter",
        help="pLitterStreet raw directory (optional, merged if images exist).",
    )
    parser.add_argument(
        "--custom-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "custom_bengaluru",
        help="Custom Bengaluru YOLO directory (optional, merged if populated).",
    )
    parser.add_argument(
        "--max-per-split",
        type=int,
        default=None,
        help="Optional max images per split per dataset (for smoke testing).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use already-downloaded archives instead of fetching from Hugging Face.",
    )
    parser.add_argument(
        "--include-taco",
        action="store_true",
        help="Also download & merge TACO outdoor litter dataset (1,500 imgs) from Hugging Face.",
    )
    parser.add_argument(
        "--taco-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "taco_hf",
        help="Directory to cache TACO Hugging Face download.",
    )
    parser.add_argument(
        "--roboflow-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "roboflow",
        help="Directory containing Roboflow YOLO .zip exports or extracted folders.",
    )
    parser.add_argument(
        "--max-keremberke-per-split",
        type=int,
        default=None,
        help="Optional cap per split on keremberke (useful for balanced fine-tuning).",
    )
    parser.add_argument(
        "--plitter-include-generic",
        action="store_true",
        help="Include generic 'litter' (73.9%%) images from pLitterStreet instead of clean subset.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing images/ and labels/ in --output-dir before converting.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir: Path = args.output_dir

    if args.clean and output_dir.exists():
        for sub in ("images", "labels"):
            target = output_dir / sub
            if target.exists():
                shutil.rmtree(target)

    output_dir.mkdir(parents=True, exist_ok=True)
    class_map_cfg = load_class_map(ROOT / "config" / "dataset_classes.yaml")

    kb_stats = prepare_keremberke(
        args.raw_keremberke,
        output_dir,
        class_map_cfg,
        skip_download=args.skip_download,
        max_per_split=args.max_keremberke_per_split or args.max_per_split,
    )
    taco_stats = (
        prepare_taco_hf(
            args.taco_dir,
            output_dir,
            class_map_cfg,
            skip_download=args.skip_download,
            max_per_split=args.max_per_split,
        )
        if args.include_taco
        else {}
    )
    rf_stats = merge_roboflow_exports(args.roboflow_dir, output_dir, class_map_cfg)
    pl_stats = merge_plitterstreet(
        args.plitter_dir,
        output_dir,
        class_map_cfg,
        max_per_split=args.max_per_split,
        clean_only=not args.plitter_include_generic,
    )
    custom_stats = merge_custom_yolo(args.custom_dir, output_dir)

    yaml_path = generate_data_yaml(
        output_dir,
        train_path="images/train",
        val_path="images/val",
        test_path="images/test" if (output_dir / "images" / "test").exists() else None,
        class_names=CANONICAL_CLASSES,
    )

    summary = {
        "canonical_classes": CANONICAL_CLASSES,
        "data_yaml": str(yaml_path),
        "keremberke_garbage": kb_stats,
        "taco": taco_stats,
        "roboflow": rf_stats,
        "plitterstreet": pl_stats,
        "custom_bengaluru": custom_stats,
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("  MERGED DATASET READY FOR YOLO11 TRAINING")
    print("=" * 60)
    print(f"  Classes ({len(CANONICAL_CLASSES)}): {CANONICAL_CLASSES}")
    print(f"  data.yaml      : {yaml_path}")
    print(f"  summary        : {summary_path}")
    for split_name in ("train", "val", "test"):
        img_dir = output_dir / "images" / split_name
        count = len(list(img_dir.iterdir())) if img_dir.exists() else 0
        print(f"  {split_name:<6} images  : {count:,}")
    print("=" * 60 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
