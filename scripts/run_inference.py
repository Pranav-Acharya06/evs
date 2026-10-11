"""
run_inference.py
================
CLI script: run garbage detection on a single image or directory.

Usage
-----
    python scripts/run_inference.py --input path/to/image.jpg
    python scripts/run_inference.py --input path/to/images/ --output output/detections/
    python scripts/run_inference.py --input video.mp4 --segment-length 100 --strip-width 2

Requires:
    - ultralytics installed  (pip install ultralytics)
    - Weights at path specified in config or via --weights
    - CPU is sufficient; use --device cuda for GPU

Status: Phase 0 stub — detector.py not yet implemented.
        This script validates arguments and prints a usage summary.
        Full implementation in Phase 4.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config_loader import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run garbage detection and compute GDI for a road segment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to image file, image directory, or video file.",
    )
    parser.add_argument(
        "--output", "-o", default="output/detections",
        help="Output directory for annotated images and CSV results.",
    )
    parser.add_argument(
        "--weights", "-w", default=None,
        help="Path to model weights (.pt file). Overrides config.",
    )
    parser.add_argument(
        "--segment-length", "-l", type=float, default=None,
        help="Segment length in metres (overrides config default).",
    )
    parser.add_argument(
        "--strip-width", "-W", type=float, default=None,
        help="Strip width in metres (overrides config default).",
    )
    parser.add_argument(
        "--config", "-c", default=None,
        help="Path to config YAML file (default: config/default.yaml).",
    )
    parser.add_argument(
        "--device", "-d", default=None,
        help="Device: cpu | cuda | mps (overrides config).",
    )
    parser.add_argument(
        "--confidence", type=float, default=None,
        help="Detection confidence threshold (overrides config).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    config_path = args.config or (PROJECT_ROOT / "config" / "default.yaml")
    cfg = load_config(config_path)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input path does not exist: {input_path}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Override config values with CLI arguments
    weights = args.weights or cfg.detector.weights_path
    strip_width = args.strip_width or cfg.gdi.strip_width_m
    segment_length = args.segment_length or cfg.segments.default_length_m
    device = args.device or cfg.detector.device
    confidence = args.confidence or cfg.detector.confidence_threshold

    print("=" * 60)
    print("  Garbage Detection & GDI Pipeline")
    print("=" * 60)
    print(f"  Input          : {input_path}")
    print(f"  Output         : {output_path}")
    print(f"  Weights        : {weights}")
    print(f"  Strip width    : {strip_width} m")
    print(f"  Segment length : {segment_length} m")
    print(f"  Device         : {device}")
    print(f"  Confidence     : {confidence}")
    print()
    print("  STATUS: Detector module not yet implemented (Phase 4).")
    print("  Once detector.py is implemented, this script will run")
    print("  the full detection → counting → GDI pipeline.")
    print()

    # Preview GDI calculation with placeholder count
    from gdi_calculator import calculate_gdi
    example = calculate_gdi(
        segment_id="example_preview",
        item_count=0,
        segment_length_m=segment_length,
        strip_width_m=strip_width,
        normalization_factor=cfg.gdi.normalization_factor,
    )
    print(f"  GDI preview (0 items): {example.gdi:.2f} → {example.grade}")
    print("=" * 60)


if __name__ == "__main__":
    main()
