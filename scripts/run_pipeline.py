"""
run_pipeline.py
===============
CLI script: End-to-end GDI pipeline.

Supports three input modes:
  1. Single image   --input path/to/image.jpg
  2. Image folder   --input path/to/folder/ [--segment-length 100]
  3. Video file     --input path/to/video.mp4 [--segment-length 100]

GPS log is optional:
  --gps path/to/gps_log.csv   (uses CSV mode)
  --gps path/to/track.gpx     (uses GPX mode)
  (without --gps: image-only mode, uses --segment-length)

Usage examples
--------------
  # Quick demo: single image
  python scripts/run_pipeline.py --input data/pilot/img001.jpg --length 100 --width 2

  # Folder of images with GPS
  python scripts/run_pipeline.py --input data/pilot/ --gps data/pilot/gps.csv

  # Video, no GPS
  python scripts/run_pipeline.py --input footage/route1.mp4 --length 100 --width 2

Outputs (written to output/ by default):
  output/segment_results.csv
  output/report.html
  output/gdi_map.html   (only if GPS is provided or coordinates supplied)
  output/worker_alerts.json / worker_alerts.html  (authority + volunteer dispatch demo)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# ── Make src importable from project root ────────────────────────────────────
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_pipeline",
        description="Roadside Garbage Density Index (GDI) end-to-end pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input", "-i", required=True, metavar="PATH",
        help="Image file, image directory, or video file.",
    )
    p.add_argument(
        "--gps", metavar="PATH",
        help="GPS log file (.csv or .gpx).  Omit for image-only mode.",
    )
    p.add_argument(
        "--length", "-l", type=float, default=None, metavar="METRES",
        help="Segment length in metres (image-only mode).  Default: from config.",
    )
    p.add_argument(
        "--width", "-w", type=float, default=None, metavar="METRES",
        help="Strip width in metres.  Default: from config.",
    )
    p.add_argument(
        "--config", "-c", metavar="PATH",
        help="Path to YAML config.  Default: config/default.yaml.",
    )
    p.add_argument(
        "--output-dir", "-o", default=None, metavar="DIR",
        help="Output directory.  Default: output/",
    )
    p.add_argument(
        "--no-map", action="store_true",
        help="Skip Folium map generation.",
    )
    p.add_argument(
        "--no-report", action="store_true",
        help="Skip HTML report generation.",
    )
    p.add_argument(
        "--max-frames", type=int, default=None, metavar="N",
        help="Maximum number of frames to process (for quick testing).",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return p


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


def _detect_input_type(path: Path) -> str:
    """Return 'image', 'image_dir', or 'video'."""
    if path.is_dir():
        return "image_dir"
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}:
        return "image"
    if suffix in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
        return "video"
    # Try opening as image
    return "image"


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    log = logging.getLogger("run_pipeline")

    # ── Load config ───────────────────────────────────────────────────────
    from src.config_loader import load_config
    cfg = load_config(args.config)
    log.info("Config loaded.")

    # ── Resolve paths ─────────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        log.error("Input path does not exist: %s", input_path.resolve())
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else _ROOT / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Override output paths to use output_dir
    csv_path    = output_dir / "segment_results.csv"
    report_path = output_dir / "report.html"
    map_path    = output_dir / "gdi_map.html"

    # Override geometry from CLI args if supplied
    segment_length_m = args.length or cfg.segments.default_length_m
    strip_width_m    = args.width  or cfg.gdi.strip_width_m

    input_type = _detect_input_type(input_path)
    log.info("Input type: %s  Path: %s", input_type, input_path)

    # ── Initialise pipeline modules ───────────────────────────────────────
    from src.video_processor import VideoProcessor
    from src.detector import Detector
    from src.item_counter import ItemCounter
    from src.gps_processor import GPSProcessor
    from src.gdi_calculator import calculate_segment_report
    from src.reporter import Reporter
    from src.map_generator import MapGenerator

    vp       = VideoProcessor(cfg.video)
    detector = Detector(cfg.detector)
    counter  = ItemCounter(cfg)
    gps_proc = GPSProcessor(cfg)
    reporter = Reporter(cfg)
    map_gen  = MapGenerator(cfg)

    t_start = time.time()

    # ── Step 1: Collect frame detections ─────────────────────────────────
    log.info("=== Step 1: Frame extraction + detection ===")
    frame_detections: dict[int, list] = {}

    if input_type == "image":
        sample = vp.load_single_image(input_path)
        dets = detector.run(sample.image)
        frame_detections[0] = dets
        log.info("Single image: %d detections", len(dets))

    elif input_type == "image_dir":
        for sample in vp.sample_image_dir(input_path, max_frames=args.max_frames):
            dets = detector.run(sample.image)
            frame_detections[sample.frame_index] = dets
            log.debug("Frame %d: %d detections", sample.frame_index, len(dets))
        log.info("Image dir: %d frames processed", len(frame_detections))

    else:  # video
        for sample in vp.sample_video(input_path, max_frames=args.max_frames):
            dets = detector.run(sample.image)
            frame_detections[sample.frame_index] = dets
            log.debug("Frame %d (t=%.1fs): %d detections",
                      sample.frame_index, sample.timestamp_s or 0, len(dets))
        log.info("Video: %d sampled frames processed", len(frame_detections))

    # ── Step 2: GPS / segments ────────────────────────────────────────────
    log.info("=== Step 2: Segment creation ===")

    if args.gps:
        gps_path = Path(args.gps)
        if not gps_path.exists():
            log.error("GPS file not found: %s", gps_path)
            return 1
        if gps_path.suffix.lower() == ".gpx":
            segments = gps_proc.from_gpx(gps_path, segment_length_m=segment_length_m)
        else:
            segments = gps_proc.from_csv(gps_path, segment_length_m=segment_length_m)
        log.info("GPS mode: %d segments", len(segments))
    else:
        n_segments = max(1, len(frame_detections))
        if input_type == "image":
            n_segments = 1
        elif input_type == "video":
            n_segments = 1
        segments = gps_proc.make_manual_segments(
            n_segments,
            length_m=segment_length_m,
            prefix="seg",
        )
        log.info("Image-only mode: %d manual segments (%.1f m each)", n_segments, segment_length_m)

    # ── Step 3: Count items per segment ──────────────────────────────────
    log.info("=== Step 3: Item counting ===")

    if input_type == "image":
        all_dets = frame_detections.get(0, [])
        segment_counts = [counter.count_image(all_dets, segment_id=segments[0].segment_id)]
    else:
        total_frames = max(frame_detections.keys()) + 1 if frame_detections else 1
        fps = 1.0  # default for image dirs; overridden for video below

        if args.gps and segments:
            frame_seg_map = gps_proc.frame_to_segment_map(
                segments, total_frames, fps
            )
            segment_counts = counter.count_segments(
                frame_detections, frame_to_segment=frame_seg_map
            )
        else:
            # Fixed-window mode: one window per segment
            frames_per_seg = max(1, total_frames // len(segments))
            if input_type == "video":
                segment_counts = counter.count_tracked_segments(
                    frame_detections, segment_length_frames=frames_per_seg
                )
            else:
                segment_counts = counter.count_segments(
                    frame_detections, segment_length_frames=frames_per_seg
                )

    log.info("Counted %d segment(s)", len(segment_counts))

    # ── Step 4: Compute GDI for each segment ─────────────────────────────
    log.info("=== Step 4: GDI calculation ===")

    # Build a segment_id → Segment lookup
    seg_lookup = {s.segment_id: s for s in segments}
    segment_reports = []

    for sc in segment_counts:
        seg = seg_lookup.get(sc.segment_id)
        seg_len = seg.length_m if seg else segment_length_m

        report = calculate_segment_report(
            segment_id=sc.segment_id,
            individual_item_count=sc.individual_item_count,
            pile_count=sc.pile_count,
            trash_bin_count=1 if sc.trash_bin_present else 0,
            segment_length_m=seg_len,
            strip_width_m=strip_width_m,
            normalization_factor=cfg.gdi.normalization_factor,
            item_counts=sc.class_breakdown,
        )
        segment_reports.append(report)
        log.info(
            "  %s: N=%d GDI=%.2f Grade=%s",
            report.segment_id, report.individual_item_count,
            report.gdi, report.grade,
        )

    # ── Step 5: Output ────────────────────────────────────────────────────
    log.info("=== Step 5: Saving outputs ===")

    csv_out = reporter.save_csv(segment_reports, output_path=csv_path)
    log.info("CSV saved: %s", csv_out)

    if not args.no_report:
        html_out = reporter.save_html(segment_reports, output_path=report_path)
        log.info("HTML report saved: %s", html_out)

    # ── Step 6: Worker alerts (Phase 7 demo) ─────────────────────────────
    log.info("=== Step 6: Worker dispatch alerts ===")
    from src.alert_engine import (
        evaluate_worker_alerts,
        load_civic_config,
        save_worker_alerts,
    )

    civic = load_civic_config(_ROOT / "config" / "civic.yaml")
    worker_alerts = evaluate_worker_alerts(
        segment_reports, seg_lookup, civic=civic
    )
    alerts_json, alerts_html = save_worker_alerts(
        worker_alerts,
        civic,
        output_dir=output_dir,
    )
    log.info("Worker alerts JSON: %s", alerts_json)
    log.info("Worker alerts HTML: %s", alerts_html)

    if not args.no_map:
        try:
            map_out = map_gen.generate(
                segments,
                segment_reports,
                output_path=map_path,
                worker_alerts=worker_alerts,
            )
            log.info("Map saved: %s", map_out)
        except ImportError as e:
            log.warning("Map skipped (folium not installed): %s", e)

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    total_n = sum(r.individual_item_count for r in segment_reports)
    avg_gdi = sum(r.gdi for r in segment_reports) / len(segment_reports) if segment_reports else 0

    print("\n" + "=" * 60)
    print("  GDI PIPELINE — RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Segments processed : {len(segment_reports)}")
    print(f"  Total items (N)    : {total_n}")
    print(f"  Average GDI        : {avg_gdi:.2f}")
    print()
    for r in segment_reports:
        print(f"  [{r.segment_id}]  N={r.individual_item_count}  "
              f"GDI={r.gdi:.2f}  Grade={r.grade}")
    print()
    print(f"  Time elapsed       : {elapsed:.1f}s")
    print(f"  CSV output         : {csv_out}")
    if not args.no_report:
        print(f"  HTML report        : {html_out}")
    print(f"  Worker alerts      : {alerts_json}")
    print(f"  Dispatch board     : {alerts_html}")
    if worker_alerts:
        print()
        print("  🚨 WORKER NOTIFICATIONS (demo — not sent externally)")
        for a in worker_alerts:
            print(f"    [{a.channel}] {a.recipient_label}: {a.message}")
    else:
        print()
        print("  ✅ No worker alerts — all segments below civic thresholds.")
    print("=" * 60)
    print("  ⚠️  Grades are PROVISIONAL — not validated for Indian roads.")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
