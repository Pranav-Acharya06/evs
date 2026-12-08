"""Run the fine-tuned checkpoint on supplied Bengaluru media for M4.2."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config
from src.detector import Detector
from src.gdi_calculator import calculate_segment_report
from src.item_counter import ItemCounter
from src.video_processor import VideoProcessor


def annotate(image, detections):
    result = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection.bbox_xyxy)
        cv2.rectangle(result, (x1, y1), (x2, y2), (40, 220, 80), 2)
        cv2.putText(result, f"{detection.class_name} {detection.confidence:.0%}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 220, 80), 1, cv2.LINE_AA)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--output", default="output/bengaluru_validation")
    parser.add_argument("--max-video-frames", type=int, default=12)
    args = parser.parse_args()

    output = Path(args.output)
    image_output, video_output = output / "images", output / "video_frames"
    image_output.mkdir(parents=True, exist_ok=True)
    video_output.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    detector = Detector(cfg.detector, garbage_only=False)
    counter = ItemCounter(cfg)
    records = []

    for image_path in map(Path, args.images):
        image = cv2.imread(str(image_path))
        if image is None:
            records.append({"source": str(image_path), "error": "could not decode"})
            continue
        detections = detector.run(image)
        count = counter.count_image(detections, segment_id=image_path.stem)
        report = calculate_segment_report(image_path.stem, count.individual_item_count, count.pile_count, int(count.trash_bin_present), 100.0, cfg.gdi.strip_width_m, cfg.gdi.normalization_factor, item_counts=count.class_breakdown)
        cv2.imwrite(str(image_output / f"{image_path.stem}_annotated.jpg"), annotate(image, detections))
        records.append({"source": str(image_path), "mode": "image", "detections": len(detections), "classes": count.class_breakdown, "items": count.individual_item_count, "piles": count.pile_count, "gdi": round(report.gdi, 2), "grade": report.grade, "cri": report.cri, "cri_band": report.cri_band})

    vp = VideoProcessor(cfg.video)
    frame_detections = {}
    for sample in vp.sample_video(args.video, max_frames=args.max_video_frames):
        frame_detections[sample.frame_index] = detector.run(sample.image)
        cv2.imwrite(str(video_output / f"frame_{sample.frame_index:06d}.jpg"), annotate(sample.image, frame_detections[sample.frame_index]))
    if frame_detections:
        window = max(frame_detections) + 1
        count = counter.count_tracked_segments(frame_detections, segment_length_frames=window)[0]
        report = calculate_segment_report("video_0", count.individual_item_count, count.pile_count, int(count.trash_bin_present), 100.0, cfg.gdi.strip_width_m, cfg.gdi.normalization_factor, item_counts=count.class_breakdown)
        records.append({"source": str(args.video), "mode": "video", "sampled_frames": len(frame_detections), "detections_per_frame": [len(v) for v in frame_detections.values()], "classes": count.class_breakdown, "unique_tracked_items": count.individual_item_count, "piles": count.pile_count, "gdi": round(report.gdi, 2), "grade": report.grade, "cri": report.cri, "cri_band": report.cri_band})

    (output / "validation_report.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (output / "validation_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["source", "mode", "detections", "sampled_frames", "items", "unique_tracked_items", "piles", "gdi", "grade", "cri", "cri_band"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
