"""Small dependency-free IoU tracker for sampled video detections.

It is deliberately conservative: unmatched detections become new tracks and
tracks expire after ``max_age`` frames. This avoids changing image counting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / (area_a + area_b - inter) if area_a + area_b - inter else 0.0


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    last_frame: int


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 2):
        self.iou_threshold, self.max_age = iou_threshold, max_age
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    def update(self, detections: Iterable, frame_id: int) -> list[tuple[int, object]]:
        matched: set[int] = set(); result = []
        for det in detections:
            candidates = [(score, track) for track in self.tracks.values()
                          if track.class_name == det.class_name and track.track_id not in matched
                          and (score := _iou(track.bbox, det.bbox_xyxy)) >= self.iou_threshold]
            if candidates:
                _, track = max(candidates, key=lambda x: x[0]); matched.add(track.track_id)
                track.bbox, track.last_frame = det.bbox_xyxy, frame_id
            else:
                track = Track(self._next_id, det.class_name, det.bbox_xyxy, frame_id)
                self._next_id += 1; self.tracks[track.track_id] = track; matched.add(track.track_id)
            result.append((track.track_id, det))
        self.tracks = {tid: t for tid, t in self.tracks.items() if frame_id - t.last_frame <= self.max_age}
        return result
