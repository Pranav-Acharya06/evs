"""
item_counter.py
===============
Module 6 — Unique-item counting and segment aggregation.

Takes detection results per frame (or per image) and aggregates them into
per-segment item counts (N), which feed directly into the GDI formula.

Deduplication strategy (Phase 0 — documented limitation)
---------------------------------------------------------
Fixed-interval frame sampling is used.  The same physical item MAY appear
in multiple consecutive sampled frames, inflating N.  This limitation is
documented in docs/architecture.md.  Object tracking (SORT/ByteTrack) will
be added in Phase 4.

Usage
-----
    from src.item_counter import ItemCounter, SegmentCount
    from src.config_loader import load_config

    cfg = load_config()
    counter = ItemCounter(cfg)

    # Image-level count (no segments — full image = one segment)
    count = counter.count_image(detections)

    # Multi-frame segment aggregation
    frame_detections = {0: [...], 15: [...], 30: [...]}
    counts = counter.count_segments(frame_detections, segment_length_frames=60)

Design constraints
------------------
- No imports from modules 7–12.
- Pure-function helpers have no file I/O.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:
    from .tracking import IoUTracker
except ImportError:
    from tracking import IoUTracker

logger = logging.getLogger(__name__)

# Classes that are INFRASTRUCTURE (not litter) — excluded from N
_INFRASTRUCTURE_CLASSES: frozenset[str] = frozenset({"trash_bin"})


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SegmentCount:
    """Aggregated detection counts for a single road segment."""

    segment_id: str
    individual_item_count: int          # N — used in GDI formula
    pile_count: int                     # bulk piles (secondary metric)
    trash_bin_present: bool             # infrastructure flag
    frame_ids: List[int] = field(default_factory=list)  # frames that contributed
    class_breakdown: Dict[str, int] = field(default_factory=dict)  # class → count


# ---------------------------------------------------------------------------
# ItemCounter
# ---------------------------------------------------------------------------

class ItemCounter:
    """
    Aggregate detection results into per-segment item counts.

    Parameters
    ----------
    cfg : Config
        Full project config (uses segments and gdi sections).
    """

    # Classes treated as "pile" (secondary metric, NOT added to N)
    PILE_CLASSES: frozenset[str] = frozenset({
        "pile", "waste_pile", "garbage_pile", "heap",
    })

    def __init__(self, cfg) -> None:
        self._cfg = cfg

    # ------------------------------------------------------------------
    # Image-level counting (MVP entry point)
    # ------------------------------------------------------------------

    def count_image(
        self,
        detections: List,
        *,
        segment_id: str = "image_0",
    ) -> SegmentCount:
        """
        Count detections in a single image (no video, no segments).

        This is the primary entry point for the MVP pipeline where the
        input is a single photograph.

        Parameters
        ----------
        detections : List[Detection]
            Output from Detector.run().
        segment_id : str
            Identifier for this measurement, default "image_0".

        Returns
        -------
        SegmentCount
            N = number of individual litter items (excluding piles and bins).
        """
        individual: List = []
        piles: List = []
        has_bin = False
        class_breakdown: Dict[str, int] = defaultdict(int)

        for det in detections:
            name = det.class_name.lower()

            if name in _INFRASTRUCTURE_CLASSES or name == "trash_bin":
                has_bin = True
                continue

            if name in {c.lower() for c in self.PILE_CLASSES}:
                piles.append(det)
                continue

            individual.append(det)
            class_breakdown[det.class_name] += 1

        result = SegmentCount(
            segment_id=segment_id,
            individual_item_count=len(individual),
            pile_count=len(piles),
            trash_bin_present=has_bin,
            frame_ids=[0],
            class_breakdown=dict(class_breakdown),
        )

        logger.debug(
            "count_image [%s]: N=%d piles=%d bin=%s classes=%s",
            segment_id, result.individual_item_count,
            result.pile_count, result.trash_bin_present,
            result.class_breakdown,
        )
        return result

    # ------------------------------------------------------------------
    # Multi-frame segment aggregation
    # ------------------------------------------------------------------

    def count_segments(
        self,
        frame_detections: Dict[int, List],
        *,
        segment_length_frames: Optional[int] = None,
        frame_to_segment: Optional[Dict[int, str]] = None,
    ) -> List[SegmentCount]:
        """
        Aggregate frame-level detections into per-segment counts.

        Two modes:
        1. ``segment_length_frames`` — split frames into fixed-length windows.
        2. ``frame_to_segment`` — explicit mapping of frame_id → segment_id
           (used when segment boundaries come from GPS).

        Parameters
        ----------
        frame_detections : Dict[int, List[Detection]]
            Maps frame index → list of detections for that frame.
        segment_length_frames : int, optional
            Number of frames per segment (mode 1).
        frame_to_segment : Dict[int, str], optional
            Explicit frame→segment mapping (mode 2).

        Returns
        -------
        List[SegmentCount]
            One entry per segment, sorted by segment_id.

        Raises
        ------
        ValueError
            If neither or both segmentation parameters are supplied.
        """
        if segment_length_frames is None and frame_to_segment is None:
            raise ValueError(
                "Provide either segment_length_frames or frame_to_segment."
            )
        if segment_length_frames is not None and frame_to_segment is not None:
            raise ValueError(
                "Provide only one of segment_length_frames or frame_to_segment, not both."
            )

        if frame_to_segment is not None:
            return self._aggregate_by_map(frame_detections, frame_to_segment)
        else:
            return self._aggregate_by_window(frame_detections, segment_length_frames)

    def count_tracked_segments(
        self,
        frame_detections: Dict[int, List],
        *,
        segment_length_frames: int,
        iou_threshold: float = 0.3,
        max_age: int = 2,
    ) -> List[SegmentCount]:
        """Opt-in video aggregation using stable IoU track IDs."""
        trackers: dict[str, IoUTracker] = {}
        unique: dict[str, dict[int, object]] = defaultdict(dict)
        frames: dict[str, list[int]] = defaultdict(list)
        for frame_id in sorted(frame_detections):
            segment_id = f"seg_{frame_id // segment_length_frames:04d}"
            tracker = trackers.setdefault(segment_id, IoUTracker(iou_threshold, max_age))
            for track_id, detection in tracker.update(frame_detections[frame_id], frame_id):
                unique[segment_id][track_id] = detection
            frames[segment_id].append(frame_id)
        return [self._tally(segment_id, list(unique[segment_id].values()), frames[segment_id])
                for segment_id in sorted(unique)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _aggregate_by_window(
        self,
        frame_detections: Dict[int, List],
        window_size: int,
    ) -> List[SegmentCount]:
        """Split frames into fixed-size windows and aggregate."""
        if not frame_detections:
            return []

        frame_ids = sorted(frame_detections.keys())
        segment_map: Dict[str, List] = defaultdict(list)
        segment_frames: Dict[str, List[int]] = defaultdict(list)

        for fid in frame_ids:
            seg_num = fid // window_size
            seg_id = f"seg_{seg_num:04d}"
            segment_map[seg_id].extend(frame_detections[fid])
            segment_frames[seg_id].append(fid)

        results = []
        for seg_id in sorted(segment_map.keys()):
            count = self._tally(seg_id, segment_map[seg_id], segment_frames[seg_id])
            results.append(count)

        logger.info(
            "Aggregated %d frames into %d segments (window=%d frames)",
            len(frame_ids), len(results), window_size,
        )
        return results

    def _aggregate_by_map(
        self,
        frame_detections: Dict[int, List],
        frame_to_segment: Dict[int, str],
    ) -> List[SegmentCount]:
        """Aggregate using an explicit frame→segment mapping."""
        segment_map: Dict[str, List] = defaultdict(list)
        segment_frames: Dict[str, List[int]] = defaultdict(list)

        for fid, dets in frame_detections.items():
            seg_id = frame_to_segment.get(fid, f"seg_unknown_{fid}")
            segment_map[seg_id].extend(dets)
            segment_frames[seg_id].append(fid)

        results = []
        for seg_id in sorted(segment_map.keys()):
            count = self._tally(seg_id, segment_map[seg_id], segment_frames[seg_id])
            results.append(count)

        return results

    def _tally(
        self,
        segment_id: str,
        all_detections: List,
        frame_ids: List[int],
    ) -> SegmentCount:
        """Count individual items, piles, and bins from a flat detection list."""
        individual_count = 0
        pile_count = 0
        has_bin = False
        class_breakdown: Dict[str, int] = defaultdict(int)

        for det in all_detections:
            name = det.class_name.lower()

            if name in _INFRASTRUCTURE_CLASSES or name == "trash_bin":
                has_bin = True
                continue

            if name in {c.lower() for c in self.PILE_CLASSES}:
                pile_count += 1
                continue

            individual_count += 1
            class_breakdown[det.class_name] += 1

        return SegmentCount(
            segment_id=segment_id,
            individual_item_count=individual_count,
            pile_count=pile_count,
            trash_bin_present=has_bin,
            frame_ids=sorted(frame_ids),
            class_breakdown=dict(class_breakdown),
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def count_single_image(detections: List, segment_id: str = "image_0") -> SegmentCount:
    """
    Count items in a single image without needing a full Config object.

    Useful for the MVP demo and unit tests.

    Parameters
    ----------
    detections : List[Detection]
        Output from Detector.run().
    segment_id : str

    Returns
    -------
    SegmentCount
    """

    class _MinimalCfg:
        pass

    counter = ItemCounter(_MinimalCfg())
    return counter.count_image(detections, segment_id=segment_id)
