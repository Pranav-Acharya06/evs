from __future__ import annotations

from typing import Dict, Iterable, List

from src.waste_analytics import WasteType, build_waste_summary, compute_heatmap_scores


class WasteService:
    """Service-layer wrapper for per-waste category analytics and heatmap scoring."""

    def __init__(self, normalization_factor: float = 20.0):
        self.normalization_factor = normalization_factor

    def analyze_segment(self, item_counts: Dict[str, int], *, segment_length_m: float, strip_width_m: float):
        summary = build_waste_summary(
            item_counts,
            segment_length_m=segment_length_m,
            strip_width_m=strip_width_m,
            normalization_factor=self.normalization_factor,
        )
        return summary

    def distribution(self, category_counts: Dict[WasteType, int]):
        return {
            waste_type: score.share_percent
            for waste_type, score in self._summarize_distribution(category_counts).items()
        }

    def _summarize_distribution(self, category_counts: Dict[WasteType, int]):
        result = {}
        total = sum(category_counts.values())
        if total <= 0:
            return result
        for waste_type, count in category_counts.items():
            result[waste_type] = (count / total) * 100.0
        return result

    def heatmap_rows(self, segment_reports: Iterable[object]) -> List[dict]:
        return compute_heatmap_scores(segment_reports)
