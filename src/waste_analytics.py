from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from typing import Dict, Iterable, List


class WasteType(Enum):
    DRY_WASTE = "dry_waste"
    WET_WASTE = "wet_waste"
    E_WASTE = "e_waste"
    OTHER = "other"


@dataclass(frozen=True)
class WasteCategoryScore:
    waste_type: WasteType
    count: int
    share_percent: float
    severity_factor: float
    priority_score: float
    gdi: float
    criticality: str


@dataclass(frozen=True)
class WasteSummary:
    total_items: int
    area_m2: float
    category_breakdown: Dict[WasteType, WasteCategoryScore]


# Waste-type mapping for roadside detections. This is a configurable project-level taxonomy.
# It enables per-category GDI and prioritization without forcing all detections to be a single unit.
_CLASS_TO_WASTE_TYPE: Dict[str, WasteType] = {
    "plastic": WasteType.DRY_WASTE,
    "plastic_bottle": WasteType.DRY_WASTE,
    "glass": WasteType.DRY_WASTE,
    "glass_bottle": WasteType.DRY_WASTE,
    "metal": WasteType.DRY_WASTE,
    "cardboard": WasteType.DRY_WASTE,
    "cup": WasteType.DRY_WASTE,
    "utensil": WasteType.DRY_WASTE,
    "container": WasteType.DRY_WASTE,
    "bag": WasteType.DRY_WASTE,
    "paper": WasteType.DRY_WASTE,
    "biodegradable": WasteType.WET_WASTE,
    "food_waste": WasteType.WET_WASTE,
    "organic": WasteType.WET_WASTE,
    "bulk_waste": WasteType.WET_WASTE,
    "garbage_pile": WasteType.WET_WASTE,
    "waste_pile": WasteType.WET_WASTE,
    "pile": WasteType.WET_WASTE,
    "other_litter": WasteType.OTHER,
    "other_trash": WasteType.OTHER,
    "cell_phone": WasteType.E_WASTE,
    "remote": WasteType.E_WASTE,
    "keyboard": WasteType.E_WASTE,
    "mouse": WasteType.E_WASTE,
    "toothbrush": WasteType.E_WASTE,
    "battery": WasteType.E_WASTE,
    "electronics": WasteType.E_WASTE,
    "laptop": WasteType.E_WASTE,
}


def _classify_waste(class_name: str) -> WasteType:
    key = class_name.lower().strip()
    return _CLASS_TO_WASTE_TYPE.get(key, WasteType.OTHER)


def _round_percent(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _compute_category_score(waste_type: WasteType, count: int, area_m2: float, normalization_factor: float) -> WasteCategoryScore:
    total = max(count, 0)
    severity_map = {
        WasteType.DRY_WASTE: 1.0,
        WasteType.WET_WASTE: 2.5,
        WasteType.E_WASTE: 8.0,
        WasteType.OTHER: 0.9,
    }

    density = total / max(area_m2, 1e-9)
    gdi = density * normalization_factor
    severity_factor = severity_map.get(waste_type, 1.0)
    raw_priority = gdi * severity_factor
    priority_score = round(raw_priority, 2)

    if priority_score >= 12.0 or (waste_type == WasteType.E_WASTE and count > 0):
        criticality = "Critical"
    elif priority_score >= 7.0:
        criticality = "High"
    elif priority_score >= 3.0:
        criticality = "Medium"
    else:
        criticality = "Low"

    return WasteCategoryScore(
        waste_type=waste_type,
        count=total,
        share_percent=0.0,
        severity_factor=severity_factor,
        priority_score=priority_score,
        gdi=round(gdi, 4),
        criticality=criticality,
    )


def build_waste_summary(
    item_counts: Dict[str, int],
    *,
    segment_length_m: float,
    strip_width_m: float,
    normalization_factor: float = 20.0,
) -> WasteSummary:
    """Aggregate raw detections into per-waste-category scores and priority metrics."""
    area_m2 = segment_length_m * strip_width_m
    category_counts: Dict[WasteType, int] = {w: 0 for w in WasteType}

    for class_name, count in item_counts.items():
        if count <= 0:
            continue
        category_counts[_classify_waste(class_name)] += count

    total_items = sum(category_counts.values())
    category_breakdown: Dict[WasteType, WasteCategoryScore] = {}
    for waste_type in WasteType:
        count = category_counts[waste_type]
        if count == 0:
            continue
        score = _compute_category_score(waste_type, count, area_m2, normalization_factor)
        score = WasteCategoryScore(
            waste_type=score.waste_type,
            count=score.count,
            share_percent=0.0,
            severity_factor=score.severity_factor,
            priority_score=score.priority_score,
            gdi=score.gdi,
            criticality=score.criticality,
        )
        category_breakdown[waste_type] = score

    if total_items > 0:
        for waste_type, score in category_breakdown.items():
            share = (score.count / total_items) * 100.0
            category_breakdown[waste_type] = WasteCategoryScore(
                waste_type=score.waste_type,
                count=score.count,
                share_percent=_round_percent(share),
                severity_factor=score.severity_factor,
                priority_score=score.priority_score,
                gdi=score.gdi,
                criticality=score.criticality,
            )

    return WasteSummary(total_items=total_items, area_m2=area_m2, category_breakdown=category_breakdown)


def summarize_waste_distribution(category_counts: Dict[WasteType, int]) -> Dict[WasteType, WasteCategoryScore]:
    """Return the category split as percentages across the total waste count."""
    total = sum(category_counts.values())
    if total <= 0:
        return {k: WasteCategoryScore(k, 0, 0.0, 0.0, 0.0, 0.0, "Low") for k in WasteType}

    summary: Dict[WasteType, WasteCategoryScore] = {}
    for waste_type, count in category_counts.items():
        share = (count / total) * 100.0
        severity_map = {
            WasteType.DRY_WASTE: 1.0,
            WasteType.WET_WASTE: 2.5,
            WasteType.E_WASTE: 8.0,
            WasteType.OTHER: 0.9,
        }
        gdi = (count / max(total, 1)) * 20.0
        priority = gdi * severity_map[waste_type]
        criticality = "Critical" if priority >= 12.0 else "High" if priority >= 7.0 else "Medium" if priority >= 3.0 else "Low"
        summary[waste_type] = WasteCategoryScore(
            waste_type=waste_type,
            count=count,
            share_percent=_round_percent(share),
            severity_factor=severity_map[waste_type],
            priority_score=round(priority, 2),
            gdi=round(gdi, 4),
            criticality=criticality,
        )

    total_share = sum(v.share_percent for v in summary.values())
    if total_share > 100.0 and summary:
        last_type = list(summary)[-1]
        last_score = summary[last_type]
        summary[last_type] = WasteCategoryScore(
            waste_type=last_score.waste_type,
            count=last_score.count,
            share_percent=_round_percent(last_score.share_percent - _round_percent(total_share - 100.0)),
            severity_factor=last_score.severity_factor,
            priority_score=last_score.priority_score,
            gdi=last_score.gdi,
            criticality=last_score.criticality,
        )

    return summary


def compute_heatmap_scores(
    segment_reports: Iterable[object],
) -> List[dict]:
    """Convert segment reports into a per-segment priority layer for heatmap display."""
    rows: List[dict] = []
    for report in segment_reports:
        score = getattr(report, "gdi", 0.0)
        rows.append({
            "segment_id": getattr(report, "segment_id", "unknown"),
            "gdi": float(score),
            "grade": getattr(report, "grade", "Very Clean"),
            "priority": float(score),
            "critical": float(score) >= 10.0,
        })
    return rows
