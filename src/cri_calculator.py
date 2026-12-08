"""Criticality Rate Index calculation, kept separate from the existing GDI."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .waste_taxonomy import WasteTaxonomy


@dataclass(frozen=True)
class CRIResult:
    cri: float
    band: str
    area_m2: float
    weighted_total: float
    stream_counts: dict[str, int]
    degradable_count: int
    non_degradable_count: int
    pollution_vectors: tuple[str, ...]
    hazardous_present: bool


def cri_band(value: float, hazardous_present: bool = False) -> str:
    if hazardous_present or value >= 15:
        return "Critical"
    if value >= 8:
        return "High"
    if value >= 4:
        return "Medium"
    return "Low"


def calculate_cri(item_counts: Mapping[str, int], area_m2: float, *, k_cri: float = 10.0,
                  zone_multiplier: float = 1.0, taxonomy: WasteTaxonomy | None = None) -> CRIResult:
    if area_m2 <= 0 or k_cri <= 0 or zone_multiplier <= 0:
        raise ValueError("area_m2, k_cri, and zone_multiplier must be positive")
    taxonomy = taxonomy or WasteTaxonomy()
    weighted = 0.0
    streams: dict[str, int] = {}
    degradable = non_degradable = 0
    vectors: set[str] = set()
    hazardous = False
    for name, raw_count in item_counts.items():
        count = int(raw_count)
        if count < 0:
            raise ValueError("item counts cannot be negative")
        item = taxonomy.classify(name)
        weighted += count * item.weight
        streams[item.stream] = streams.get(item.stream, 0) + count
        degradable += count if item.degradable else 0
        non_degradable += 0 if item.degradable else count
        vectors.update(item.pollution_vectors)
        hazardous = hazardous or item.stream == "hazardous"
    value = (weighted / area_m2) * k_cri * zone_multiplier
    return CRIResult(round(value, 2), cri_band(value, hazardous), area_m2, round(weighted, 2),
                     streams, degradable, non_degradable, tuple(sorted(vectors)), hazardous)
