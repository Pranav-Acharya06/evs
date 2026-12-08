"""Configurable mapping from detector classes to CRI attributes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


@dataclass(frozen=True)
class WasteClass:
    name: str
    weight: float
    stream: str
    degradable: bool
    pollution_vectors: tuple[str, ...]


class WasteTaxonomy:
    def __init__(self, config_path: str | Path | None = None):
        path = Path(config_path or Path(__file__).parent.parent / "config" / "waste_weights.yaml")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        default = raw.get("defaults", {})
        self._classes: dict[str, WasteClass] = {}
        for name, value in (raw.get("classes") or {}).items():
            merged = {**default, **(value or {})}
            self._classes[name.lower()] = self._make(name, merged)
        self._default = self._make("unknown", default)

    @staticmethod
    def _make(name: str, value: dict) -> WasteClass:
        return WasteClass(name, float(value.get("weight", 1.0)), str(value.get("stream", "dry")),
                          bool(value.get("degradable", False)), tuple(value.get("pollution_vectors") or ()))

    def classify(self, class_name: str) -> WasteClass:
        return self._classes.get(class_name.lower(), self._default)

    def classes(self) -> Iterable[WasteClass]:
        return self._classes.values()
