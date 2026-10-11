"""
config_loader.py
================
Module 1 — Load and validate the project configuration from YAML.

Usage
-----
    from config_loader import load_config

    cfg = load_config()                        # uses config/default.yaml
    cfg = load_config("config/default.yaml")   # explicit path

The returned Config object exposes typed sub-config objects so that calling
code never has to index raw dicts.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

# Default config path, relative to the project root
_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"


# ---------------------------------------------------------------------------
# Typed configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GradeBandConfig:
    label: str
    min_gdi: float
    max_gdi: float   # may be math.inf


@dataclass
class GDIConfig:
    strip_width_m: float
    normalization_factor: float
    grade_bands: list[GradeBandConfig]


@dataclass
class SegmentConfig:
    default_length_m: float
    min_length_m: float
    max_length_m: float


@dataclass
class VideoConfig:
    sampling_strategy: str         # "interval" | "distance"
    sampling_interval: int
    sampling_distance_m: float
    inference_size: int


@dataclass
class DetectorConfig:
    model_variant: str
    weights_path: str
    confidence_threshold: float
    iou_threshold: float
    device: str


@dataclass
class DataConfig:
    raw_taco: str
    raw_plitter: str
    raw_bengaluru: str
    pilot: str
    processed_train: str
    processed_val: str
    processed_test: str
    class_map: str


@dataclass
class OutputConfig:
    results_csv: str
    map_html: str
    report_html: str
    detections_dir: str


@dataclass
class LoggingConfig:
    level: str
    log_file: str


@dataclass
class Config:
    """Top-level configuration object for the GDI pipeline."""
    gdi: GDIConfig
    segments: SegmentConfig
    video: VideoConfig
    detector: DetectorConfig
    data: DataConfig
    output: OutputConfig
    logging: LoggingConfig
    raw: dict = field(repr=False)   # original parsed YAML (for debugging)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(config_path: Optional[str | Path] = None) -> Config:
    """
    Load, validate, and return the project configuration.

    Parameters
    ----------
    config_path : str or Path, optional
        Path to the YAML config file.  Defaults to config/default.yaml
        relative to the project root.

    Returns
    -------
    Config
        Validated configuration object.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    ValueError
        If required keys are missing or values are invalid.
    """
    path = Path(config_path) if config_path is not None else _DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}\n"
            f"Expected location: {path.resolve()}"
        )

    logger.info("Loading configuration from %s", path.resolve())

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Config file must be a YAML mapping; got {type(raw).__name__}.")

    cfg = Config(
        gdi=_parse_gdi(raw),
        segments=_parse_segments(raw),
        video=_parse_video(raw),
        detector=_parse_detector(raw),
        data=_parse_data(raw),
        output=_parse_output(raw),
        logging=_parse_logging(raw),
        raw=raw,
    )

    _validate_config(cfg)
    logger.info("Configuration loaded and validated successfully.")
    return cfg


# ---------------------------------------------------------------------------
# Section parsers
# ---------------------------------------------------------------------------

def _require(section: dict, key: str, parent: str) -> object:
    """Return section[key] or raise a descriptive ValueError."""
    if key not in section:
        raise ValueError(f"Required key '{key}' missing from config section '{parent}'.")
    return section[key]


def _parse_gdi(raw: dict) -> GDIConfig:
    sec = _require(raw, "gdi", "root")
    bands_raw = _require(sec, "grade_bands", "gdi")

    bands = []
    for entry in bands_raw:
        max_val = entry["max"]
        if max_val == float("inf") or str(max_val).lower() == ".inf":
            max_val = math.inf
        else:
            max_val = float(max_val)
        bands.append(GradeBandConfig(
            label=str(_require(entry, "label", "grade_band")),
            min_gdi=float(_require(entry, "min", "grade_band")),
            max_gdi=max_val,
        ))

    return GDIConfig(
        strip_width_m=float(_require(sec, "strip_width_m", "gdi")),
        normalization_factor=float(_require(sec, "normalization_factor", "gdi")),
        grade_bands=bands,
    )


def _parse_segments(raw: dict) -> SegmentConfig:
    sec = _require(raw, "segments", "root")
    return SegmentConfig(
        default_length_m=float(_require(sec, "default_length_m", "segments")),
        min_length_m=float(_require(sec, "min_length_m", "segments")),
        max_length_m=float(_require(sec, "max_length_m", "segments")),
    )


def _parse_video(raw: dict) -> VideoConfig:
    sec = _require(raw, "video", "root")
    strategy = str(_require(sec, "sampling_strategy", "video"))
    if strategy not in {"interval", "distance"}:
        raise ValueError(
            f"video.sampling_strategy must be 'interval' or 'distance'; got '{strategy}'."
        )
    return VideoConfig(
        sampling_strategy=strategy,
        sampling_interval=int(_require(sec, "sampling_interval", "video")),
        sampling_distance_m=float(_require(sec, "sampling_distance_m", "video")),
        inference_size=int(_require(sec, "inference_size", "video")),
    )


def _parse_detector(raw: dict) -> DetectorConfig:
    sec = _require(raw, "detector", "root")
    variant = str(_require(sec, "model_variant", "detector"))
    valid_variants = {"yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"}
    if variant not in valid_variants:
        raise ValueError(
            f"detector.model_variant '{variant}' is not recognised. "
            f"Valid options: {sorted(valid_variants)}"
        )
    return DetectorConfig(
        model_variant=variant,
        weights_path=str(_require(sec, "weights_path", "detector")),
        confidence_threshold=float(_require(sec, "confidence_threshold", "detector")),
        iou_threshold=float(_require(sec, "iou_threshold", "detector")),
        device=str(_require(sec, "device", "detector")),
    )


def _parse_data(raw: dict) -> DataConfig:
    sec = _require(raw, "data", "root")
    return DataConfig(
        raw_taco=str(_require(sec, "raw_taco", "data")),
        raw_plitter=str(_require(sec, "raw_plitter", "data")),
        raw_bengaluru=str(_require(sec, "raw_bengaluru", "data")),
        pilot=str(_require(sec, "pilot", "data")),
        processed_train=str(_require(sec, "processed_train", "data")),
        processed_val=str(_require(sec, "processed_val", "data")),
        processed_test=str(_require(sec, "processed_test", "data")),
        class_map=str(_require(sec, "class_map", "data")),
    )


def _parse_output(raw: dict) -> OutputConfig:
    sec = _require(raw, "output", "root")
    return OutputConfig(
        results_csv=str(_require(sec, "results_csv", "output")),
        map_html=str(_require(sec, "map_html", "output")),
        report_html=str(_require(sec, "report_html", "output")),
        detections_dir=str(_require(sec, "detections_dir", "output")),
    )


def _parse_logging(raw: dict) -> LoggingConfig:
    sec = _require(raw, "logging", "root")
    level = str(_require(sec, "level", "logging"))
    valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if level.upper() not in valid_levels:
        raise ValueError(
            f"logging.level '{level}' is invalid. Valid options: {sorted(valid_levels)}"
        )
    return LoggingConfig(
        level=level.upper(),
        log_file=str(_require(sec, "log_file", "logging")),
    )


# ---------------------------------------------------------------------------
# Cross-field validation
# ---------------------------------------------------------------------------

def _validate_config(cfg: Config) -> None:
    """Run cross-field consistency checks after all sections are parsed."""
    gdi = cfg.gdi
    if gdi.strip_width_m <= 0:
        raise ValueError("gdi.strip_width_m must be positive.")
    if gdi.normalization_factor <= 0:
        raise ValueError("gdi.normalization_factor must be positive.")
    if len(gdi.grade_bands) < 1:
        raise ValueError("gdi.grade_bands must contain at least one entry.")

    # Check bands are contiguous and start at zero
    if gdi.grade_bands[0].min_gdi != 0.0:
        raise ValueError("First grade band must start at 0.")
    for i in range(len(gdi.grade_bands) - 1):
        a, b = gdi.grade_bands[i], gdi.grade_bands[i + 1]
        if a.max_gdi != b.min_gdi:
            raise ValueError(
                f"Grade bands are not contiguous between '{a.label}' "
                f"(max={a.max_gdi}) and '{b.label}' (min={b.min_gdi})."
            )
    if not math.isinf(gdi.grade_bands[-1].max_gdi):
        raise ValueError("Last grade band must have max = .inf.")

    seg = cfg.segments
    if seg.min_length_m <= 0:
        raise ValueError("segments.min_length_m must be positive.")
    if seg.max_length_m <= seg.min_length_m:
        raise ValueError("segments.max_length_m must be greater than min_length_m.")

    det = cfg.detector
    if not (0.0 < det.confidence_threshold < 1.0):
        raise ValueError("detector.confidence_threshold must be in (0, 1).")
    if not (0.0 < det.iou_threshold < 1.0):
        raise ValueError("detector.iou_threshold must be in (0, 1).")
