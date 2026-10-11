"""
test_config_loader.py
=====================
Unit tests for src/config_loader.py

Covers:
    - Loading the real default.yaml successfully
    - Correct parsing of all major sections
    - Grade band continuity validation
    - Missing key detection
    - Invalid value detection
    - File-not-found handling
"""

import math
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

# Make src/ importable when running pytest from the project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config_loader import load_config, Config

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_tmp_config(tmp_path: Path, content: str) -> Path:
    """Write a minimal YAML config to a temp file and return its path."""
    cfg_file = tmp_path / "test_config.yaml"
    cfg_file.write_text(textwrap.dedent(content), encoding="utf-8")
    return cfg_file


MINIMAL_VALID_YAML = """\
    project:
      name: "Test Project"
      version: "0.0.1"

    gdi:
      strip_width_m: 2.0
      normalization_factor: 20
      grade_bands:
        - label: "Very Clean"
          min: 0
          max: 2
        - label: "Clean"
          min: 2
          max: 5
        - label: "Moderate"
          min: 5
          max: 10
        - label: "Dirty"
          min: 10
          max: 20
        - label: "Very Dirty"
          min: 20
          max: .inf

    segments:
      default_length_m: 100.0
      min_length_m: 10.0
      max_length_m: 1000.0

    video:
      sampling_strategy: "interval"
      sampling_interval: 15
      sampling_distance_m: 5.0
      inference_size: 640

    detector:
      model_variant: "yolo11n"
      weights_path: "yolo11n.pt"
      confidence_threshold: 0.35
      iou_threshold: 0.45
      device: "cpu"

    data:
      raw_taco: "data/raw/taco"
      raw_plitter: "data/raw/plitter"
      raw_bengaluru: "data/raw/custom_bengaluru"
      pilot: "data/pilot"
      processed_train: "data/processed/train"
      processed_val: "data/processed/val"
      processed_test: "data/processed/test"
      class_map: "config/dataset_classes.yaml"

    output:
      results_csv: "output/segment_results.csv"
      map_html: "output/gdi_map.html"
      report_html: "output/report.html"
      detections_dir: "output/detections"

    logging:
      level: "INFO"
      log_file: "output/pipeline.log"
"""


# ---------------------------------------------------------------------------
# Load default config
# ---------------------------------------------------------------------------

class TestLoadDefaultConfig:
    def test_default_config_exists(self):
        assert DEFAULT_CONFIG.exists(), (
            f"config/default.yaml not found at {DEFAULT_CONFIG.resolve()}"
        )

    def test_load_default_config_returns_config(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert isinstance(cfg, Config)

    def test_gdi_strip_width(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.gdi.strip_width_m == pytest.approx(2.0)

    def test_gdi_normalization_factor(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.gdi.normalization_factor == pytest.approx(20.0)

    def test_gdi_has_five_grade_bands(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert len(cfg.gdi.grade_bands) == 5

    def test_grade_band_labels(self):
        cfg = load_config(DEFAULT_CONFIG)
        labels = [b.label for b in cfg.gdi.grade_bands]
        assert labels == ["Very Clean", "Clean", "Moderate", "Dirty", "Very Dirty"]

    def test_last_grade_band_is_open(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert math.isinf(cfg.gdi.grade_bands[-1].max_gdi)

    def test_first_grade_band_starts_at_zero(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.gdi.grade_bands[0].min_gdi == pytest.approx(0.0)

    def test_bands_are_contiguous(self):
        cfg = load_config(DEFAULT_CONFIG)
        bands = cfg.gdi.grade_bands
        for i in range(len(bands) - 1):
            assert bands[i].max_gdi == pytest.approx(bands[i + 1].min_gdi), (
                f"Gap between '{bands[i].label}' and '{bands[i+1].label}'"
            )

    def test_detector_variant(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.detector.model_variant == "yolo11n"

    def test_detector_device(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.detector.device == "cpu"

    def test_video_sampling_strategy(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.video.sampling_strategy == "interval"

    def test_video_sampling_interval(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.video.sampling_interval == 15

    def test_logging_level(self):
        cfg = load_config(DEFAULT_CONFIG)
        assert cfg.logging.level == "INFO"


# ---------------------------------------------------------------------------
# Load from minimal valid YAML (tmp file)
# ---------------------------------------------------------------------------

class TestLoadMinimalConfig:
    def test_minimal_valid_config(self, tmp_path):
        cfg_file = _write_tmp_config(tmp_path, MINIMAL_VALID_YAML)
        cfg = load_config(cfg_file)
        assert isinstance(cfg, Config)

    def test_raw_dict_preserved(self, tmp_path):
        cfg_file = _write_tmp_config(tmp_path, MINIMAL_VALID_YAML)
        cfg = load_config(cfg_file)
        assert isinstance(cfg.raw, dict)
        assert "gdi" in cfg.raw


# ---------------------------------------------------------------------------
# File-not-found
# ---------------------------------------------------------------------------

class TestFileNotFound:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_config(tmp_path / "does_not_exist.yaml")


# ---------------------------------------------------------------------------
# Invalid values — detector
# ---------------------------------------------------------------------------

class TestInvalidDetectorConfig:
    def _base(self) -> str:
        return MINIMAL_VALID_YAML

    def test_invalid_model_variant(self, tmp_path):
        bad = self._base().replace('model_variant: "yolo11n"', 'model_variant: "yolov5"')
        cfg_file = _write_tmp_config(tmp_path, bad)
        with pytest.raises(ValueError, match="model_variant"):
            load_config(cfg_file)

    def test_confidence_above_1(self, tmp_path):
        bad = self._base().replace("confidence_threshold: 0.35", "confidence_threshold: 1.5")
        cfg_file = _write_tmp_config(tmp_path, bad)
        with pytest.raises(ValueError, match="confidence_threshold"):
            load_config(cfg_file)

    def test_confidence_zero(self, tmp_path):
        bad = self._base().replace("confidence_threshold: 0.35", "confidence_threshold: 0.0")
        cfg_file = _write_tmp_config(tmp_path, bad)
        with pytest.raises(ValueError, match="confidence_threshold"):
            load_config(cfg_file)


# ---------------------------------------------------------------------------
# Invalid values — video
# ---------------------------------------------------------------------------

class TestInvalidVideoConfig:
    def test_invalid_sampling_strategy(self, tmp_path):
        bad = MINIMAL_VALID_YAML.replace(
            'sampling_strategy: "interval"',
            'sampling_strategy: "random"',
        )
        cfg_file = _write_tmp_config(tmp_path, bad)
        with pytest.raises(ValueError, match="sampling_strategy"):
            load_config(cfg_file)


# ---------------------------------------------------------------------------
# Invalid values — grade bands
# ---------------------------------------------------------------------------

class TestInvalidGradeBands:
    def test_band_not_starting_at_zero(self, tmp_path):
        bad = MINIMAL_VALID_YAML.replace("min: 0\n          max: 2", "min: 1\n          max: 2")
        cfg_file = _write_tmp_config(tmp_path, bad)
        with pytest.raises(ValueError):
            load_config(cfg_file)

    def test_last_band_not_open(self, tmp_path):
        bad = MINIMAL_VALID_YAML.replace("max: .inf", "max: 100")
        cfg_file = _write_tmp_config(tmp_path, bad)
        with pytest.raises(ValueError):
            load_config(cfg_file)


# ---------------------------------------------------------------------------
# Missing required keys
# ---------------------------------------------------------------------------

class TestMissingKeys:
    def test_missing_gdi_section(self, tmp_path):
        bad = "\n".join(
            line for line in MINIMAL_VALID_YAML.splitlines()
            if not line.strip().startswith("gdi:")
            and "strip_width" not in line
            and "normalization" not in line
            and "grade_bands" not in line
            and "label:" not in line
            and "min:" not in line
            and "max:" not in line
        )
        # Simpler: just write a config without the gdi key
        no_gdi = "segments:\n  default_length_m: 100\n  min_length_m: 10\n  max_length_m: 1000\n"
        cfg_file = _write_tmp_config(tmp_path, no_gdi)
        with pytest.raises((ValueError, KeyError)):
            load_config(cfg_file)
