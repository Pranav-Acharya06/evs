"""Unit tests for src/alert_engine.py — civic threshold dispatch rules."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.alert_engine import (
    CivicConfig,
    evaluate_worker_alerts,
    load_civic_config,
)
from src.gdi_calculator import calculate_segment_report

PROJECT_ROOT = Path(__file__).parent.parent
CIVIC_YAML = PROJECT_ROOT / "config" / "civic.yaml"


@pytest.fixture
def civic() -> CivicConfig:
    return load_civic_config(CIVIC_YAML)


def test_load_civic_config():
    cfg = load_civic_config(CIVIC_YAML)
    assert cfg.enabled is True
    assert "Dirty" in cfg.authority_grades
    assert cfg.authority_min_gdi == 10.0


def test_no_alerts_for_clean_segment(civic):
    report = calculate_segment_report(
        segment_id="clean_1",
        individual_item_count=0,
        pile_count=0,
        trash_bin_count=0,
        segment_length_m=100.0,
        strip_width_m=2.0,
    )
    assert report.grade == "Very Clean"
    alerts = evaluate_worker_alerts([report], civic=civic)
    assert alerts == []


def test_authority_alert_for_dirty_grade(civic):
    # N=110 on 200 m² → GDI = 11 → Dirty
    report = calculate_segment_report(
        segment_id="dirty_1",
        individual_item_count=110,
        pile_count=0,
        trash_bin_count=0,
        segment_length_m=100.0,
        strip_width_m=2.0,
    )
    assert report.grade == "Dirty"
    alerts = evaluate_worker_alerts([report], civic=civic)
    auth = [a for a in alerts if a.channel == "authority"]
    assert len(auth) >= 2  # BSWML + BBMP at minimum
    assert all(a.segment_id == "dirty_1" for a in auth)


def test_volunteer_task_for_moderate(civic):
    # N=60 → GDI 6 → Moderate
    report = calculate_segment_report(
        segment_id="mod_1",
        individual_item_count=60,
        pile_count=0,
        trash_bin_count=0,
        segment_length_m=100.0,
        strip_width_m=2.0,
    )
    assert report.grade == "Moderate"
    alerts = evaluate_worker_alerts([report], civic=civic)
    vol = [a for a in alerts if a.channel == "volunteer"]
    assert len(vol) >= 2
    auth = [a for a in alerts if a.channel == "authority"]
    assert len(auth) == 0


def test_bda_only_for_very_dirty(civic):
    report = calculate_segment_report(
        segment_id="vd_1",
        individual_item_count=250,
        pile_count=0,
        trash_bin_count=0,
        segment_length_m=100.0,
        strip_width_m=2.0,
    )
    assert report.grade == "Very Dirty"
    alerts = evaluate_worker_alerts([report], civic=civic)
    bda = [a for a in alerts if a.recipient_id == "bda"]
    assert len(bda) == 1
