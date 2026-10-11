"""
test_gdi_calculator.py
======================
Unit tests for src/gdi_calculator.py

Covers:
    - Worked example from project specification (N=60, L=100, W=2 → GDI=6, Moderate)
    - All grade boundary values (0, 2, 5, 10, 20)
    - Values just inside and just outside every boundary
    - Edge cases: N=0, GDI=0 exactly, very large GDI
    - Error cases: negative inputs, zero area, non-integer item_count,
                   non-finite values, empty segment_id
    - Batch calculation
    - Custom grade bands
    - GDIResult dataclass is frozen (immutable)
"""

import math
import sys
from pathlib import Path

import pytest

# Make src/ importable when running pytest from the project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gdi_calculator import (
    DEFAULT_GRADE_BANDS,
    GDIResult,
    GradeBand,
    assign_grade,
    calculate_gdi,
    calculate_gdi_batch,
    compute_area,
)


# ===========================================================================
# compute_area
# ===========================================================================

class TestComputeArea:
    def test_basic(self):
        assert compute_area(100.0, 2.0) == pytest.approx(200.0)

    def test_non_square(self):
        assert compute_area(50.0, 3.5) == pytest.approx(175.0)

    def test_integer_inputs_accepted(self):
        # int is a valid numeric type
        assert compute_area(100, 2) == pytest.approx(200.0)

    def test_zero_length_raises(self):
        with pytest.raises(ValueError, match="segment_length_m"):
            compute_area(0.0, 2.0)

    def test_negative_length_raises(self):
        with pytest.raises(ValueError, match="segment_length_m"):
            compute_area(-10.0, 2.0)

    def test_zero_width_raises(self):
        with pytest.raises(ValueError, match="strip_width_m"):
            compute_area(100.0, 0.0)

    def test_negative_width_raises(self):
        with pytest.raises(ValueError, match="strip_width_m"):
            compute_area(100.0, -1.0)

    def test_inf_length_raises(self):
        with pytest.raises(ValueError, match="segment_length_m"):
            compute_area(math.inf, 2.0)

    def test_nan_width_raises(self):
        with pytest.raises(ValueError, match="strip_width_m"):
            compute_area(100.0, math.nan)

    def test_string_raises(self):
        with pytest.raises(ValueError):
            compute_area("100", 2.0)  # type: ignore[arg-type]


# ===========================================================================
# assign_grade — boundary tests
# ===========================================================================

class TestAssignGrade:
    """
    Grade bands (lower-inclusive, upper-exclusive):
        [0,  2)  → Very Clean
        [2,  5)  → Clean
        [5, 10)  → Moderate
        [10, 20) → Dirty
        [20, ∞)  → Very Dirty
    """

    # ── Band interiors ───────────────────────────────────────────────────────

    def test_gdi_1_very_clean(self):
        assert assign_grade(1.0) == "Very Clean"

    def test_gdi_3_clean(self):
        assert assign_grade(3.0) == "Clean"

    def test_gdi_7_moderate(self):
        assert assign_grade(7.0) == "Moderate"

    def test_gdi_15_dirty(self):
        assert assign_grade(15.0) == "Dirty"

    def test_gdi_50_very_dirty(self):
        assert assign_grade(50.0) == "Very Dirty"

    # ── Lower boundaries (inclusive) ─────────────────────────────────────────

    def test_gdi_0_exactly_very_clean(self):
        """GDI = 0.0 (zero items) must be Very Clean."""
        assert assign_grade(0.0) == "Very Clean"

    def test_gdi_2_exactly_clean(self):
        """GDI = 2.0 is the start of Clean, NOT Very Clean."""
        assert assign_grade(2.0) == "Clean"

    def test_gdi_5_exactly_moderate(self):
        """GDI = 5.0 is the start of Moderate, NOT Clean."""
        assert assign_grade(5.0) == "Moderate"

    def test_gdi_10_exactly_dirty(self):
        """GDI = 10.0 is the start of Dirty, NOT Moderate."""
        assert assign_grade(10.0) == "Dirty"

    def test_gdi_20_exactly_very_dirty(self):
        """GDI = 20.0 is the start of Very Dirty, NOT Dirty."""
        assert assign_grade(20.0) == "Very Dirty"

    # ── Just below each upper boundary (still in lower band) ─────────────────

    def test_just_below_2(self):
        assert assign_grade(1.9999) == "Very Clean"

    def test_just_below_5(self):
        assert assign_grade(4.9999) == "Clean"

    def test_just_below_10(self):
        assert assign_grade(9.9999) == "Moderate"

    def test_just_below_20(self):
        assert assign_grade(19.9999) == "Dirty"

    # ── Just above each lower boundary (in upper band) ───────────────────────

    def test_just_above_2(self):
        assert assign_grade(2.0001) == "Clean"

    def test_just_above_5(self):
        assert assign_grade(5.0001) == "Moderate"

    def test_just_above_10(self):
        assert assign_grade(10.0001) == "Dirty"

    def test_just_above_20(self):
        assert assign_grade(20.0001) == "Very Dirty"

    # ── Error cases ──────────────────────────────────────────────────────────

    def test_negative_gdi_raises(self):
        with pytest.raises(ValueError, match="negative"):
            assign_grade(-0.001)

    def test_inf_raises(self):
        with pytest.raises(ValueError, match="finite"):
            assign_grade(math.inf)

    def test_nan_raises(self):
        with pytest.raises(ValueError, match="finite"):
            assign_grade(math.nan)


# ===========================================================================
# calculate_gdi — specification example and full pipeline
# ===========================================================================

class TestCalculateGDI:
    def test_specification_example(self):
        """
        Project spec example:
            L=100 m, W=2 m → A=200 m²
            N=60 → GDI = (60/200)×20 = 6.0 → Moderate
        """
        result = calculate_gdi("seg_spec", 60, 100.0, 2.0)
        assert result.area_m2 == pytest.approx(200.0)
        assert result.gdi == pytest.approx(6.0)
        assert result.grade == "Moderate"

    def test_zero_items_zero_gdi(self):
        """N=0 should give GDI=0.0 and grade Very Clean."""
        result = calculate_gdi("seg_empty", 0, 100.0, 2.0)
        assert result.gdi == pytest.approx(0.0)
        assert result.grade == "Very Clean"

    def test_result_fields_populated(self):
        result = calculate_gdi("seg_001", 10, 50.0, 2.0)
        assert result.segment_id == "seg_001"
        assert result.item_count == 10
        assert result.segment_length_m == pytest.approx(50.0)
        assert result.strip_width_m == pytest.approx(2.0)
        assert result.area_m2 == pytest.approx(100.0)
        assert result.normalization_factor == pytest.approx(20.0)

    def test_custom_normalization_factor(self):
        """Changing K changes the GDI proportionally."""
        result = calculate_gdi("seg_k", 60, 100.0, 2.0, normalization_factor=10.0)
        assert result.gdi == pytest.approx(3.0)   # (60/200)*10 = 3.0

    def test_grade_boundary_exactly_at_5(self):
        """Boundary: N such that GDI = exactly 5.0 → Moderate."""
        # GDI = (N / (100×2)) × 20 = 5  →  N = 50
        result = calculate_gdi("seg_boundary", 50, 100.0, 2.0)
        assert result.gdi == pytest.approx(5.0)
        assert result.grade == "Moderate"

    def test_grade_boundary_exactly_at_2(self):
        """GDI = 2.0 exactly → Clean."""
        # N = 20, L=100, W=2: (20/200)*20 = 2.0
        result = calculate_gdi("seg_2", 20, 100.0, 2.0)
        assert result.gdi == pytest.approx(2.0)
        assert result.grade == "Clean"

    def test_grade_boundary_exactly_at_10(self):
        """GDI = 10.0 exactly → Dirty."""
        # N = 100, L=100, W=2: (100/200)*20 = 10.0
        result = calculate_gdi("seg_10", 100, 100.0, 2.0)
        assert result.gdi == pytest.approx(10.0)
        assert result.grade == "Dirty"

    def test_grade_boundary_exactly_at_20(self):
        """GDI = 20.0 exactly → Very Dirty."""
        # N = 200, L=100, W=2: (200/200)*20 = 20.0
        result = calculate_gdi("seg_20", 200, 100.0, 2.0)
        assert result.gdi == pytest.approx(20.0)
        assert result.grade == "Very Dirty"

    def test_very_dirty_large_count(self):
        result = calculate_gdi("seg_dirty", 500, 100.0, 2.0)
        assert result.gdi > 20.0
        assert result.grade == "Very Dirty"

    # ── Error cases ──────────────────────────────────────────────────────────

    def test_negative_item_count_raises(self):
        with pytest.raises(ValueError, match="negative"):
            calculate_gdi("seg", -1, 100.0, 2.0)

    def test_float_item_count_raises(self):
        with pytest.raises(ValueError, match="integer"):
            calculate_gdi("seg", 10.5, 100.0, 2.0)  # type: ignore[arg-type]

    def test_bool_item_count_raises(self):
        """True is a bool and must NOT be accepted as an int item_count."""
        with pytest.raises(ValueError, match="integer"):
            calculate_gdi("seg", True, 100.0, 2.0)  # type: ignore[arg-type]

    def test_empty_segment_id_raises(self):
        with pytest.raises(ValueError, match="segment_id"):
            calculate_gdi("", 10, 100.0, 2.0)

    def test_whitespace_segment_id_raises(self):
        with pytest.raises(ValueError, match="segment_id"):
            calculate_gdi("   ", 10, 100.0, 2.0)

    def test_zero_length_raises(self):
        with pytest.raises(ValueError):
            calculate_gdi("seg", 10, 0.0, 2.0)

    def test_negative_width_raises(self):
        with pytest.raises(ValueError):
            calculate_gdi("seg", 10, 100.0, -2.0)


# ===========================================================================
# calculate_gdi_batch
# ===========================================================================

class TestCalculateGDIBatch:
    SEGMENTS = [
        {"segment_id": "A", "item_count": 5,  "length_m": 100.0},   # GDI=0.5  Very Clean
        {"segment_id": "B", "item_count": 30, "length_m": 100.0},   # GDI=3.0  Clean
        {"segment_id": "C", "item_count": 60, "length_m": 100.0},   # GDI=6.0  Moderate
        {"segment_id": "D", "item_count": 120,"length_m": 100.0},   # GDI=12.0 Dirty
        {"segment_id": "E", "item_count": 250,"length_m": 100.0},   # GDI=25.0 Very Dirty
    ]

    def test_batch_count(self):
        results = calculate_gdi_batch(self.SEGMENTS, strip_width_m=2.0)
        assert len(results) == 5

    def test_batch_grades(self):
        results = calculate_gdi_batch(self.SEGMENTS, strip_width_m=2.0)
        grades = [r.grade for r in results]
        assert grades == ["Very Clean", "Clean", "Moderate", "Dirty", "Very Dirty"]

    def test_batch_empty_list(self):
        results = calculate_gdi_batch([], strip_width_m=2.0)
        assert results == []

    def test_batch_preserves_order(self):
        results = calculate_gdi_batch(self.SEGMENTS, strip_width_m=2.0)
        ids = [r.segment_id for r in results]
        assert ids == ["A", "B", "C", "D", "E"]


# ===========================================================================
# GDIResult is immutable
# ===========================================================================

class TestGDIResultImmutability:
    def test_frozen_dataclass(self):
        result = calculate_gdi("seg_frozen", 60, 100.0, 2.0)
        with pytest.raises(Exception):  # FrozenInstanceError
            result.gdi = 999.0  # type: ignore[misc]


# ===========================================================================
# Custom grade bands
# ===========================================================================

class TestCustomGradeBands:
    CUSTOM_BANDS = [
        GradeBand("Low",    0.0,  3.0),
        GradeBand("Medium", 3.0, 15.0),
        GradeBand("High",  15.0, math.inf),
    ]

    def test_custom_band_low(self):
        assert assign_grade(1.0, self.CUSTOM_BANDS) == "Low"

    def test_custom_band_medium(self):
        assert assign_grade(3.0, self.CUSTOM_BANDS) == "Medium"

    def test_custom_band_high(self):
        assert assign_grade(15.0, self.CUSTOM_BANDS) == "High"

    def test_calculate_gdi_uses_custom_bands(self):
        result = calculate_gdi("seg_custom", 60, 100.0, 2.0,
                               grade_bands=self.CUSTOM_BANDS)
        assert result.grade == "Medium"   # GDI=6.0 → Medium in custom bands


# ===========================================================================
# DEFAULT_GRADE_BANDS structure
# ===========================================================================

class TestDefaultGradeBands:
    def test_five_bands_defined(self):
        assert len(DEFAULT_GRADE_BANDS) == 5

    def test_bands_cover_zero(self):
        """GDI=0 must match exactly one band."""
        matches = [b for b in DEFAULT_GRADE_BANDS if b.contains(0.0)]
        assert len(matches) == 1

    def test_no_gaps_between_bands(self):
        """Upper bound of band N must equal lower bound of band N+1."""
        for i in range(len(DEFAULT_GRADE_BANDS) - 1):
            assert DEFAULT_GRADE_BANDS[i].max_gdi == DEFAULT_GRADE_BANDS[i + 1].min_gdi

    def test_last_band_is_open(self):
        assert DEFAULT_GRADE_BANDS[-1].max_gdi == math.inf

    def test_first_band_starts_at_zero(self):
        assert DEFAULT_GRADE_BANDS[0].min_gdi == 0.0

    def test_no_gdi_matches_two_bands(self):
        """No GDI value should fall into more than one band."""
        test_values = [0.0, 1.0, 2.0, 2.001, 4.999, 5.0, 9.999, 10.0, 19.999, 20.0, 100.0]
        for gdi in test_values:
            matches = [b for b in DEFAULT_GRADE_BANDS if b.contains(gdi)]
            assert len(matches) == 1, (
                f"GDI={gdi} matched {len(matches)} bands: "
                f"{[b.label for b in matches]}"
            )
