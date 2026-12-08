"""
gdi_calculator.py
=================
Module 8 — GDI formula, segment reporting, grade assignment, and validation.

Measurement architecture (revised 2026-10-12)
----------------------------------------------
Each road segment produces a SegmentReport containing:

  PRIMARY MEASUREMENT:
    individual_litter_density = individual_item_count / area  (items/m²)

  SECONDARY MEASUREMENT:
    pile_count  — number of accumulated waste piles (reported, not added to N)
    trash_bin_present — boolean (infrastructure context)

  DERIVED DISPLAY SCORE:
    GDI = (individual_item_count / area) × K
    grade = provisional band from GDI

  The GDI score and grade are convenience outputs for the dashboard.
  They are NOT the primary scientific measurement.
  Grade thresholds are provisional and must not be treated as validated
  until the procedure in docs/validation_plan.md is completed.

GDI formula
-----------
    GDI = (N / A) × K

where:
    N   = individual_item_count  (unique individual litter items ONLY — not piles)
    A   = surveyed area = L × W  (m²)
    L   = segment length  (m)
    W   = roadside strip width  (m)
    K   = normalisation factor  (default: 20)

Grade bands (provisional — adapted from the Clean Coast Index):
    [0,  2)  → "Very Clean"
    [2,  5)  → "Clean"
    [5, 10)  → "Moderate"
    [10, 20) → "Dirty"
    [20, ∞)  → "Very Dirty"

Boundary rule: lower bound INCLUSIVE, upper bound EXCLUSIVE.
    GDI = 5.0  → "Moderate"  (NOT "Clean")
    GDI = 0.0  → "Very Clean"
    GDI = 20.0 → "Very Dirty"

Assumptions documented in docs/gdi_definition.md.
Do NOT change the formula or thresholds without updating the documentation
and rerunning the validation procedure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GradeBand:
    """A single grade band with a label and half-open interval [min, max)."""

    label: str
    min_gdi: float          # inclusive lower bound
    max_gdi: float          # exclusive upper bound  (math.inf for the last band)

    def contains(self, gdi: float) -> bool:
        """Return True if *gdi* falls within this band [min, max)."""
        return self.min_gdi <= gdi < self.max_gdi


@dataclass(frozen=True)
class GDIResult:
    """The full result of a single GDI calculation (backward-compatible)."""

    segment_id: str
    item_count: int          # N — unique individual garbage items counted
    segment_length_m: float  # L
    strip_width_m: float     # W
    area_m2: float           # A = L × W
    gdi: float               # computed GDI score
    grade: str               # cleanliness grade label
    normalization_factor: float  # K (default 20)


@dataclass(frozen=True)
class SegmentReport:
    """
    Complete measurement report for a road segment.

    Contains three layers of information:
    1. Primary: raw individual litter density
    2. Secondary: pile count and trash-bin presence
    3. Derived: GDI score and provisional grade
    """

    # --- Identity ---
    segment_id: str

    # --- Geometry ---
    segment_length_m: float     # L
    strip_width_m: float        # W
    area_m2: float              # A = L × W

    # --- Primary measurement ---
    individual_item_count: int  # N — unique individual litter items (excl. piles)
    individual_litter_density: float  # items/m²

    # --- Secondary measurements ---
    pile_count: int             # accumulated waste piles (NOT added to N)
    trash_bin_present: bool     # infrastructure context (NOT litter)

    # --- Derived display score (provisional) ---
    gdi: float                  # (N / A) × K
    grade: str                  # provisional cleanliness grade
    normalization_factor: float  # K (default 20)

    # Optional CRI enrichment. Existing callers remain valid.
    cri: float = 0.0
    cri_band: str = "Low"
    degradable_count: int = 0
    non_degradable_count: int = 0


# ---------------------------------------------------------------------------
# Default grade bands — matches docs/gdi_definition.md
# ---------------------------------------------------------------------------

DEFAULT_GRADE_BANDS: list[GradeBand] = [
    GradeBand(label="Very Clean", min_gdi=0.0,       max_gdi=2.0),
    GradeBand(label="Clean",      min_gdi=2.0,       max_gdi=5.0),
    GradeBand(label="Moderate",   min_gdi=5.0,       max_gdi=10.0),
    GradeBand(label="Dirty",      min_gdi=10.0,      max_gdi=20.0),
    GradeBand(label="Very Dirty", min_gdi=20.0,      max_gdi=math.inf),
]


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def compute_area(segment_length_m: float, strip_width_m: float) -> float:
    """
    Return the surveyed area of a road segment in square metres.

    Parameters
    ----------
    segment_length_m : float
        Length of the road segment in metres.  Must be > 0.
    strip_width_m : float
        Width of the surveyed roadside strip in metres.  Must be > 0.

    Returns
    -------
    float
        Area in m²  (= segment_length_m × strip_width_m).

    Raises
    ------
    ValueError
        If either dimension is not a positive finite number.
    """
    _validate_positive_finite(segment_length_m, "segment_length_m")
    _validate_positive_finite(strip_width_m, "strip_width_m")
    return segment_length_m * strip_width_m


def assign_grade(
    gdi: float,
    grade_bands: Optional[list[GradeBand]] = None,
) -> str:
    """
    Return the cleanliness grade label for a given GDI score.

    Bands are evaluated in order.  The first band whose [min, max) interval
    contains *gdi* is returned.  The last band has max = +inf, so every
    non-negative finite GDI value is covered.

    Parameters
    ----------
    gdi : float
        A non-negative GDI score.
    grade_bands : list[GradeBand], optional
        Custom grade bands.  Defaults to DEFAULT_GRADE_BANDS.

    Returns
    -------
    str
        Grade label (e.g. "Moderate").

    Raises
    ------
    ValueError
        If *gdi* is negative or not finite, or if no band matches.
    """
    if not math.isfinite(gdi):
        raise ValueError(f"GDI must be a finite number; got {gdi!r}.")
    if gdi < 0:
        raise ValueError(f"GDI cannot be negative; got {gdi}.")

    bands = grade_bands if grade_bands is not None else DEFAULT_GRADE_BANDS

    for band in bands:
        if band.contains(gdi):
            return band.label

    # Defensive fallback — should never be reached with valid band definitions
    raise ValueError(
        f"No grade band matched GDI={gdi}.  Check that grade bands cover [0, +inf)."
    )


def calculate_gdi(
    segment_id: str,
    item_count: int,
    segment_length_m: float,
    strip_width_m: float,
    normalization_factor: float = 20.0,
    grade_bands: Optional[list[GradeBand]] = None,
) -> GDIResult:
    """
    Compute the Garbage Density Index for a single road segment.

    This is the original simple interface.  For full reporting including
    pile counts and trash-bin presence, use calculate_segment_report().

    Formula:  GDI = (N / A) × K    where  A = L × W

    Parameters
    ----------
    segment_id : str
        Unique identifier for the road segment.
    item_count : int
        Estimated number of unique individual garbage items (N).  Must be >= 0.
        Do NOT include piles — use calculate_segment_report() for that.
    segment_length_m : float
        Length of the road segment in metres (L).  Must be > 0.
    strip_width_m : float
        Surveyed roadside strip width in metres (W).  Must be > 0.
    normalization_factor : float
        Scalar multiplier K.  Default is 20 per project specification.
    grade_bands : list[GradeBand], optional
        Custom grade bands.  Defaults to DEFAULT_GRADE_BANDS.

    Returns
    -------
    GDIResult
        Dataclass containing all inputs, computed GDI, and grade label.

    Raises
    ------
    ValueError
        If any input fails validation.

    Examples
    --------
    >>> result = calculate_gdi("seg_001", 60, 100.0, 2.0)
    >>> result.gdi
    6.0
    >>> result.grade
    'Moderate'
    """
    # --- Input validation ---
    _validate_segment_id(segment_id)
    _validate_item_count(item_count, "item_count")
    _validate_positive_finite(normalization_factor, "normalization_factor")

    # --- Computation ---
    area = compute_area(segment_length_m, strip_width_m)
    gdi = (item_count / area) * normalization_factor
    grade = assign_grade(gdi, grade_bands)

    return GDIResult(
        segment_id=segment_id,
        item_count=item_count,
        segment_length_m=segment_length_m,
        strip_width_m=strip_width_m,
        area_m2=area,
        gdi=gdi,
        grade=grade,
        normalization_factor=normalization_factor,
    )


def calculate_segment_report(
    segment_id: str,
    individual_item_count: int,
    pile_count: int,
    trash_bin_count: int,
    segment_length_m: float,
    strip_width_m: float,
    normalization_factor: float = 20.0,
    grade_bands: Optional[list[GradeBand]] = None,
    item_counts: Optional[dict[str, int]] = None,
) -> SegmentReport:
    """
    Compute the full segment report including GDI and contextual indicators.

    This is the recommended interface.  It separates:
    - Individual litter items → counted in GDI (N)
    - Piles → reported separately (NOT counted in N)
    - Trash bins → reported as presence/absence (NOT litter)

    Parameters
    ----------
    segment_id : str
        Unique identifier for the road segment.
    individual_item_count : int
        Number of unique individual litter items (N).  Must be >= 0.
    pile_count : int
        Number of accumulated waste piles detected.  Must be >= 0.
    trash_bin_count : int
        Number of trash bins detected.  Must be >= 0.
    segment_length_m : float
        Segment length in metres (L).  Must be > 0.
    strip_width_m : float
        Surveyed strip width in metres (W).  Must be > 0.
    normalization_factor : float
        GDI scalar multiplier K.  Default 20.
    grade_bands : list[GradeBand], optional
        Custom grade bands.

    Returns
    -------
    SegmentReport
        Complete report with primary density, secondary indicators,
        and derived GDI score + grade.

    Examples
    --------
    >>> r = calculate_segment_report("seg_A", 34, 2, 1, 100.0, 2.0)
    >>> r.individual_litter_density
    0.17
    >>> r.gdi
    3.4
    >>> r.grade
    'Clean'
    >>> r.pile_count
    2
    >>> r.trash_bin_present
    True
    """
    # --- Input validation ---
    _validate_segment_id(segment_id)
    _validate_item_count(individual_item_count, "individual_item_count")
    _validate_item_count(pile_count, "pile_count")
    _validate_item_count(trash_bin_count, "trash_bin_count")
    _validate_positive_finite(normalization_factor, "normalization_factor")

    # --- Computation ---
    area = compute_area(segment_length_m, strip_width_m)
    density = individual_item_count / area
    gdi = density * normalization_factor
    grade = assign_grade(gdi, grade_bands)

    cri = 0.0
    cri_band = "Low"
    degradable_count = non_degradable_count = 0
    if item_counts is not None:
        try:
            from .cri_calculator import calculate_cri
        except ImportError:
            from cri_calculator import calculate_cri
        cri_result = calculate_cri(item_counts, area)
        cri = cri_result.cri
        cri_band = cri_result.band
        degradable_count = cri_result.degradable_count
        non_degradable_count = cri_result.non_degradable_count

    return SegmentReport(
        segment_id=segment_id,
        segment_length_m=segment_length_m,
        strip_width_m=strip_width_m,
        area_m2=area,
        individual_item_count=individual_item_count,
        individual_litter_density=density,
        pile_count=pile_count,
        trash_bin_present=trash_bin_count > 0,
        gdi=gdi,
        grade=grade,
        normalization_factor=normalization_factor,
        cri=cri,
        cri_band=cri_band,
        degradable_count=degradable_count,
        non_degradable_count=non_degradable_count,
    )


def calculate_gdi_batch(
    segments: list[dict],
    strip_width_m: float,
    normalization_factor: float = 20.0,
    grade_bands: Optional[list[GradeBand]] = None,
) -> list[GDIResult]:
    """
    Compute GDI for a list of segments (backward-compatible batch interface).

    Parameters
    ----------
    segments : list[dict]
        Each dict must contain:
            - "segment_id"  : str
            - "item_count"  : int
            - "length_m"    : float
    strip_width_m : float
        Uniform strip width applied to all segments.
    normalization_factor : float
        Scalar multiplier K.
    grade_bands : list[GradeBand], optional
        Custom grade bands.

    Returns
    -------
    list[GDIResult]
        One result per segment, in input order.
    """
    results = []
    for seg in segments:
        result = calculate_gdi(
            segment_id=seg["segment_id"],
            item_count=seg["item_count"],
            segment_length_m=seg["length_m"],
            strip_width_m=strip_width_m,
            normalization_factor=normalization_factor,
            grade_bands=grade_bands,
        )
        results.append(result)
    return results


def calculate_segment_report_batch(
    segments: list[dict],
    strip_width_m: float,
    normalization_factor: float = 20.0,
    grade_bands: Optional[list[GradeBand]] = None,
) -> list[SegmentReport]:
    """
    Compute full segment reports for a list of segments.

    Parameters
    ----------
    segments : list[dict]
        Each dict must contain:
            - "segment_id"           : str
            - "individual_item_count": int
            - "pile_count"           : int
            - "trash_bin_count"      : int
            - "length_m"             : float
    strip_width_m : float
    normalization_factor : float
    grade_bands : list[GradeBand], optional

    Returns
    -------
    list[SegmentReport]
    """
    results = []
    for seg in segments:
        r = calculate_segment_report(
            segment_id=seg["segment_id"],
            individual_item_count=seg["individual_item_count"],
            pile_count=seg["pile_count"],
            trash_bin_count=seg["trash_bin_count"],
            segment_length_m=seg["length_m"],
            strip_width_m=strip_width_m,
            normalization_factor=normalization_factor,
            grade_bands=grade_bands,
        )
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _validate_segment_id(segment_id: str) -> None:
    """Raise ValueError if segment_id is not a non-empty string."""
    if not isinstance(segment_id, str) or not segment_id.strip():
        raise ValueError("segment_id must be a non-empty string.")


def _validate_item_count(value: int, name: str) -> None:
    """Raise ValueError if value is not a non-negative integer."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"{name} must be a non-negative integer; got {type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"{name} cannot be negative; got {value}.")


def _validate_positive_finite(value: float, name: str) -> None:
    """Raise ValueError if *value* is not a positive finite number."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number; got {type(value).__name__}.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value}.")
