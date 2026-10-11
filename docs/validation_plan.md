# GDI Validation Plan

**Status: Planned — to be executed in Phase 4.**

---

## Objective

Validate that the Automated Garbage Density Index (GDI) correlates with
independent human assessments of roadside cleanliness.

## 1. Object Detection Evaluation

Run on held-out **test routes only** (never seen during training).

| Metric | Tool | Notes |
|--------|------|-------|
| Precision | Ultralytics `val()` | |
| Recall | Ultralytics `val()` | |
| F1 score | Derived | |
| mAP@0.5 | Ultralytics `val()` | Primary detection metric |
| mAP@0.5:0.95 | Ultralytics `val()` | Stricter localisation |
| Inference speed (FPS) | Measured on target hardware | Report CPU and GPU separately |

Results must be presented in a table. Do not report only the best number.
Report per-class AP where class counts permit.

## 2. Manual Count Comparison

On a **subset of ≥5 segments**:

1. A human observer manually counts every visible garbage item in the surveyed strip.
2. The automated system counts items on the same segment (same video/images).
3. Compare: automated count vs. manual count.
4. Compute: Mean Absolute Error (MAE), Mean Absolute Percentage Error (MAPE).
5. Produce a scatter plot: automated count (y-axis) vs. manual count (x-axis).

Expected result range: automated count will likely be **lower** than manual count due to:
- Items obscured by vegetation or shadows.
- Small items below the detector's minimum size.
- Classes not covered by the model.

Document the systematic direction of the error, not just the magnitude.

## 3. Human GDI Rating

On the same subset of segments:

1. **Three independent raters** assess each segment video/photo strip.
2. Each rater assigns a cleanliness grade: Very Clean / Clean / Moderate / Dirty / Very Dirty.
3. Raters are shown the grade band descriptions but **not** the computed GDI score.

Agreement metrics:
- **Fleiss' Kappa** for inter-rater agreement among the three human raters.
- **Percentage agreement** between computed GDI grade and majority human grade.
- **Agreement within one grade** (e.g. if human says "Dirty", automated "Very Dirty" counts as one-grade disagreement).
- **Spearman rank correlation** between computed GDI and mean human severity rank.

## 4. Disagreement Analysis

For every segment where the automated grade differs from the majority human grade by ≥2 bands:

- Examine the video frames manually.
- Identify the most likely cause: false positives, missed detections, occlusion, class mapping error, etc.
- Document findings in a table.

## 5. Reporting Standards

- All results labelled as: **Actual measurement** / **Planned experiment** / **Illustrative example**.
- Never report a result before it has been measured.
- If the detector performs poorly (mAP < 0.3), report this honestly and investigate causes before proceeding to GDI reporting.

## 6. Grade Threshold Recalibration

Thresholds may be revised only if:

1. A documented validation experiment shows a systematic bias.
2. The revision rationale is written up in this file.
3. All unit tests in `tests/test_gdi_calculator.py` are updated to match.
4. The change is committed with a message explaining the rationale.

**Do not change thresholds to make the results look better.**
