# GDI Definition, Formula, Assumptions, and Grade Bands

## Formula

```
GDI = (N / A) × K
```

| Symbol | Meaning | Units | Default |
|--------|---------|-------|---------|
| `N` | Estimated number of **unique** garbage items in the segment | count | — |
| `A` | Surveyed area = L × W | m² | — |
| `L` | Segment length | m | 100.0 (configurable) |
| `W` | Roadside strip width | m | 2.0 (configurable) |
| `K` | Normalisation factor | dimensionless | 20 |

## Worked Example (from project specification)

- L = 100 m, W = 2 m → A = 200 m²
- N = 60 unique items
- GDI = (60 / 200) × 20 = **6.0**
- Grade: **Moderate**

## Grade Bands

Boundary rule: **lower bound inclusive, upper bound exclusive**.  
A GDI of exactly 5.0 is **Moderate**, not Clean.

| Band | GDI Range | Notes |
|------|-----------|-------|
| Very Clean | [0, 2) | |
| Clean | [2, 5) | |
| Moderate | [5, 10) | |
| Dirty | [10, 20) | |
| Very Dirty | [20, ∞) | |

> **Status: Provisional.**  
> These thresholds are adapted from the Clean Coast Index (beach litter standard) and have **not** been validated for Indian urban roads.  
> All grades must be labelled "provisional" in the dashboard and report until the validation procedure in `docs/validation_plan.md` is completed.

## Documented Assumptions

1. **Strip width W is a configurable constant** — it does not vary per frame. In reality, W depends on the camera's field of view, mounting height, angle, and lens. A fixed W is acceptable for a student project, but must be noted as an approximation. Calibrate W per camera setup before making quantitative claims.

2. **N counts unique items** — the same physical garbage object must not be counted more than once across multiple video frames. The chosen deduplication method (fixed-interval sampling in Phase 0; object tracking in Phase 4) is documented in `docs/architecture.md §6` and its limitations are stated explicitly.

3. **Normalisation factor K = 20** — chosen to produce a range of 0–20 for a notional "moderately dirty" area (analogous to the Clean Coast Index scale). This is a design choice, not a physically derived constant.

4. **Segment boundary is fixed** — segments are defined by GPS coordinates or by a fixed distance driven. Items counted in one segment are not re-counted in the next.

5. **GDI represents surface density** — it does not account for item size, hazard level, or depth of litter.

## What GDI Does NOT Measure

- Hazardousness or toxicity of litter.
- Underground, submerged, or concealed litter.
- Litter beyond the surveyed strip width.
- Litter categories not covered by the detector's class list.

## Citation for Grade Band Source

> Tudor, D. T., & Williams, A. T. (2004). *Development of a 'best practice' methodology for the collection and analysis of litter on beaches.* Journal of Coastal Conservation, 10(1), 109–116.

The Clean Coast Index (CCI) originally defined beach litter bands. This project adapts the structure of the CCI for road segments; the specific thresholds above have been re-set and must be validated independently.
