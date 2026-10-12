# Roadside Waste Training Dataset Plan

## Objective

The current model is based on generic COCO proxies and cannot reliably detect real roadside litter patterns in Indian urban conditions. The custom model should learn specific waste classes observed in roadside environments, including mixed waste bags, wet waste, dry packaging, and e-waste.

## 1. Data collection strategy

### Capture pipeline

- Collect images from multiple roadside conditions:
  - gutters
  - footpaths
  - drains and culverts
  - junctions and bus stops
  - litter hotspots and informal dumping zones
- Capture photos under different conditions:
  - morning and evening light
  - wet vs. dry conditions
  - low-angle street-camera views
  - crowded and sparse scenes
  - daylight and shaded areas

### Minimum collection target

- 2,000–5,000 labeled roadside images for a first production model
- at least 500–1,000 images from high-priority hotspots
- include repeated scenes with different lighting and perspective

## 2. Waste taxonomy

Use a project-specific class list instead of generic COCO classes.

Recommended classes:

- dry_waste
- wet_waste
- e_waste
- plastic_bag
- plastic_bottle
- paper_packaging
- food_waste
- mixed_waste_pile
- trash_bin
- construction_debris

## 3. Annotation standards

- Annotate every visible waste instance that is clearly separable.
- Use tight bounding boxes around the actual object.
- For piles, annotate the bundle or cluster as a single waste-pile object when it is visually distinct.
- Keep class names consistent across the entire dataset.
- Maintain a label validation pass before training.

## 4. Labeling workflow

1. Collect and organize files by location and condition.
2. Split into train/val/test sets by location, not random frame sampling, to avoid leakage.
3. Use a 70/20/10 split or 80/10/10 depending on total size.
4. Keep all images from the same hotspot in only one split.
5. Validate class balance before training.

## 5. Data augmentation

Apply augmentation to improve street-scene robustness:

- brightness/contrast changes
- blur and motion effects
- slight rotation and perspective shifts
- scaling and cropping
- rainy and low-light simulation

## 6. Training approach

### Recommended model

- YOLO11n for quick local baseline
- YOLO11s or YOLO11m for improved street-scene accuracy on GPU systems

### Training workflow

- Start with pretrained weights for fast convergence
- Re-train on roadside data with the custom class taxonomy
- Keep a validation set for class-wise mAP and recall tracking
- Monitor confusion between dry waste, wet waste, and e-waste classes

## 7. Evaluation metrics

Track:

- precision
- recall
- mAP50
- mAP50-95
- class-wise accuracy by waste category
- false positives on bins, people, vehicles, and background objects

## 8. Production readiness gate

Do not ship the model until:

- dry waste recall is stable on roadway images
- wet waste and pile detection are acceptable
- e-waste objects are recognizable
- false positives on pedestrians, vehicles, and infrastructure are below target

## 9. Backup strategy if full custom data is not ready yet

Use the current COCO-proxy pipeline only as a temporary fallback, but include:

- expanded class mapping for plastic bags, piles, and mixed waste
- higher priority scoring for e-waste and wet waste
- manual review of outputs in hotspot zones
- periodic retraining once new roadside-labeled data is collected

## 10. Recommended next milestone

Build a first annotated roadside dataset of at least 1,000 labeled images, then train a baseline model. Use that model to generate error cases, refine labels, and iterate until the class balance and recall are strong enough for civic use.
