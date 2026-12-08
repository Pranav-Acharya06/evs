"""
detector.py
===========
Module 5 — YOLO11 inference wrapper.

Runs object detection on a single image (file path or NumPy array) and returns
a list of Detection objects.  Uses Ultralytics YOLO under the hood.

Usage
-----
    from src.detector import Detector, Detection
    from src.config_loader import load_config

    cfg = load_config()
    detector = Detector(cfg.detector)

    detections = detector.run("path/to/image.jpg")
    for det in detections:
        print(det.class_name, det.confidence, det.bbox_xyxy)

Design constraints (see docs/architecture.md)
---------------------------------------------
- CPU-first: device defaults to "cpu".
- No imports from modules 6–12.
- YOLO11n COCO pretrained weights download automatically on first use.
- The COCO class filter maps COCO garbage-adjacent classes to a unified label.
  These are imperfect proxies until domain-specific weights are trained.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# COCO classes that are relevant to roadside garbage detection.
# These are imperfect proxies — COCO was not annotated for roadside litter.
# The mapping will be replaced once domain-specific weights are trained.
# ---------------------------------------------------------------------------
# Key: COCO class name  →  Value: unified project class name
_COCO_GARBAGE_MAP: dict[str, str] = {
    "bottle":        "plastic_bottle",
    "wine glass":    "glass_bottle",
    "cup":           "cup",
    "fork":          "utensil",
    "knife":         "utensil",
    "spoon":         "utensil",
    "bowl":          "container",
    "banana":        "food_waste",
    "apple":         "food_waste",
    "orange":        "food_waste",
    "broccoli":      "food_waste",
    "carrot":        "food_waste",
    "hot dog":       "food_waste",
    "pizza":         "food_waste",
    "sandwich":      "food_waste",
    "donut":         "food_waste",
    "cake":          "food_waste",
    "chair":         "bulk_waste",
    "couch":         "bulk_waste",
    "potted plant":  "organic",
    "bed":           "bulk_waste",
    "dining table":  "bulk_waste",
    "backpack":      "bag",
    "handbag":       "bag",
    "suitcase":      "bag",
    "umbrella":      "other_trash",
    "tie":           "other_trash",
    "clock":         "other_trash",
    "vase":          "container",
    "scissors":      "other_trash",
    "book":          "paper",
    "cell phone":    "other_trash",
    "keyboard":      "other_trash",
    "mouse":         "other_trash",
    "remote":        "other_trash",
    "toothbrush":    "other_trash",
    "hair drier":    "other_trash",
}

# COCO classes that should NEVER be counted as garbage
_COCO_EXCLUDE: set[str] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "frisbee", "skis", "snowboard", "toilet",
    "tv", "laptop", "microwave", "oven", "toaster", "sink",
    "refrigerator",
}


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Detection:
    """A single object detection result."""

    class_id: int           # YOLO class index
    class_name: str         # project-unified class name
    raw_class_name: str     # original COCO / model class name
    confidence: float       # detection confidence [0, 1]
    bbox_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixels
    source_class: str = "coco_proxy"  # "coco_proxy" | "trained"


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class Detector:
    """
    YOLO11 inference wrapper.

    Lazily loads model on first call to ``run()`` so that importing this
    module does not trigger a download.

    Parameters
    ----------
    cfg : DetectorConfig
        Loaded from config_loader.load_config().detector.
    garbage_only : bool
        If True (default), filter out non-garbage COCO classes when using
        pretrained COCO weights.  Set to False when using domain weights.
    """

    def __init__(self, cfg, *, garbage_only: bool = True) -> None:
        self._cfg = cfg
        self._garbage_only = garbage_only
        self._model = None  # lazy init

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        image: Union[str, Path, "np.ndarray"],
        *,
        size: Optional[int] = None,
    ) -> List[Detection]:
        """
        Run inference on a single image.

        Parameters
        ----------
        image : str | Path | np.ndarray
            Image file path or BGR/RGB NumPy array (H×W×3).
        size : int, optional
            Inference resize (shorter side).  Overrides config value.

        Returns
        -------
        List[Detection]
            Detections filtered to garbage-relevant classes (when
            garbage_only=True) and above the configured confidence threshold.
            Empty list if no relevant objects are found.
        """
        model = self._get_model()
        infer_size = size or self._cfg.inference_size if hasattr(self._cfg, 'inference_size') else 640
        # DetectorConfig has inference_size via VideoConfig; fall back to 640
        try:
            infer_size = size or self._cfg.inference_size
        except AttributeError:
            infer_size = size or 640

        logger.debug("Running inference: size=%d conf=%.2f iou=%.2f device=%s",
                     infer_size, self._cfg.confidence_threshold,
                     self._cfg.iou_threshold, self._cfg.device)

        results = model.predict(
            source=str(image) if isinstance(image, (str, Path)) else image,
            imgsz=infer_size,
            conf=self._cfg.confidence_threshold,
            iou=self._cfg.iou_threshold,
            device=self._cfg.device,
            verbose=False,
        )

        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            names = result.names  # dict[int, str]
            boxes = result.boxes
            is_coco_model = len(names) == 80

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                raw_name = names.get(cls_id, f"class_{cls_id}")
                conf = float(boxes.conf[i].item())
                xyxy = tuple(float(v) for v in boxes.xyxy[i].tolist())

                if self._garbage_only and is_coco_model:
                    if raw_name in _COCO_EXCLUDE:
                        continue
                    unified_name = _COCO_GARBAGE_MAP.get(raw_name, raw_name)
                else:
                    unified_name = raw_name

                det = Detection(
                    class_id=cls_id,
                    class_name=unified_name,
                    raw_class_name=raw_name,
                    confidence=conf,
                    bbox_xyxy=xyxy,
                    source_class="coco_proxy" if (self._garbage_only and is_coco_model) else "trained",
                )
                detections.append(det)

        logger.debug("Detected %d objects in image", len(detections))
        return detections

    def run_batch(
        self,
        images: List[Union[str, Path, "np.ndarray"]],
        *,
        size: Optional[int] = None,
    ) -> List[List[Detection]]:
        """
        Run inference on a list of images.

        Returns
        -------
        List[List[Detection]]
            One inner list per input image, preserving order.
        """
        return [self.run(img, size=size) for img in images]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_model(self):
        """Lazily load the YOLO model on first use."""
        if self._model is None:
            # Some managed Windows environments deny Ultralytics access to
            # %APPDATA%\Ultralytics. Keep its settings in the project, which
            # is writable and also makes the local demo self-contained.
            config_dir = Path(__file__).resolve().parent.parent / ".ultralytics"
            config_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
            try:
                from ultralytics import YOLO
            except ImportError as e:
                raise ImportError(
                    "ultralytics is not installed.  Run: pip install ultralytics"
                ) from e

            weights = Path(self._cfg.weights_path)
            if not weights.is_absolute():
                project_root = Path(__file__).resolve().parent.parent
                candidate = project_root / weights
                legacy = project_root / "weights" / "runs" / "litter_v1" / "weights" / "best.pt"
                weights = candidate if candidate.exists() else legacy if legacy.exists() else candidate
            logger.info("Loading YOLO model: %s (device=%s)", weights, self._cfg.device)
            self._model = YOLO(weights)
        return self._model

    def warm_up(self) -> None:
        """
        Pre-load the model so the first inference call is not slow.
        Call this once at application start if latency matters.
        """
        self._get_model()
        logger.info("Detector warmed up.")

    @property
    def is_loaded(self) -> bool:
        """True if the model has been loaded into memory."""
        return self._model is not None


# ---------------------------------------------------------------------------
# Convenience factory (uses config defaults)
# ---------------------------------------------------------------------------

def build_detector(config_path: Optional[Union[str, Path]] = None) -> Detector:
    """
    Build a Detector from the project config.

    Parameters
    ----------
    config_path : str | Path, optional
        Path to YAML config.  Defaults to config/default.yaml.

    Returns
    -------
    Detector
        Ready-to-use detector instance (model not yet loaded).
    """
    from src.config_loader import load_config
    cfg = load_config(config_path)
    return Detector(cfg.detector)
