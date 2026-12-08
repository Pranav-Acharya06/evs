"""
video_processor.py
==================
Module 4 — Frame extraction, sampling, and OpenCV utilities.

Handles reading from video files or directories of images, applying a
configurable sampling strategy, and yielding frames ready for inference.

Usage
-----
    from src.video_processor import VideoProcessor, FrameSample
    from src.config_loader import load_config

    cfg = load_config()
    vp = VideoProcessor(cfg.video)

    # From a video file
    for sample in vp.sample_video("path/to/video.mp4"):
        print(sample.frame_index, sample.timestamp_s)

    # From an image directory
    for sample in vp.sample_image_dir("path/to/images/"):
        print(sample.frame_index, sample.image_path)

Design constraints (see docs/architecture.md)
---------------------------------------------
- CPU-only: no GPU calls.
- No imports from modules 5–12.
- Uses pathlib.Path throughout (no hardcoded paths).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Iterator, List, Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Supported image extensions for directory sampling
_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
)


def blur_faces_and_plates(image: np.ndarray) -> np.ndarray:
    """Blur likely faces and licence plates before civic evidence is stored.

    Haar cascades are bundled with OpenCV, so this remains CPU-only and has no
    effect on the existing sampling pipeline unless explicitly called.
    """
    result = image.copy()
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    classifiers = [
        (cv2.data.haarcascades + "haarcascade_frontalface_default.xml", 1.1, 5),
        (cv2.data.haarcascades + "haarcascade_russian_plate_number.xml", 1.08, 4),
    ]
    for cascade_path, scale, neighbours in classifiers:
        classifier = cv2.CascadeClassifier(cascade_path)
        if classifier.empty():
            continue
        for x, y, width, height in classifier.detectMultiScale(gray, scale, neighbours):
            region = result[y:y + height, x:x + width]
            if region.size:
                result[y:y + height, x:x + width] = cv2.GaussianBlur(region, (31, 31), 0)
    return result


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FrameSample:
    """A single sampled frame with associated metadata."""

    frame_index: int            # zero-based index of this frame in the source
    sample_index: int           # zero-based index among sampled frames
    image: np.ndarray           # BGR image array (H × W × 3)
    timestamp_s: Optional[float] = None   # seconds from start (video only)
    image_path: Optional[Path] = None     # source path (image-dir mode only)
    segment_hint: Optional[int] = None    # rough segment number from GPS (if available)


@dataclass
class VideoStats:
    """Metadata about a processed video or image directory."""

    source: str
    total_frames: int
    sampled_frames: int
    fps: Optional[float]
    duration_s: Optional[float]
    width: int
    height: int


# ---------------------------------------------------------------------------
# VideoProcessor
# ---------------------------------------------------------------------------

class VideoProcessor:
    """
    Frame extraction and sampling for video files or image directories.

    Parameters
    ----------
    cfg : VideoConfig
        Loaded from config_loader.load_config().video.
    """

    def __init__(self, cfg) -> None:
        self._cfg = cfg

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sample_video(
        self,
        video_path: Union[str, Path],
        *,
        max_frames: Optional[int] = None,
    ) -> Generator[FrameSample, None, None]:
        """
        Yield sampled frames from a video file.

        Parameters
        ----------
        video_path : str | Path
            Path to the video file.
        max_frames : int, optional
            Hard cap on the number of sampled frames (useful for testing).

        Yields
        ------
        FrameSample
            Sampled frame with metadata.

        Raises
        ------
        FileNotFoundError
            If the video file does not exist.
        RuntimeError
            If OpenCV cannot open the file.
        """
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path.resolve()}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = self._cfg.sampling_interval

        logger.info(
            "Sampling video '%s': %d total frames, interval=%d, fps=%.1f",
            path.name, total_frames, interval, fps or 0,
        )

        frame_idx = 0
        sample_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % interval == 0:
                    ts = (frame_idx / fps) if fps else None
                    yield FrameSample(
                        frame_index=frame_idx,
                        sample_index=sample_idx,
                        image=frame,
                        timestamp_s=ts,
                        image_path=None,
                    )
                    sample_idx += 1
                    if max_frames is not None and sample_idx >= max_frames:
                        logger.debug("max_frames=%d reached, stopping early.", max_frames)
                        break

                frame_idx += 1
        finally:
            cap.release()

        logger.info("Sampled %d frames from '%s'", sample_idx, path.name)

    def sample_image_dir(
        self,
        image_dir: Union[str, Path],
        *,
        max_frames: Optional[int] = None,
        sort: bool = True,
    ) -> Generator[FrameSample, None, None]:
        """
        Yield FrameSamples from a directory of image files.

        Parameters
        ----------
        image_dir : str | Path
            Directory containing image files.
        max_frames : int, optional
            Hard cap on returned frames.
        sort : bool
            If True (default), process images in alphabetical order.

        Yields
        ------
        FrameSample
        """
        dir_path = Path(image_dir)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path.resolve()}")

        image_paths = sorted(
            [p for p in dir_path.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS]
        ) if sort else [
            p for p in dir_path.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS
        ]

        if not image_paths:
            logger.warning("No images found in '%s'", dir_path)
            return

        logger.info("Sampling %d images from '%s'", len(image_paths), dir_path.name)

        for sample_idx, img_path in enumerate(image_paths):
            if max_frames is not None and sample_idx >= max_frames:
                break

            frame = cv2.imread(str(img_path))
            if frame is None:
                logger.warning("Could not read image: %s — skipping.", img_path.name)
                continue

            yield FrameSample(
                frame_index=sample_idx,
                sample_index=sample_idx,
                image=frame,
                timestamp_s=None,
                image_path=img_path,
            )

    def load_single_image(self, image_path: Union[str, Path]) -> FrameSample:
        """
        Load a single image file as a FrameSample.

        Parameters
        ----------
        image_path : str | Path

        Returns
        -------
        FrameSample

        Raises
        ------
        FileNotFoundError
        ValueError
            If the image cannot be decoded.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path.resolve()}")

        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"OpenCV could not decode image: {path}")

        return FrameSample(
            frame_index=0,
            sample_index=0,
            image=frame,
            timestamp_s=None,
            image_path=path,
        )

    def resize_for_inference(
        self,
        image: np.ndarray,
        *,
        size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Resize image so its shorter side equals *size* (default: cfg.inference_size).

        Preserves aspect ratio.  Returns the original if already smaller.

        Parameters
        ----------
        image : np.ndarray
            BGR image array.
        size : int, optional
            Target shorter-side length in pixels.

        Returns
        -------
        np.ndarray
            Resized BGR image.
        """
        target = size or self._cfg.inference_size
        h, w = image.shape[:2]
        shorter = min(h, w)

        if shorter <= target:
            return image

        scale = target / shorter
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def get_video_stats(self, video_path: Union[str, Path]) -> dict:
        """
        Return basic statistics about a video without reading all frames.

        Returns
        -------
        dict
            Keys: total_frames, fps, duration_s, width, height, sampling_interval, estimated_samples
        """
        path = Path(video_path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or None
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()

        interval = self._cfg.sampling_interval
        return {
            "total_frames": total,
            "fps": fps,
            "duration_s": (total / fps) if fps else None,
            "width": w,
            "height": h,
            "sampling_interval": interval,
            "estimated_samples": max(0, (total + interval - 1) // interval),
        }
