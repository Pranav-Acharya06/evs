"""
trainer.py — Phase 3: YOLO11 Training Wrapper
==============================================

Provides a high-level ``Trainer`` class that:
- Accepts a ``Config`` dataclass (or raw kwargs) and a ``data.yaml`` path.
- Invokes ``ultralytics.YOLO.train()`` with validated hyperparameters.
- Saves ``results.csv`` and a ``run_summary.yaml`` alongside the Ultralytics
  run directory.
- Exposes a ``evaluate()`` helper that runs ``model.val()`` on a held-out
  test split and returns a metrics dict.

Environment note
----------------
Full training (>50 epochs, large dataset) **requires a GPU** and should be
run on Google Colab.  A short smoke-test run (e.g. ``epochs=3``) can be
done locally on CPU to verify the pipeline is wired correctly.

Usage
-----
::

    from src.config_loader import load_config
    from src.trainer import Trainer

    cfg = load_config("config/default.yaml")
    trainer = Trainer(cfg, data_yaml="data/processed/data.yaml")
    results = trainer.train()
    metrics = trainer.evaluate(split="test")
"""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default training hyperparameters (aligned with project_plan.md S5 and S8)
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, Any] = {
    "model_variant": "yolo11n",          # nano fastest; swap yolo11s for better mAP
    "epochs": 50,                         # pilot run; use 100-200 for full training
    "imgsz": 640,                         # input resolution
    "batch": 16,                          # reduce to 8 if GPU OOM
    "lr0": 0.01,                          # initial learning rate
    "lrf": 0.01,                          # final lr = lr0 x lrf
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "close_mosaic": 10,                   # disable mosaic augmentation for last N epochs
    "device": "0",                        # "cpu" for local smoke test; "0" for Colab GPU
    "workers": 4,
    "patience": 5,                        # epochs without validation improvement before stopping
    "project": "weights/runs",            # Ultralytics project directory
    "name": "pilot_train",                # run sub-directory name
    "exist_ok": True,                     # allow re-runs into same directory
    "pretrained": True,                   # start from COCO pretrained weights
    "verbose": True,
    "save": True,
    "save_period": 10,                    # save checkpoint every N epochs
    "val": True,                          # run validation after each epoch
    "plots": True,                        # save training plots
    "conf": 0.001,                        # low threshold during training val (ultralytics default)
    "iou": 0.6,                           # NMS IoU during training val
}


class TrainingError(RuntimeError):
    """Raised when YOLO training fails or produces no weights."""


class Trainer:
    """
    Wraps ``ultralytics.YOLO`` training for the GDI pipeline.

    Parameters
    ----------
    config:
        Project ``Config`` dataclass (from ``src.config_loader``), or ``None``
        to use all defaults.
    data_yaml:
        Path to the Ultralytics ``data.yaml`` file produced by Phase 1.
    **overrides:
        Any keyword argument accepted by ``YOLO.train()`` to override the
        built-in defaults.  Common overrides: ``epochs``, ``device``,
        ``batch``, ``imgsz``, ``name``.
    """

    def __init__(
        self,
        config: Any | None = None,
        data_yaml: str | Path = "data/processed/data.yaml",
        **overrides: Any,
    ) -> None:
        self.data_yaml = Path(data_yaml).resolve()
        if not self.data_yaml.exists():
            raise FileNotFoundError(
                f"data.yaml not found: {self.data_yaml}\n"
                "Run Phase 1 (01_data_preparation.ipynb) first to generate it."
            )

        # Merge defaults <- config <- caller overrides
        self.params: dict[str, Any] = dict(_DEFAULTS)
        if config is not None:
            self._apply_config(config)
        self.params.update(overrides)

        self._model: Any = None          # ultralytics YOLO instance (lazy)
        self._results: Any = None        # training results object
        self._weights_path: Path | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, resume: str | Path | None = None) -> dict[str, Any]:
        """
        Run YOLO11 training.

        Returns
        -------
        dict
            Summary containing ``best_weights``, ``last_weights``,
            ``results_csv``, ``fitness``, ``map50``, ``map50_95``,
            ``elapsed_s``.
        """
        try:
            from ultralytics import YOLO  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed.  Run: pip install ultralytics"
            ) from exc

        # pop model_variant before passing remaining params to train()
        params = dict(self.params)
        variant = params.pop("model_variant", "yolo11n")
        weights_file = str(Path(resume).resolve()) if resume else f"{variant}.pt"
        if resume:
            if not Path(weights_file).is_file():
                raise FileNotFoundError(weights_file)
            params["resume"] = True

        logger.info(
            "Starting YOLO11 training: model=%s  data=%s  epochs=%s  device=%s",
            variant,
            self.data_yaml,
            params.get("epochs"),
            params.get("device"),
        )

        model = YOLO(weights_file)
        self._model = model
        try:
            from .checkpoint_sync import CheckpointMirror
        except ImportError:
            from checkpoint_sync import CheckpointMirror
        root = Path(__file__).resolve().parent.parent
        mirror = CheckpointMirror([root, root / "weights"])

        def mirror_weights(trainer: Any) -> None:
            mirror.sync(Path(trainer.wdir))

        model.add_callback("on_model_save", mirror_weights)
        model.add_callback("on_train_end", mirror_weights)
        model.add_callback("on_train_start", self._restore_early_stopping)

        t0 = time.time()
        self._results = model.train(
            data=str(self.data_yaml),
            **params,
        )
        elapsed = time.time() - t0

        # Locate weight files
        run_dir = Path(model.trainer.save_dir)
        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"

        if not best.exists():
            raise TrainingError(
                f"Training completed but best.pt not found under {run_dir}.\n"
                "Check Ultralytics logs above for errors."
            )

        self._weights_path = best

        metrics = self._extract_metrics(self._results)
        metrics.update(
            {
                "best_weights": str(best),
                "last_weights": str(last) if last.exists() else None,
                "elapsed_s": round(elapsed, 1),
                "model_variant": variant,
                "epochs_requested": params.get("epochs"),
                "data_yaml": str(self.data_yaml),
            }
        )

        summary_path = best.parent.parent / "run_summary.yaml"
        self._write_summary(summary_path, metrics)

        logger.info(
            "Training finished in %.0f s.  Best weights: %s", elapsed, best
        )
        logger.info(
            "Metrics: mAP@0.5=%.4f  mAP@0.5:0.95=%.4f",
            metrics.get("map50", 0),
            metrics.get("map50_95", 0),
        )
        return metrics

    def evaluate(
        self,
        weights_path: str | Path | None = None,
        split: str = "test",
    ) -> dict[str, Any]:
        """
        Run ``model.val()`` on a data split and return a metrics dict.

        Parameters
        ----------
        weights_path:
            Path to ``.pt`` weights.  Defaults to best weights from the most
            recent ``train()`` call.
        split:
            Data split to evaluate: ``"train"``, ``"val"``, or ``"test"``.

        Returns
        -------
        dict
            Keys: ``precision``, ``recall``, ``f1``, ``map50``, ``map50_95``,
            ``fitness``, ``split``, ``weights``.
        """
        try:
            from ultralytics import YOLO  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed.  Run: pip install ultralytics"
            ) from exc

        if weights_path is None:
            if self._weights_path is None:
                raise TrainingError(
                    "No trained weights available.  "
                    "Call train() first or pass weights_path."
                )
            weights_path = self._weights_path

        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        logger.info("Evaluating %s on split='%s'", weights_path.name, split)
        model = YOLO(str(weights_path))

        val_results = model.val(
            data=str(self.data_yaml),
            split=split,
            device=self.params.get("device", "cpu"),
            imgsz=self.params.get("imgsz", 640),
            conf=0.25,
            iou=0.45,
            verbose=True,
            plots=True,
        )

        metrics = self._extract_metrics(val_results)
        metrics["split"] = split
        metrics["weights"] = str(weights_path)

        logger.info(
            "Evaluation: P=%.4f  R=%.4f  mAP@0.5=%.4f  mAP@0.5:0.95=%.4f",
            metrics.get("precision", 0),
            metrics.get("recall", 0),
            metrics.get("map50", 0),
            metrics.get("map50_95", 0),
        )
        return metrics

    def save_results_csv(
        self,
        output_path: str | Path = "output/training_results.csv",
    ) -> Path:
        """
        Write per-epoch training metrics from the Ultralytics results CSV.

        Only meaningful after ``train()`` has been called.
        """
        if self._results is None:
            raise TrainingError("No training results.  Call train() first.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        run_dir = Path(self._model.trainer.save_dir)
        src_csv = run_dir / "results.csv"

        if src_csv.exists():
            import shutil
            shutil.copy2(src_csv, output_path)
            logger.info("Copied training results CSV to %s", output_path)
        else:
            rows = self._results_to_rows(self._results)
            with output_path.open("w", newline="") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=list(rows[0].keys()) if rows else ["note"],
                )
                writer.writeheader()
                writer.writerows(rows)
            logger.info("Wrote training results CSV to %s", output_path)

        return output_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _restore_early_stopping(trainer: Any) -> None:
        """Preserve pre-resume validation progress instead of resetting patience."""
        if trainer.resume and Path(trainer.csv).exists():
            with Path(trainer.csv).open(newline="") as stream:
                rows = [{key.strip(): value for key, value in row.items()}
                        for row in csv.DictReader(stream)]
            rows = [row for row in rows if int(row["epoch"]) <= trainer.start_epoch]
            if rows:
                # Fitness is mAP50-95 for this detector. Keep the full-precision
                # best score from the checkpoint; CSV supplies its epoch.
                best = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
                trainer.stopper.best_fitness = trainer.best_fitness
                trainer.stopper.best_epoch = int(best["epoch"])
        print(f"Early stopping active: patience={trainer.stopper.patience}, "
              f"best epoch={trainer.stopper.best_epoch}", flush=True)

    def _apply_config(self, config: Any) -> None:
        """Pull relevant keys from the project Config dataclass."""
        try:
            det = config.detector
            if hasattr(det, "model_variant"):
                self.params["model_variant"] = det.model_variant
            if hasattr(det, "device"):
                self.params["device"] = det.device
            if hasattr(det, "confidence_threshold"):
                self.params["conf"] = det.confidence_threshold
            if hasattr(det, "iou_threshold"):
                self.params["iou"] = det.iou_threshold
        except AttributeError:
            pass

    @staticmethod
    def _extract_metrics(results: Any) -> dict[str, Any]:
        """Extract scalar metrics from an Ultralytics Results/DetMetrics object."""
        metrics: dict[str, Any] = {}
        if results is None:
            return metrics

        for attr, key in [
            ("results_dict", "results_dict"),
            ("box", "box"),
        ]:
            obj = getattr(results, attr, None)
            if obj is None:
                continue
            if attr == "results_dict" and isinstance(obj, dict):
                metrics["map50"] = obj.get("metrics/mAP50(B)", 0.0)
                metrics["map50_95"] = obj.get("metrics/mAP50-95(B)", 0.0)
                metrics["precision"] = obj.get("metrics/precision(B)", 0.0)
                metrics["recall"] = obj.get("metrics/recall(B)", 0.0)
                metrics["fitness"] = obj.get("fitness", 0.0)
            elif attr == "box":
                metrics["map50"] = getattr(obj, "map50", 0.0)
                metrics["map50_95"] = getattr(obj, "map", 0.0)
                metrics["precision"] = float(getattr(obj, "mp", 0.0))
                metrics["recall"] = float(getattr(obj, "mr", 0.0))
                metrics["fitness"] = getattr(results, "fitness", 0.0)

        p = metrics.get("precision", 0.0)
        r = metrics.get("recall", 0.0)
        metrics["f1"] = round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0

        return metrics

    @staticmethod
    def _write_summary(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            yaml.dump(data, fh, default_flow_style=False, sort_keys=False)
        logger.debug("Run summary written to %s", path)

    @staticmethod
    def _results_to_rows(results: Any) -> list[dict[str, Any]]:
        """Fallback: build a single-row table from available attributes."""
        row: dict[str, Any] = {}
        for attr in ("map50", "map", "mp", "mr", "fitness"):
            val = getattr(results, attr, None)
            if val is not None:
                row[attr] = val
        return [row] if row else [{"note": "no metrics available"}]
