"""Publish verified local training checkpoints without exposing partial writes."""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from pathlib import Path


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class CheckpointMirror:
    def __init__(self, destinations: list[Path]) -> None:
        self.destinations = destinations
        self.seen: dict[str, tuple[int, int]] = {}

    def sync(self, source_dir: Path) -> None:
        import torch

        for name in ("last.pt", "best.pt"):
            source = source_dir / name
            if not source.exists():
                continue
            before = source.stat()
            signature = (before.st_mtime_ns, before.st_size)
            if self.seen.get(name) == signature:
                continue
            payload = source.read_bytes()
            # These are trusted checkpoints produced by this local training run.
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Checkpoint CRC verification failed: {source}")
            checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
            if checkpoint.get("ema") is None and checkpoint.get("model") is None:
                raise ValueError(f"Checkpoint contains no model: {source}")
            after = source.stat()
            if (after.st_mtime_ns, after.st_size) != signature:
                continue  # Writer is still active; retry on the next pass.
            details = {
                "source": str(source.resolve()),
                "epoch_completed": checkpoint["epoch"] + 1 if checkpoint["epoch"] >= 0 else None,
                "resumable": checkpoint.get("optimizer") is not None and checkpoint["epoch"] >= 0,
                "bytes": len(payload),
                "source_mtime_ns": signature[0],
            }
            for directory in self.destinations:
                target = directory / name
                if target.exists():
                    # Keep the last published version if the new write is interrupted.
                    atomic_write(target.with_suffix(".previous.pt"), target.read_bytes())
                atomic_write(target, payload)
                atomic_write(target.with_suffix(".status.json"), json.dumps(details, indent=2).encode())
            self.seen[name] = signature
            print(f"Mirrored {name}: completed epoch {details['epoch_completed']}, "
                  f"resumable={details['resumable']}", flush=True)
