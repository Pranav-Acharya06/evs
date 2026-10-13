import io

import pytest
import torch

from src.checkpoint_sync import CheckpointMirror, atomic_write


def checkpoint(epoch):
    buffer = io.BytesIO()
    torch.save({"epoch": epoch, "ema": {"weight": torch.ones(1)}, "optimizer": {}}, buffer)
    return buffer.getvalue()


def test_mirror_retains_previous_and_rejects_partial_checkpoint(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    destinations = [tmp_path / "root", tmp_path / "weights"]
    mirror = CheckpointMirror(destinations)
    first, second = checkpoint(0), checkpoint(1)
    (source / "last.pt").write_bytes(first)
    (source / "best.pt").write_bytes(first)
    mirror.sync(source)
    (source / "last.pt").write_bytes(second)
    mirror.sync(source)
    for target in destinations:
        assert (target / "last.pt").read_bytes() == second
        assert (target / "last.previous.pt").read_bytes() == first
        assert (target / "best.pt").read_bytes() == first
    (source / "last.pt").write_bytes(second[:100])
    with pytest.raises(Exception):
        mirror.sync(source)
    assert (destinations[0] / "last.pt").read_bytes() == second


def test_failed_atomic_replace_preserves_existing_file(tmp_path, monkeypatch):
    target = tmp_path / "last.pt"
    target.write_bytes(b"previous valid checkpoint")

    def fail_replace(*args):
        raise PermissionError("simulated interrupted publication")

    monkeypatch.setattr("src.checkpoint_sync.os.replace", fail_replace)
    with pytest.raises(PermissionError):
        atomic_write(target, b"new checkpoint")
    assert target.read_bytes() == b"previous valid checkpoint"
    assert list(tmp_path.iterdir()) == [target]
