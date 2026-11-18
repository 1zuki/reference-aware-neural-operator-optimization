from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.training.runner import _write_run_status
from src.utils.io import atomic_write


@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_checkpoint_write_preserves_previous_checkpoint(tmp_path, existing):
    path = tmp_path / "last.pt"
    if existing:
        torch.save({"epoch": 1, "weights": torch.arange(3)}, path)
    previous = path.read_bytes() if existing else None
    with pytest.raises(KeyboardInterrupt), atomic_write(path) as handle:
        handle.write(b"incomplete checkpoint")
        raise KeyboardInterrupt
    assert (path.read_bytes() if path.exists() else None) == previous
    assert list(tmp_path.glob(".*.tmp")) == []
    with atomic_write(path) as handle:
        torch.save({"epoch": 2}, handle)
    assert torch.load(path, weights_only=False) == {"epoch": 2}


def test_failed_status_replacement_keeps_valid_previous_json(
    tmp_path: Path, monkeypatch
):
    from src.utils import io

    path = tmp_path / "run_status.json"
    _write_run_status(path, "running", epoch=1)
    previous = path.read_bytes()

    def fail_replace(*args):
        raise OSError("simulated replacement failure")

    monkeypatch.setattr(io.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replacement failure"):
        _write_run_status(path, "completed", epoch=2)
    assert path.read_bytes() == previous
    assert json.loads(path.read_text())["epoch"] == 1
    assert list(tmp_path.glob(".*.tmp")) == []
