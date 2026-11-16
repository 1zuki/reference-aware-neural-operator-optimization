from __future__ import annotations

from pathlib import Path

import pytest

from scripts.run_reference_gradient_confirmation import (
    _completed_run_reason,
    _load_config,
)


def test_confirmation_config_is_train_validation_only():
    config = _load_config(
        Path("configs/experiment/reference_gradient_parent_confirmation.yaml")
    )
    assert config["gate"]["test_access"] == "forbidden"
    assert all(
        "test" not in str(config["data"][key]).casefold()
        for key in ("train_path", "val_path")
    )


def test_confirmation_rejects_test_paths(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        """
gate: {test_access: forbidden}
output_root: experiments/confirmation
data:
  train_path: data/test/train
  val_path: data/val
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test path"):
        _load_config(path)


def test_resume_skips_run_with_completed_status(tmp_path: Path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "run_status.json").write_text(
        '{"status": "completed"}\n', encoding="utf-8"
    )

    assert _completed_run_reason(output, epoch_horizon=256) == "run_status_completed"


def test_resume_skips_run_whose_history_reached_horizon(tmp_path: Path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "history.json").write_text('[{"epoch": 256}]\n', encoding="utf-8")

    assert _completed_run_reason(output, epoch_horizon=256) == (
        "history_reached_epoch_horizon"
    )
