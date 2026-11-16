from __future__ import annotations

from pathlib import Path

from scripts.prepare_fresh_test_configs import _apply_overrides


def test_apply_overrides_resolves_parent_relative_paths(tmp_path: Path):
    config = {"dataset": {"seed": 1, "output_dir": "old"}}
    resolved = _apply_overrides(
        config,
        {
            "dataset.seed": 1729,
            "dataset.output_dir": "data/fresh/raw",
        },
        tmp_path,
    )

    assert resolved["dataset"]["seed"] == 1729
    assert resolved["dataset"]["output_dir"] == str(tmp_path / "data/fresh/raw")
    assert config["dataset"]["seed"] == 1
