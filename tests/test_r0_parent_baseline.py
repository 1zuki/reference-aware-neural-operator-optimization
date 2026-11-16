from __future__ import annotations

import pytest

from scripts.run_r0_parent_baseline import _validate_checkpoint_config


def test_r0_parent_runner_requires_matching_checkpoint_contract():
    config = {"model": {"name": "conditioned_fno2d"}, "data": {"train_path": "train"}}
    checkpoint = {"config": config, "model": {}}
    assert _validate_checkpoint_config(checkpoint, config) is checkpoint

    mismatched = {"config": {"model": {"name": "fno2d"}, "data": config["data"]}}
    with pytest.raises(ValueError, match="model contract"):
        _validate_checkpoint_config(mismatched, config)


def test_r0_parent_runner_rejects_checkpoint_without_config():
    with pytest.raises(TypeError, match="saved training config"):
        _validate_checkpoint_config({}, {"model": {}, "data": {}})
