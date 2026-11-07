from __future__ import annotations

from pathlib import Path

import pytest

from scripts.prepare_gate_a_suite import _validate_split_path, prepare_suite
from src.utils.config import load_yaml


def test_gate_a_suite_expands_frozen_controls_without_test_paths(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "gate_a_suite.yaml"
    manifest_path.write_text(
        Path("configs/experiment/gate_a_parent_trainval_suite.yaml")
        .read_text(encoding="utf-8")
        .replace(
            "output_root: experiments/gate_a\n",
            "output_root: experiments/gate_a_prepare_test\n",
        ),
        encoding="utf-8",
    )
    suite = prepare_suite(
        manifest_path,
        tmp_path,
        check_data=False,
    )

    assert suite.suite_id == "gate_a_parent_trainval"
    assert len(suite.runs) == 12
    assert {run.seed for run in suite.runs} == {18, 36, 67}
    assert {run.control for run in suite.runs} == {
        "anonymous",
        "conditioned",
        "shared_trunk_heads",
        "independent",
    }
    assert len({run.output_dir for run in suite.runs}) == 12

    for run in suite.runs:
        config = load_yaml(tmp_path / "gate_a_parent_trainval" / f"{run.label}.yaml")
        assert config["seed"] == run.seed
        assert config["output_dir"] == run.output_dir
        assert config["gate_a_suite"]["test_access"] == "forbidden"
        assert Path(config["data"]["train_path"]).name == "train"
        assert Path(config["data"]["val_path"]).name == "val"
        assert "test" not in config["data"]


@pytest.mark.parametrize(
    "path, split",
    [
        ("data/test/train", "train"),
        ("data/TEST/val", "val"),
        ("data/train/../val", "val"),
        ("data/train", "val"),
    ],
)
def test_gate_a_split_validator_rejects_test_or_malformed_paths(
    path: str, split: str
) -> None:
    with pytest.raises(ValueError):
        _validate_split_path(path, split, "dataset path")
