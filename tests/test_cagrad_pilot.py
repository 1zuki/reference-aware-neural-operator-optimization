from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.run_cagrad_pilot import (
    load_pilot,
    prepare_run,
    run_config,
    summarize_run,
    write_summary,
)
from src.data.reference_dataset import save_reference_dataset
from src.training.runner import run_training
from src.utils.seed import seed_everything


def test_pilot_loads_only_train_val_and_conditions_differ_only_by_policy():
    config = load_pilot(Path("configs/experiment/cagrad_parent_pilot.yaml"))
    baseline = run_config(config, "adamw", 18)
    candidate = run_config(config, "cagrad_adamw", 18)
    assert baseline["train"]["cagrad"]["enabled"] is False
    assert candidate["train"]["cagrad"]["enabled"] is True
    baseline.pop("output_dir")
    candidate.pop("output_dir")
    candidate["train"]["cagrad"]["enabled"] = False
    assert baseline == candidate


def test_pilot_rejects_test_path_before_opening_manifest(tmp_path: Path):
    import yaml

    path = tmp_path / "bad.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "gate": {"test_access": "forbidden"},
                "data": {"train_path": "/data/fresh_test/train"},
            }
        )
    )
    with pytest.raises(ValueError, match="refuses test paths"):
        load_pilot(path)


@pytest.mark.parametrize("status", ["", "{", '{"status": "running"}'])
def test_resume_archives_pre_checkpoint_interruption(tmp_path: Path, status):
    output = tmp_path / "seed_67"
    (output / "checkpoints").mkdir(parents=True)
    (output / "run_status.json").write_text(status)
    (output / "config.yaml").write_text("")
    (output / "diagnostics.jsonl").write_text("")
    cfg = {"output_dir": str(output)}
    with pytest.raises(FileExistsError):
        prepare_run(cfg, resume=False)
    assert prepare_run(cfg, resume=True) == (None, False)
    assert not output.exists()
    archived = list(tmp_path.glob("seed_67.interrupted-*"))
    assert len(archived) == 1
    assert (archived[0] / "run_status.json").read_text() == status


@pytest.mark.parametrize("artifact", ["best.pt", "history.json", "diagnostics.jsonl"])
def test_resume_never_discards_progress_when_last_checkpoint_is_missing(
    tmp_path, artifact
):
    output = tmp_path / "seed_67"
    output.mkdir()
    contents = {
        "best.pt": b"even an unreadable checkpoint must be preserved",
        "history.json": b'[{"epoch": 1}]',
        "diagnostics.jsonl": b'{"epoch": 1}\n',
    }
    (output / artifact).write_bytes(contents[artifact])
    with pytest.raises(ValueError, match="Missing"):
        prepare_run({"output_dir": str(output)}, resume=True)
    assert (output / artifact).read_bytes() == contents[artifact]
    assert list(tmp_path.glob("seed_67.interrupted-*")) == []


def test_summary_skips_corrupt_status_without_promoting_it(tmp_path):
    output = tmp_path / "cagrad_adamw/seed_67"
    output.mkdir(parents=True)
    (output / "run_status.json").write_text("")
    write_summary(
        {"pilot": {"conditions": ["adamw", "cagrad_adamw"], "seeds": [67]}},
        tmp_path,
    )
    summary = json.loads((tmp_path / "pilot_summary.json").read_text())
    assert summary["status"] == "partial"
    assert summary["results"] == []
    assert summary["paired_intervals"] == {}


def test_cagrad_fno_training_and_epoch_resume_match_uninterrupted(tmp_path: Path):
    inputs = torch.randn(4, 2, 8, 8).numpy()
    targets = torch.randn(4, 3, 2, 8, 8).numpy()
    data = save_reference_dataset(
        tmp_path / "train.npz",
        inputs,
        targets,
        ("hydrostatic", "muscl_hr", "boussinesq"),
    )
    config = {
        "seed": 19,
        "data": {
            "train_path": str(data),
            "val_path": str(data),
            "batch_size": 2,
            "diagnostic_batch_size": 2,
            "num_workers": 0,
        },
        "model": {
            "name": "solver_conditioned_fno2d",
            "width": 4,
            "depth": 1,
            "modes1": 2,
            "modes2": 2,
            "padding": 1,
        },
        "train": {
            "epochs": 2,
            "lr": 0.001,
            "loss": "mse",
            "checkpoint_metric": "val_rel_l2",
            "early_stopping": {"patience": 4},
            "cagrad": {"enabled": True, "c": 0.4},
        },
    }
    config["output_dir"] = str(tmp_path / "full")
    seed_everything(19)
    run_training(config, torch.device("cpu"))
    # Interrupt immediately after the first epoch's terminal checkpoint/history.
    from unittest.mock import patch

    from src.training import runner

    original = runner.train_one_epoch
    calls = 0

    def interrupt_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    config["output_dir"] = str(tmp_path / "resumed")
    seed_everything(19)
    with (
        patch.object(runner, "train_one_epoch", interrupt_second_epoch),
        pytest.raises(KeyboardInterrupt),
    ):
        run_training(config, torch.device("cpu"))
    (tmp_path / "resumed/run_status.json").write_text("")
    resume_path, completed = prepare_run(config, resume=True)
    assert resume_path == tmp_path / "resumed/checkpoints/last.pt"
    assert completed is False
    run_training(
        config,
        torch.device("cpu"),
        resume_path=resume_path,
    )
    full = torch.load(tmp_path / "full/checkpoints/last.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed/checkpoints/last.pt", weights_only=False)
    for name in full["model"]:
        torch.testing.assert_close(
            full["model"][name], resumed["model"][name], rtol=0, atol=0
        )
    history = json.loads((tmp_path / "resumed/history.json").read_text())
    assert len(history) == 2
    assert history[-1]["train"]["forward_passes"] == 2
    assert history[-1]["train"]["backward_passes"] == 6
    summary = summarize_run("cagrad_adamw", 19, tmp_path / "resumed")
    best = torch.load(tmp_path / "resumed/best.pt", weights_only=False)
    assert summary["best_epoch"] == best["epoch"]
    assert summary["best_val"]["rel_l2"] == best["metrics"]["val"]["rel_l2"]

    # A crash after the final checkpoint must not rerun training or lose epochs.
    output = tmp_path / "resumed"
    before = {path: path.read_bytes() for path in output.rglob("*.pt")}
    (output / "run_status.json").write_text("")
    (output / "history.json").write_text("")
    assert prepare_run(config, resume=True) == (None, True)
    assert json.loads((output / "run_status.json").read_text())["status"] == "completed"
    assert json.loads((output / "history.json").read_text()) == resumed["history"]
    assert all(path.read_bytes() == content for path, content in before.items())
