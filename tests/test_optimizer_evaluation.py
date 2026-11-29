from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from scripts.run_optimizer_evaluation import (
    CONDITIONS,
    ROOT,
    inspect_reuse,
    load_campaign,
    run_config,
    scientific_contract,
)
from scripts.summarize_optimizer_evaluation import aggregate
from src.data.reference_dataset import save_reference_dataset
from src.training import runner
from src.utils.seed import seed_everything


def test_five_seed_matrix_has_four_core_conditions_and_matched_metric_block():
    config = load_campaign(ROOT / "configs/experiment/published_optimizers_256.yaml")
    assert config["campaign"]["seeds"] == [18, 36, 67, 101, 137]
    assert len(config["campaign"]["conditions"]) == 6
    assert config["campaign"]["controls"]["cagrad_madam_adam"] == "cagrad_adam"
    for name, (method, optimizer) in CONDITIONS.items():
        cfg = run_config(config, name, 18)
        assert cfg["train"]["epochs"] == 256
        assert cfg["train"]["multiobjective"]["method"] == method
        assert cfg["train"]["optimizer"] == optimizer
        assert cfg["train"]["weight_decay"] == (0 if optimizer == "adam" else 1e-6)
    a = scientific_contract(run_config(config, "cagrad_adam", 18))
    b = scientific_contract(run_config(config, "cagrad_madam_adam", 18))
    assert a == b


def test_test_data_is_rejected_before_manifest_read(tmp_path):
    import yaml

    cfg = {
        "gate": {"test_access": "forbidden"},
        "data": {"train_path": "/data/fresh_test/train"},
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="Refusing test-data path"):
        load_campaign(path)


@pytest.mark.parametrize("method", ["pcgrad", "config", "cagrad", "cagrad_madam"])
def test_complex_fno_resume_preserves_policy_and_adam_state(tmp_path: Path, method):
    seed_everything(19)
    data = save_reference_dataset(
        tmp_path / "train.npz",
        torch.randn(4, 2, 8, 8).numpy(),
        torch.randn(4, 3, 2, 8, 8).numpy(),
        ("hydrostatic", "muscl_hr", "boussinesq"),
    )
    cfg = {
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
            "optimizer": "adam",
            "weight_decay": 0.0,
            "scheduler": "cosine",
            "min_lr": 0.0001,
            "checkpoint_metric": "val_rel_l2",
            "early_stopping": {"patience": 3},
            "multiobjective": {"method": method},
        },
        "output_dir": str(tmp_path / "full"),
    }
    seed_everything(19)
    runner.run_training(cfg, torch.device("cpu"))
    cfg["output_dir"] = str(tmp_path / "resumed")
    original = runner.train_one_epoch
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    seed_everything(19)
    with (
        patch.object(runner, "train_one_epoch", interrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        runner.run_training(cfg, torch.device("cpu"))
    runner.run_training(
        cfg, torch.device("cpu"), resume_path=tmp_path / "resumed/checkpoints/last.pt"
    )
    a = torch.load(tmp_path / "full/checkpoints/last.pt", weights_only=False)
    b = torch.load(tmp_path / "resumed/checkpoints/last.pt", weights_only=False)
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    for state in a["optimizer"]["state"]:
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                a["optimizer"]["state"][state][key],
                b["optimizer"]["state"][state][key],
                rtol=0,
                atol=0,
            )
    assert b["history"][-1]["train"]["forward_passes"] == 2
    assert b["history"][-1]["train"]["backward_passes"] == 6
    if method == "pcgrad":
        assert torch.equal(
            a["gradient_policy"]["generator_state"],
            b["gradient_policy"]["generator_state"],
        )
    if method == "cagrad_madam":
        assert a["gradient_policy"]["step"] == b["gradient_policy"]["step"] == 4
        torch.testing.assert_close(
            a["gradient_policy"]["fisher"],
            b["gradient_policy"]["fisher"],
            rtol=0,
            atol=0,
        )


def test_reuse_reserves_unfinished_original_campaign_jobs(tmp_path, monkeypatch):
    from scripts import run_optimizer_evaluation as module

    cfg = {"data": {}, "campaign": {"epochs": 256}}
    monkeypatch.setattr(module, "data_hashes", lambda config: {"train": "fixed"})
    (tmp_path / "protocol.json").write_text(
        json.dumps(
            {
                "data_sha256": {"train": "fixed"},
                "config": {"pilot": {"seeds": [18, 36, 67]}},
            }
        )
    )
    result = inspect_reuse(cfg, "adamw", 67, tmp_path)
    assert result["state"] == "external_pending"
    assert inspect_reuse(cfg, "adamw", 101, tmp_path) is None
    assert inspect_reuse(cfg, "pcgrad_adamw", 18, tmp_path) is None


def test_partial_summary_does_not_make_one_seed_interval(tmp_path):
    # No completed runs: methods cannot acquire zero errors or invented intervals.
    cfg = {
        "campaign": {
            "seeds": [18, 36, 67, 101, 137],
            "controls": {"pcgrad_adamw": "adamw"},
        }
    }
    jobs = [
        {"condition": "adamw", "seed": 18, "reuse": None, "output_dir": str(tmp_path)}
    ]
    result = aggregate(cfg, jobs)
    assert result["status"] == "partial"
    assert (
        result["comparisons"]["pcgrad_adamw"]["intervals"]["worst_reference_rel_l2"][
            "ci95_descriptive"
        ]
        is None
    )
    assert result["results"] == []


def test_summary_rejects_unmatched_initializations():
    cfg = {"campaign": {"seeds": [18], "controls": {"pcgrad_adamw": "adamw"}}}
    jobs = []
    for condition, digest in (("adamw", "a"), ("pcgrad_adamw", "b")):
        jobs.append(
            {
                "condition": condition,
                "seed": 18,
                "output_dir": "unused",
                "reuse": {
                    "state": "reused",
                    "result": {
                        "condition": condition,
                        "seed": 18,
                        "initial_model_sha256": digest,
                        "output_dir": "unused",
                        "best_val": {},
                    },
                },
            }
        )
    with pytest.raises(ValueError, match="Unmatched initialization"):
        aggregate(cfg, jobs)
