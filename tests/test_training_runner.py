from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.reference_dataset import save_reference_dataset
from src.models import FNO2D
from src.training.engine import evaluate
from src.training.runner import _load_initial_checkpoint, run_training


class _IndependentReferenceRows(Dataset):
    num_references = 3

    def __init__(self):
        self.rows = [
            {
                "x": torch.zeros(1, 2, 2),
                "y": torch.full((1, 2, 2), float(reference)),
                "reference_index": reference,
            }
            for reference in (0, 0, 1, 1, 2, 2)
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class _ZeroReferenceModel(torch.nn.Module):
    def forward(self, x, reference_index):
        return torch.zeros_like(x)


def test_row_evaluation_tracks_references_when_batches_are_solver_ordered():
    loader = DataLoader(_IndependentReferenceRows(), batch_size=2, shuffle=False)
    metrics = evaluate(
        _ZeroReferenceModel(),
        loader,
        lambda prediction, target, reference_index: (
            (prediction - target).square().mean()
        ),
        torch.device("cpu"),
    )

    assert metrics["reference_0_mse"] == 0.0
    assert metrics["reference_1_mse"] == 1.0
    assert metrics["reference_2_mse"] == 4.0
    assert metrics["worst_reference_mse"] == 4.0


def test_training_writes_parent_style_checkpoints_and_scheduler(tmp_path: Path):
    inputs = torch.randn(6, 2, 8, 8).numpy()
    targets = torch.randn(6, 3, 2, 8, 8).numpy()
    names = ("hydrostatic", "muscl_hr", "boussinesq")
    train_path = save_reference_dataset(tmp_path / "train.npz", inputs, targets, names)
    val_path = save_reference_dataset(
        tmp_path / "val.npz", inputs[:3], targets[:3], names
    )
    output = tmp_path / "run"
    config = {
        "seed": 7,
        "output_dir": str(output),
        "data": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "batch_size": 2,
            "diagnostic_batch_size": 2,
            "num_workers": 0,
        },
        "model": {
            "name": "fno2d",
            "width": 4,
            "modes1": 2,
            "modes2": 2,
            "depth": 1,
            "padding": 1,
            "use_grid": True,
        },
        "train": {
            "epochs": 2,
            "lr": 0.001,
            "min_lr": 0.0001,
            "scheduler": "cosine",
            "loss": "mse",
            "grad_clip": 1.0,
            "checkpoint_metric": "val_rel_l2",
            "early_stopping": {"patience": 2, "min_delta": 0.0},
        },
    }
    run_training(config, torch.device("cpu"))
    assert (output / "best.pt").is_file()
    assert (output / "checkpoints/last.pt").is_file()
    assert len((output / "history.json").read_text(encoding="utf-8")) > 0
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    assert history[0]["resources"]["optimizer_state_memory_bytes"] > 0
    assert "mean_reference_rel_l2" in history[0]["val"]
    assert "worst_reference_rel_l2" in history[0]["val"]
    diagnostic_rows = [
        json.loads(line)
        for line in (output / "diagnostics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert "gradient" not in diagnostic_rows[1]
    assert "directed_update_effects" not in diagnostic_rows[1]
    assert "disagreement" in diagnostic_rows[1]
    assert diagnostic_rows[1]["resources"]["process_peak_rss_bytes"] > 0


def test_training_supports_post_adam_reference_update_alignment(tmp_path: Path):
    inputs = torch.randn(6, 2, 8, 8).numpy()
    targets = torch.randn(6, 3, 2, 8, 8).numpy()
    names = ("hydrostatic", "muscl_hr", "boussinesq")
    train_path = save_reference_dataset(tmp_path / "train.npz", inputs, targets, names)
    val_path = save_reference_dataset(
        tmp_path / "val.npz", inputs[:3], targets[:3], names
    )
    output = tmp_path / "update-aligned-run"
    config = {
        "seed": 7,
        "output_dir": str(output),
        "data": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "batch_size": 2,
            "diagnostic_batch_size": 2,
            "num_workers": 0,
        },
        "model": {
            "name": "fno2d",
            "width": 4,
            "modes1": 2,
            "modes2": 2,
            "depth": 1,
            "padding": 1,
            "use_grid": True,
        },
        "train": {
            "epochs": 1,
            "lr": 0.001,
            "loss": "mse",
            "grad_clip": 1.0,
            "checkpoint_metric": "val_rel_l2",
            "early_stopping": {"patience": 2, "min_delta": 0.0},
            "reference_update_alignment": {
                "enabled": True,
                "slack_cosine": 0.0,
                "max_correction_ratio": 1.0,
            },
        },
    }

    run_training(config, torch.device("cpu"))
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))

    assert "reference_update_alignment_gate_count" in history[0]["train"]
    assert history[0]["train"]["backward_passes"] == 9.0


def test_training_supports_exact_finite_step_reference_proposals(tmp_path: Path):
    inputs = torch.randn(6, 2, 8, 8).numpy()
    targets = torch.randn(6, 3, 2, 8, 8).numpy()
    names = ("hydrostatic", "muscl_hr", "boussinesq")
    train_path = save_reference_dataset(tmp_path / "train.npz", inputs, targets, names)
    val_path = save_reference_dataset(
        tmp_path / "val.npz", inputs[:3], targets[:3], names
    )
    output = tmp_path / "finite-step-run"
    config = {
        "seed": 9,
        "output_dir": str(output),
        "data": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "batch_size": 2,
            "diagnostic_batch_size": 2,
            "num_workers": 0,
        },
        "model": {
            "name": "fno2d",
            "width": 4,
            "modes1": 2,
            "modes2": 2,
            "depth": 1,
            "padding": 1,
            "use_grid": True,
        },
        "train": {
            "epochs": 1,
            "lr": 0.001,
            "loss": "mse",
            "grad_clip": 1.0,
            "checkpoint_metric": "val_rel_l2",
            "early_stopping": {"patience": 2, "min_delta": 0.0},
            "reference_update_alignment": {
                "enabled": True,
                "policy": "finite_step_worst_reference",
                "blend_fraction": 0.5,
            },
        },
    }

    run_training(config, torch.device("cpu"))
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))

    assert "reference_finite_step_gate" in history[0]["train"]
    assert (
        history[0]["train"]["forward_passes"] > history[0]["train"]["optimizer_steps"]
    )
    assert history[0]["train"]["forward_passes"] == 15.0


def test_initialization_loads_parent_fno_checkpoint_key_layout(tmp_path: Path):
    model = FNO2D(
        in_channels=4,
        out_channels=50,
        width=4,
        modes1=2,
        modes2=2,
        depth=1,
        padding=1,
    )
    state = model.state_dict()
    parent_state = {}
    for key, value in state.items():
        if key.startswith("backbone."):
            parent_key = key.removeprefix("backbone.")
        elif key.startswith("projection.0."):
            parent_key = f"proj1.{key.removeprefix('projection.0.')}"
        elif key.startswith("projection.2."):
            parent_key = f"proj2.{key.removeprefix('projection.2.')}"
        else:
            raise AssertionError(f"Unexpected model key: {key}")
        parent_state[parent_key] = value
    checkpoint = tmp_path / "parent.pt"
    torch.save({"model_state": parent_state}, checkpoint)

    restored = FNO2D(
        in_channels=4,
        out_channels=50,
        width=4,
        modes1=2,
        modes2=2,
        depth=1,
        padding=1,
    )
    _load_initial_checkpoint(restored, checkpoint)
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])


def test_training_resumes_from_last_checkpoint_without_overwriting_history(
    tmp_path: Path,
):
    inputs = torch.randn(6, 2, 8, 8).numpy()
    targets = torch.randn(6, 3, 2, 8, 8).numpy()
    names = ("hydrostatic", "muscl_hr", "boussinesq")
    train_path = save_reference_dataset(tmp_path / "train.npz", inputs, targets, names)
    val_path = save_reference_dataset(
        tmp_path / "val.npz", inputs[:3], targets[:3], names
    )
    output = tmp_path / "resume-run"
    config = {
        "seed": 7,
        "output_dir": str(output),
        "data": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "batch_size": 2,
            "diagnostic_batch_size": 2,
            "num_workers": 0,
        },
        "model": {
            "name": "fno2d",
            "width": 4,
            "modes1": 2,
            "modes2": 2,
            "depth": 1,
            "padding": 1,
            "use_grid": True,
        },
        "train": {
            "epochs": 1,
            "lr": 0.001,
            "min_lr": 0.0001,
            "scheduler": "cosine",
            "loss": "mse",
            "grad_clip": 1.0,
            "checkpoint_metric": "val_rel_l2",
            "early_stopping": {"patience": 5, "min_delta": 0.0},
        },
    }
    run_training(config, torch.device("cpu"))
    resumed = {**config, "train": {**config["train"], "epochs": 2}}
    run_training(
        resumed,
        torch.device("cpu"),
        resume_path=output / "checkpoints/last.pt",
    )
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in history] == [1, 2]
    status = json.loads((output / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "completed"
