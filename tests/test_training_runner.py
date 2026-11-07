from __future__ import annotations

import json
from pathlib import Path

import torch

from src.data.reference_dataset import save_reference_dataset
from src.training.runner import run_training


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
            "optimizer_diagnostic_every": 1,
            "early_stopping": {"patience": 2, "min_delta": 0.0},
        },
    }
    run_training(config, torch.device("cpu"))
    assert (output / "best.pt").is_file()
    assert (output / "checkpoints/last.pt").is_file()
    assert len((output / "history.json").read_text(encoding="utf-8")) > 0
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    assert history[0]["train"]["update_diagnostics"]["count"] == 3
    assert history[0]["train"]["optimizer_diagnostic_count"] == 3.0
    assert history[0]["train"]["optimizer_diagnostic_wall_time_s"] >= 0.0
    assert history[0]["train"]["update_diagnostics"]["parameter_tensors"] > 0
    assert history[0]["resources"]["optimizer_state_memory_bytes"] > 0
    diagnostic_rows = [
        json.loads(line)
        for line in (output / "diagnostics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert diagnostic_rows[1]["train"]["update_diagnostics"]["count"] == 3
    assert diagnostic_rows[1]["resources"]["process_peak_rss_bytes"] > 0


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
            "optimizer_diagnostic_every": 1,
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
