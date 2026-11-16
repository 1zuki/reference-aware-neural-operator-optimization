from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize_optimizer_comparison import compare_runs


def _write_run(path: Path, *, candidate: bool, value: float) -> None:
    path.mkdir(parents=True)
    config = {
        "seed": 1729,
        "data": {
            "train_path": "train",
            "val_path": "val",
            "batch_size": 6,
        },
        "model": {"name": "fno2d", "width": 4},
        "train": {
            "epochs": 2,
            "max_train_batches": 3,
            "checkpoint_metric": "val_rel_l2",
            "reference_update_alignment": {
                "enabled": candidate,
                "policy": "worst_reference_proposal",
            },
        },
    }
    (path / "config.yaml").write_text(
        "seed: 1729\n"
        "data:\n  train_path: train\n  val_path: val\n  batch_size: 6\n"
        "model:\n  name: fno2d\n  width: 4\n"
        "train:\n  epochs: 2\n  max_train_batches: 3\n  checkpoint_metric: val_rel_l2\n"
        f"  reference_update_alignment:\n    enabled: {str(candidate).lower()}\n",
        encoding="utf-8",
    )
    del config
    history = []
    for epoch, metric in enumerate((value + 0.1, value), start=1):
        history.append(
            {
                "epoch": epoch,
                "train": {
                    "examples": 18.0,
                    "optimizer_steps": 3.0,
                    "backward_passes": 3.0 if candidate else 1.0,
                    "wall_time_s": 2.0 if candidate else 1.0,
                },
                "val": {
                    "rel_l2": metric,
                    "mean_reference_rel_l2": metric,
                    "worst_reference_rel_l2": metric + 0.1,
                    "reference_0_rel_l2": metric,
                },
            }
        )
    (path / "history.json").write_text(json.dumps(history), encoding="utf-8")
    (path / "run_status.json").write_text(
        json.dumps({"status": "completed", "epoch": 2}), encoding="utf-8"
    )
    (path / "best.pt").write_bytes(b"checkpoint")
    (path / "checkpoints").mkdir()
    (path / "checkpoints/last.pt").write_bytes(b"checkpoint")


def test_comparison_uses_configured_checkpoint_metric_and_paired_delta(tmp_path: Path):
    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    _write_run(baseline, candidate=False, value=0.5)
    _write_run(candidate, candidate=True, value=0.45)

    report = compare_runs([(baseline, candidate)])

    metric = report["metrics"]["worst_reference_rel_l2"]
    assert report["runs"][0]["baseline_selected_epoch"] == 2
    assert report["runs"][0]["candidate_selected_epoch"] == 2
    assert metric["deltas"] == pytest.approx([-0.05])
    assert (
        report["runs"][0]["resources"]["backward_passes"]["candidate_over_baseline"]
        == 3.0
    )
