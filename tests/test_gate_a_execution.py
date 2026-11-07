from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_gate_a_suite import GateARun, load_runs, validate_run
from scripts.summarize_gate_a import summarize_run
from scripts.validate_gate_a_artifacts import validate_artifacts


def _write_run_config(
    root: Path, *, output_dir: str = "experiments/gate_a/run"
) -> Path:
    config_path = root / "configs/run.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        "\n".join(
            (
                "seed: 18",
                f"output_dir: {output_dir}",
                "gate_a_suite:",
                "  test_access: forbidden",
                "data:",
                "  train_path: data/train",
                "  val_path: data/val",
                "model:",
                "  name: fno2d",
                "train:",
                "  checkpoint_metric: val_rel_l2",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return config_path


def test_gate_a_run_validator_rejects_test_paths(tmp_path: Path) -> None:
    config_path = _write_run_config(tmp_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "  val_path: data/val", "  val_path: data/test"
        ),
        encoding="utf-8",
    )
    run = GateARun("run_seed_18", "configs/run.yaml", "experiments/gate_a/run", 18)
    with pytest.raises(ValueError, match="val_path"):
        validate_run(run, root=tmp_path, check_data=False)


def test_gate_a_summarizer_handles_existing_outputs(tmp_path: Path) -> None:
    _write_run_config(tmp_path)
    output_path = tmp_path / "experiments/gate_a/run"
    (output_path / "checkpoints").mkdir(parents=True)
    (output_path / "best.pt").write_bytes(b"checkpoint")
    (output_path / "checkpoints/last.pt").write_bytes(b"checkpoint")
    (output_path / "run_status.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    (output_path / "history.json").write_text(
        json.dumps(
            [
                {
                    "epoch": 1,
                    "train": {
                        "wall_time_s": 2.5,
                        "optimizer_diagnostic_wall_time_s": 0.25,
                        "optimizer_diagnostic_count": 3,
                    },
                    "val": {
                        "loss": 0.5,
                        "rel_l2": 0.4,
                        "reference_0_rel_l2": 0.3,
                    },
                    "resources": {"process_peak_rss_bytes": 123},
                }
            ]
        ),
        encoding="utf-8",
    )
    (output_path / "diagnostics.jsonl").write_text(
        json.dumps({"epoch": 1, "kind": "optimizer"}) + "\n", encoding="utf-8"
    )
    run = GateARun("run_seed_18", "configs/run.yaml", "experiments/gate_a/run", 18)
    result = summarize_run(run, root=tmp_path)
    assert result["status"] == "completed"
    assert result["best_checkpoint_value"] == 0.4
    assert result["wall_time_s"]["train"] == 2.5


def test_gate_a_artifact_validator_preserves_running_state(tmp_path: Path) -> None:
    _write_run_config(tmp_path)
    output_path = tmp_path / "experiments/gate_a/run"
    output_path.mkdir(parents=True)
    (output_path / "run_status.json").write_text(
        json.dumps({"status": "running"}), encoding="utf-8"
    )
    (output_path / "history.json").write_text("[]", encoding="utf-8")
    (output_path / "diagnostics.jsonl").write_text("", encoding="utf-8")
    run = GateARun("run_seed_18", "configs/run.yaml", "experiments/gate_a/run", 18)
    result = validate_artifacts(run, root=tmp_path)
    assert result["status"] == "running"
    assert result["valid"]


def test_gate_a_artifact_validator_rejects_completed_artifact_with_bad_history(
    tmp_path: Path,
) -> None:
    _write_run_config(tmp_path)
    output_path = tmp_path / "experiments/gate_a/run"
    (output_path / "checkpoints").mkdir(parents=True)
    (output_path / "best.pt").write_bytes(b"checkpoint")
    (output_path / "checkpoints/last.pt").write_bytes(b"checkpoint")
    (output_path / "run_status.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    (output_path / "history.json").write_text(
        json.dumps([{"epoch": 1, "train": {}, "val": {"rel_l2": "nan"}}]),
        encoding="utf-8",
    )
    (output_path / "diagnostics.jsonl").write_text("{}\n", encoding="utf-8")
    run = GateARun("run_seed_18", "configs/run.yaml", "experiments/gate_a/run", 18)
    result = validate_artifacts(run, root=tmp_path)
    assert result["status"] == "invalid"
    assert not result["valid"]


def test_gate_a_run_list_rejects_unknown_output_escape(tmp_path: Path) -> None:
    runs_file = tmp_path / "runs.tsv"
    runs_file.write_text(
        "run_seed_18\tconfigs/run.yaml\t../outside\t18\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="output_dir"):
        load_runs(runs_file, root=tmp_path)
