from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from scripts import benchmark_optimizer as benchmark


def test_throughput_window_keeps_schedule_and_excludes_warmup(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="optimizer-speed-") as directory:
        root = Path(directory)
        for split in ("train", "val"):
            (root / split).mkdir()
            (root / split / "shards_manifest.json").write_text(
                json.dumps({"split": split})
            )
        output = root / "output"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark",
                "--train-path",
                str(root / "train"),
                "--val-path",
                str(root / "val"),
                "--cache-dir",
                str(root / "cache"),
                "--output",
                str(output),
                "--warmup",
                "1",
                "--epochs",
                "2",
            ],
        )
        monkeypatch.setattr(benchmark, "resolve_device", lambda name: "cpu")
        monkeypatch.setattr(benchmark, "seed_everything", lambda seed: None)
        monkeypatch.setattr(benchmark.runner, "train_one_epoch", lambda: None)

        def fake_training(cfg, device):
            assert cfg["train"]["epochs"] == 256
            output.mkdir()
            rows = []
            try:
                for epoch, seconds in enumerate([100, 10, 20, 999], 1):
                    benchmark.runner.train_one_epoch()
                    rows.append(
                        {
                            "epoch": epoch,
                            "train": {
                                "wall_time_s": seconds,
                                "examples": 60,
                                "optimizer_steps": 3,
                            },
                            "val": {"wall_time_s": 2},
                        }
                    )
            finally:
                (output / "history.json").write_text(json.dumps(rows))

        monkeypatch.setattr(benchmark.runner, "run_training", fake_training)
        benchmark.main()
        report = json.loads((output / "throughput.json").read_text())
        assert report["median_train_seconds_per_epoch"] == 15
        assert report["median_train_val_seconds_per_epoch"] == 17
        assert report["training_rows_per_second"] == 4
        assert (
            json.loads((output / "run_status.json").read_text())["status"]
            == "benchmark_completed"
        )
