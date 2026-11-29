#!/usr/bin/env python
"""Time a few train/validation epochs without changing the 256-epoch schedule."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_optimizer_evaluation import CONDITIONS, run_config
from src.training import runner
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.seed import seed_everything


class BenchmarkFinished(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiment/published_optimizers_256.yaml",
    )
    parser.add_argument("--condition", choices=CONDITIONS, default="pcgrad_adamw")
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--val-path", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--epochs", type=int, default=3, help="Measured epochs after warmup"
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.epochs < 1:
        parser.error("Warmup must be nonnegative and measured epochs positive")
    if args.output.exists():
        parser.error("Choose a new benchmark output directory")
    # Override paths before validation; never open default paths on this server.
    config = load_config(args.config)
    config["data"].update(
        train_path=args.train_path,
        val_path=args.val_path,
        fast_cache_dir=args.cache_dir,
    )
    for key, split in (("train_path", "train"), ("val_path", "val")):
        path = Path(config["data"][key])
        if any("test" in part.casefold() for part in path.resolve().parts):
            parser.error(f"Refusing test path: {path}")
        if (
            json.loads((path / "shards_manifest.json").read_text()).get("split")
            != split
        ):
            parser.error(f"Expected {split} manifest: {path}")
    cfg = run_config(config, args.condition, args.seed)
    cfg["output_dir"] = str(args.output)
    limit = args.warmup + args.epochs
    if limit > cfg["train"]["epochs"]:
        parser.error("Benchmark exceeds the configured schedule")
    original = runner.train_one_epoch
    calls = 0

    def bounded_epoch(*a, **kw):
        nonlocal calls
        if calls == limit:
            raise BenchmarkFinished
        calls += 1
        return original(*a, **kw)

    seed_everything(args.seed)
    start = time.perf_counter()
    try:
        with patch.object(runner, "train_one_epoch", bounded_epoch):
            runner.run_training(cfg, resolve_device("cuda"))
    except BenchmarkFinished:
        pass
    history = json.loads((args.output / "history.json").read_text())
    if len(history) != limit:
        raise RuntimeError("Benchmark stopped before its measurement window finished")
    measured = history[args.warmup :]
    train_seconds = [r["train"]["wall_time_s"] for r in measured]
    full_seconds = [
        r["train"]["wall_time_s"] + r["val"]["wall_time_s"] for r in measured
    ]
    report = {
        "kind": "throughput_only_not_accuracy_evidence",
        "condition": args.condition,
        "warmup_epochs": args.warmup,
        "measured_epochs": args.epochs,
        "schedule_epochs": cfg["train"]["epochs"],
        "total_elapsed_seconds": time.perf_counter() - start,
        "median_train_seconds_per_epoch": statistics.median(train_seconds),
        "median_train_val_seconds_per_epoch": statistics.median(full_seconds),
        "training_rows_per_second": sum(r["train"]["examples"] for r in measured)
        / sum(train_seconds),
        "training_steps_per_second": sum(
            r["train"]["optimizer_steps"] for r in measured
        )
        / sum(train_seconds),
        "estimated_256_epoch_hours_excluding_setup": statistics.median(full_seconds)
        * 256
        / 3600,
    }
    (args.output / "throughput.json").write_text(json.dumps(report, indent=2) + "\n")
    # Mark as a bounded benchmark, never as a completed scientific training run.
    (args.output / "run_status.json").write_text(
        json.dumps({"status": "benchmark_completed", "epoch": limit}) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
