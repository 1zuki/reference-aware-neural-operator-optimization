#!/usr/bin/env python
"""Run/resume the locked three-seed CAGrad-to-AdamW train/validation pilot."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scipy
import torch

from src.training.runner import (
    _resume_config,
    _write_history,
    _write_run_status,
    run_training,
)
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.io import atomic_write_text
from src.utils.seed import seed_everything


def load_pilot(path: Path) -> dict:
    config = load_config(path)
    if config.get("gate", {}).get("test_access") != "forbidden":
        raise ValueError("CAGrad pilot requires test_access: forbidden")
    for key, split in (("train_path", "train"), ("val_path", "val")):
        root = Path(config["data"][key])
        if any("test" in part.casefold() for part in root.resolve().parts):
            raise ValueError(f"CAGrad pilot refuses test paths: {root}")
        manifest = json.loads((root / "shards_manifest.json").read_text())
        if manifest.get("split") != split:
            raise ValueError(f"Expected {split} manifest: {root}")
    if config["data"].get("reference_subset"):
        raise ValueError("CAGrad primary pilot requires all three references")
    if config["pilot"]["conditions"] != ["adamw", "cagrad_adamw"]:
        raise ValueError("Unexpected CAGrad pilot conditions")
    if config["pilot"]["seeds"] != [18, 36, 67]:
        raise ValueError("Unexpected CAGrad pilot seeds")
    return config


def run_config(config: dict, condition: str, seed: int) -> dict:
    cfg = copy.deepcopy(config)
    for key in ("pilot", "gate", "schema_version", "description", "output_root"):
        cfg.pop(key, None)
    cfg["seed"] = seed
    cfg["output_dir"] = str(ROOT / config["output_root"] / condition / f"seed_{seed}")
    cfg["train"]["epochs"] = config["pilot"]["epochs"]
    cfg["train"]["max_train_batches"] = config["pilot"]["max_train_batches"]
    cfg["train"]["cagrad"]["enabled"] = condition == "cagrad_adamw"
    return cfg


def read_status(output: Path) -> dict:
    path = output / "run_status.json"
    if not path.exists():
        return {}
    try:
        status = json.loads(path.read_text())
        if not isinstance(status, dict):
            raise TypeError("Expected a status mapping")
        return status
    except (ValueError, TypeError, UnicodeError) as exc:
        print(f"[cagrad-pilot] unreadable status {path}: {exc}", file=sys.stderr)
        return {}


def prepare_run(cfg: dict, resume: bool) -> tuple[Path | None, bool]:
    output = Path(cfg["output_dir"])
    if not output.exists() or not any(output.iterdir()):
        return None, False
    if not resume:
        raise FileExistsError(f"Run already exists; use --resume: {output}")
    status = read_status(output)
    if status.get("status") == "completed":
        return None, True
    last = output / "checkpoints/last.pt"
    if last.is_file():
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        _resume_config(cfg, checkpoint.get("config"))
        epoch = int(checkpoint["epoch"])
        train = cfg["train"]
        horizon = int(train["epochs"])
        patience = int(train.get("early_stopping", {}).get("patience", 10))
        stale = int(checkpoint.get("training_state", {}).get("stale_epochs", 0))
        if epoch > horizon:
            raise ValueError(f"Checkpoint exceeds configured epoch horizon: {last}")
        if epoch == horizon or stale >= patience:
            history = checkpoint["history"]
            if [row["epoch"] for row in history] != list(range(1, epoch + 1)):
                raise ValueError(f"Cannot recover noncontiguous history: {last}")
            best = torch.load(
                output / "best.pt", map_location="cpu", weights_only=False
            )
            _resume_config(cfg, best.get("config"))
            best_epoch = int(best["epoch"])
            if (
                not 1 <= best_epoch <= epoch
                or best["metrics"] != history[best_epoch - 1]
            ):
                raise ValueError(
                    f"Selected checkpoint does not match history: {output}"
                )
            _write_history(output / "history.json", history)
            _write_run_status(
                output / "run_status.json",
                "completed",
                epoch=epoch,
                stopped_early=epoch < horizon,
                recovered_from_checkpoint=True,
            )
            print(f"[cagrad-pilot] recovered completed run {output}", flush=True)
            return None, True
        return last, False

    # Restart only when there is no evidence of a completed epoch. Preserve the
    # entire interrupted directory instead of erasing or overwriting it.
    allowed = {"config.yaml", "run_status.json", "history.json", "diagnostics.jsonl"}
    files = [path for path in output.rglob("*") if path.is_file()]
    if any(str(path.relative_to(output)) not in allowed for path in files):
        raise ValueError(
            f"Missing last checkpoint with other saved artifacts: {output}"
        )
    if int(status.get("epoch", 0)) > 0:
        raise ValueError(f"Missing checkpoint after reported progress: {output}")
    history = output / "history.json"
    if (
        history.exists()
        and history.read_text().strip()
        and json.loads(history.read_text()) != []
    ):
        raise ValueError(f"Missing checkpoint with saved epoch history: {output}")
    diagnostics = output / "diagnostics.jsonl"
    if diagnostics.exists():
        for line in diagnostics.read_text().splitlines():
            if line.strip() and json.loads(line).get("kind") != "run_metadata":
                raise ValueError(f"Missing checkpoint with epoch diagnostics: {output}")
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = output.with_name(f"{output.name}.interrupted-{suffix}")
    if archive.exists():
        raise FileExistsError(archive)
    output.rename(archive)
    print(f"[cagrad-pilot] archived run without checkpoint: {archive}", flush=True)
    return None, False


def summarize_run(condition: str, seed: int, output: Path) -> dict:
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    history = json.loads((output / "history.json").read_text())
    status = json.loads((output / "run_status.json").read_text())
    if status.get("status") != "completed":
        raise ValueError(f"Nonterminal run cannot enter the pilot summary: {output}")
    metrics = checkpoint["metrics"]["val"]
    return {
        "condition": condition,
        "seed": seed,
        "output_dir": str(output),
        "best_epoch": int(checkpoint["epoch"]),
        "initial_model_sha256": checkpoint.get("initial_model_sha256"),
        "best_val": metrics,
        "resources": {
            key: sum(row["train"][key] for row in history)
            for key in (
                "optimizer_steps",
                "forward_passes",
                "backward_passes",
                "wall_time_s",
                "examples",
            )
        },
        "history_sha256": hashlib.sha256(
            (output / "history.json").read_bytes()
        ).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(
            (output / "best.pt").read_bytes()
        ).hexdigest(),
        "metric_space": "normalized_target_coordinates",
    }


def write_summary(config: dict, output_root: Path) -> None:
    rows = []
    for seed in config["pilot"]["seeds"]:
        for condition in config["pilot"]["conditions"]:
            output = output_root / condition / f"seed_{seed}"
            if read_status(output).get("status") == "completed":
                rows.append(summarize_run(condition, seed, output))
    pairs = []
    for seed in config["pilot"]["seeds"]:
        matched = {r["condition"]: r for r in rows if r["seed"] == seed}
        if len(matched) != 2:
            continue
        base, candidate = matched["adamw"], matched["cagrad_adamw"]
        if (
            not base["initial_model_sha256"]
            or base["initial_model_sha256"] != candidate["initial_model_sha256"]
        ):
            raise ValueError(f"Paired initialization mismatch on seed {seed}")
        pairs.append(
            {
                "seed": seed,
                **{
                    metric: candidate["best_val"][metric] - base["best_val"][metric]
                    for metric in (
                        "worst_reference_rel_l2",
                        "mean_reference_rel_l2",
                        "rel_l2",
                    )
                },
                "train_wall_time_ratio": candidate["resources"]["wall_time_s"]
                / base["resources"]["wall_time_s"],
            }
        )
    intervals = {}
    if len(pairs) == 3:
        for metric in ("worst_reference_rel_l2", "mean_reference_rel_l2", "rel_l2"):
            values = [pair[metric] for pair in pairs]
            mean = statistics.mean(values)
            margin = 4.302652729911275 * statistics.stdev(values) / 3**0.5
            intervals[metric] = {
                "mean_delta": mean,
                "ci95": [mean - margin, mean + margin],
                "improved_seeds": sum(value < 0 for value in values),
                "n": 3,
            }
    payload = {
        "schema_version": "cagrad.parent-pilot-summary.v1",
        "test_access": "forbidden",
        "status": "completed" if len(rows) == 6 else "partial",
        "results": rows,
        "paired_deltas": pairs,
        "paired_intervals": intervals,
    }
    destination = output_root / "pilot_summary.json"
    atomic_write_text(destination, json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiment/cagrad_parent_pilot.yaml",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--condition", choices=("adamw", "cagrad_adamw"))
    parser.add_argument("--seed", type=int, choices=(18, 36, 67))
    args = parser.parse_args()
    config = load_pilot(args.config)
    output_root = ROOT / config["output_root"]
    output_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    provenance = {
        "config": config,
        "torch_version": str(torch.__version__),
        "scipy_version": scipy.__version__,
        "data_sha256": {
            f"{split}_{name}": hashlib.sha256(path.read_bytes()).hexdigest()
            for split, key in (("train", "train_path"), ("val", "val_path"))
            for name, path in (
                ("manifest", Path(config["data"][key]) / "shards_manifest.json"),
                (
                    "normalization",
                    Path(config["data"][key]).parent / "normalization_stats.json",
                ),
            )
        },
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "src/training/cagrad.py",
                "src/training/engine.py",
                "src/training/runner.py",
                "src/data/pooled_adapter.py",
                "src/data/reference_dataset.py",
                "src/utils/config.py",
                "src/utils/io.py",
                "scripts/run_cagrad_pilot.py",
            )
        },
    }
    with (output_root / ".pilot.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another CAGrad pilot process holds this output root"
            ) from exc
        protocol_path = output_root / "protocol.json"
        if protocol_path.exists():
            if json.loads(protocol_path.read_text()) != provenance:
                raise ValueError(
                    "CAGrad pilot code/config/runtime changed; use a new output root"
                )
        else:
            atomic_write_text(protocol_path, json.dumps(provenance, indent=2) + "\n")
        for seed in [args.seed] if args.seed else config["pilot"]["seeds"]:
            for condition in (
                [args.condition] if args.condition else config["pilot"]["conditions"]
            ):
                cfg = run_config(config, condition, seed)
                resume, completed = prepare_run(cfg, args.resume)
                if completed:
                    print(
                        f"[cagrad-pilot] skip completed {condition}/seed_{seed}",
                        flush=True,
                    )
                    write_summary(config, output_root)
                    continue
                seed_everything(seed)
                print(
                    f"[cagrad-pilot] start {condition}/seed_{seed} resumed={resume is not None}",
                    flush=True,
                )
                run_training(cfg, device, resume_path=resume)
                write_summary(config, output_root)
                print(f"[cagrad-pilot] completed {condition}/seed_{seed}", flush=True)
        write_summary(config, output_root)


if __name__ == "__main__":
    main()
