#!/usr/bin/env python
"""Plan independent optimizer jobs; train only with --execute and an explicit job."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scipy
import torch

from scripts.run_cagrad_pilot import prepare_run, read_status, summarize_run
from src.training.runner import run_training
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.io import atomic_write_text
from src.utils.seed import seed_everything

CONDITIONS = {
    "adamw": ("none", "adamw"),
    "cagrad_adamw": ("cagrad", "adamw"),
    "pcgrad_adamw": ("pcgrad", "adamw"),
    "config_adamw": ("config", "adamw"),
    "cagrad_adam": ("cagrad", "adam"),
    "cagrad_madam_adam": ("cagrad_madam", "adam"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_hashes(config: dict) -> dict:
    return {
        f"{split}_{name}": digest(path)
        for split, key in (("train", "train_path"), ("val", "val_path"))
        for name, path in (
            ("manifest", Path(config["data"][key]) / "shards_manifest.json"),
            (
                "normalization",
                Path(config["data"][key]).parent / "normalization_stats.json",
            ),
        )
    }


def load_campaign(path: Path) -> dict:
    config = load_config(path)
    if config.get("gate", {}).get("test_access") != "forbidden":
        raise ValueError("Optimizer evaluation requires forbidden test access")
    for key, split in (("train_path", "train"), ("val_path", "val")):
        path = Path(config["data"][key])
        path = path if path.is_absolute() else ROOT / path
        if any(
            p.lower() == "test"
            or "fresh_test" in p.lower()
            or p.lower().endswith("_test")
            for p in path.resolve().parts
        ):
            raise ValueError(f"Refusing test-data path before opening it: {path}")
        manifest = json.loads((path / "shards_manifest.json").read_text())
        if manifest.get("split") != split:
            raise ValueError(f"Expected a {split} manifest: {path}")
        config["data"][key] = str(path)
    campaign = config["campaign"]
    conditions, seeds = campaign["conditions"], campaign["seeds"]
    if not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("Conditions must be nonempty and unique")
    if set(conditions) - CONDITIONS.keys():
        raise ValueError("Unsupported optimizer condition")
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or s < 0 for s in seeds)
    ):
        raise ValueError("Seeds must be distinct nonnegative integers")
    if not config["data"].get("parent_row_sampling") or config["data"].get(
        "reference_subset"
    ):
        raise ValueError(
            "The primary evaluation requires all three balanced reference rows"
        )
    if config["data"]["batch_size"] % 3:
        raise ValueError("Batch size must be divisible by three")
    if campaign["epochs"] < 1 or campaign["max_train_batches"] < 1:
        raise ValueError("Epoch and batch budgets must be positive")
    if config["train"]["early_stopping"]["patience"] <= campaign["epochs"]:
        raise ValueError("The fixed-horizon campaign must not stop early")
    for method, control in campaign["controls"].items():
        if method not in conditions or control not in conditions:
            raise ValueError("Each declared comparison must have its control")
    return config


def run_config(config: dict, condition: str, seed: int) -> dict:
    cfg = copy.deepcopy(config)
    campaign = cfg.pop("campaign")
    for key in ("pilot", "gate", "schema_version", "description", "output_root"):
        cfg.pop(key, None)
    method, optimizer = CONDITIONS[condition]
    cfg["seed"] = seed
    cfg["output_dir"] = str(ROOT / config["output_root"] / condition / f"seed_{seed}")
    train = cfg["train"]
    train["epochs"], train["max_train_batches"] = (
        campaign["epochs"],
        campaign["max_train_batches"],
    )
    train["optimizer"] = optimizer
    train["cagrad"]["enabled"] = False
    train["multiobjective"]["method"] = method
    if optimizer == "adam":
        train["weight_decay"] = 0.0
    return cfg


def scientific_contract(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    data = cfg["data"]
    for key in (
        "train_path",
        "val_path",
        "fast_cache_dir",
        "num_workers",
        "persistent_workers",
    ):
        data.pop(key, None)
    train = cfg["train"]
    for key in (
        "multiobjective",
        "cagrad",
        "reference_gradient_balancing",
        "log_epochs",
        "record_initial_state",
    ):
        train.pop(key, None)
    train.setdefault("optimizer", "adamw")
    return {"seed": cfg["seed"], "data": data, "model": cfg["model"], "train": train}


def inspect_reuse(config: dict, condition: str, seed: int, reuse_root: Path | None):
    if reuse_root is None or condition not in {"adamw", "cagrad_adamw"}:
        return None
    protocol_path = reuse_root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if data_hashes(config) != protocol["data_sha256"]:
        raise ValueError("Reuse source dataset/normalization hashes differ")
    if seed not in protocol["config"]["pilot"]["seeds"]:
        return None
    output = reuse_root / condition / f"seed_{seed}"
    status = read_status(output).get("status", "pending")
    if status != "completed":
        # The original campaign still owns these jobs, even before it starts them.
        return {"state": f"external_{status}", "output_dir": str(output)}
    row = summarize_run(condition, seed, output)
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    old_cfg = checkpoint["config"]
    if old_cfg["train"].get("reference_gradient_balancing", {}).get("enabled"):
        raise ValueError("Reuse source has a different enabled gradient policy")
    if scientific_contract(old_cfg) != scientific_contract(
        run_config(config, condition, seed)
    ):
        raise ValueError(f"Reuse scientific contract mismatch: {output}")
    enabled = bool(old_cfg["train"].get("cagrad", {}).get("enabled"))
    if enabled != (condition == "cagrad_adamw"):
        raise ValueError(f"Reuse optimizer identity mismatch: {output}")
    if enabled and old_cfg["train"]["cagrad"] != {
        "enabled": True,
        **config["train"]["multiobjective"]["cagrad"],
    }:
        raise ValueError("Reuse CAGrad settings differ")
    history = json.loads((output / "history.json").read_text())
    if (
        len(history) != config["campaign"]["epochs"]
        or [r["epoch"] for r in history] != list(range(1, len(history) + 1))
        or row["resources"]["optimizer_steps"]
        != len(history) * config["campaign"]["max_train_batches"]
        or not row["initial_model_sha256"]
        or checkpoint["metrics"] != history[row["best_epoch"] - 1]
    ):
        raise ValueError(f"Reuse history/checkpoint budget mismatch: {output}")
    return {
        "state": "reused",
        "output_dir": str(output),
        "protocol_sha256": digest(protocol_path),
        "result": row,
    }


def plan_jobs(config: dict, reuse_root: Path | None = None) -> list:
    return [
        {
            "index": index,
            "condition": condition,
            "seed": seed,
            "output_dir": run_config(config, condition, seed)["output_dir"],
            "reuse": inspect_reuse(config, condition, seed, reuse_root),
        }
        for index, (condition, seed) in enumerate(
            (c, s)
            for s in config["campaign"]["seeds"]
            for c in config["campaign"]["conditions"]
        )
    ]


def freeze_protocol(config: dict, root: Path) -> None:
    source_paths = sorted((ROOT / "src").rglob("*.py")) + [
        Path(__file__).resolve(),
        ROOT / "scripts/run_cagrad_pilot.py",
    ]
    provenance = {
        "config": config,
        "data_sha256": data_hashes(config),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        "torch_version": str(torch.__version__),
        "scipy_version": scipy.__version__,
        "method_sources_sha256": digest(
            ROOT / "configs/benchmark/published_optimizer_sources.json"
        ),
    }
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".protocol.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "protocol.json"
        if path.exists():
            if json.loads(path.read_text()) != provenance:
                raise ValueError(
                    "Frozen evaluation code/config/data changed; use a new root"
                )
        else:
            atomic_write_text(path, json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiment/published_optimizers_256.yaml",
    )
    parser.add_argument("--reuse-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--job-index", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--write-manifest", type=Path)
    args = parser.parse_args()
    config = load_campaign(args.config)
    jobs = plan_jobs(config, args.reuse_root)
    if args.write_manifest:
        atomic_write_text(args.write_manifest, json.dumps(jobs, indent=2) + "\n")
    if not args.execute:
        print(json.dumps(jobs, indent=2))
        return
    selected = [
        j
        for j in jobs
        if (
            j["index"] == args.job_index
            if args.job_index is not None
            else (j["condition"], j["seed"]) == (args.condition, args.seed)
        )
    ]
    if len(selected) != 1:
        parser.error(
            "--execute requires one declared --job-index or --condition/--seed pair"
        )
    job = selected[0]
    if job["reuse"] is not None:
        print(json.dumps(job, indent=2))
        if job["reuse"]["state"] != "reused":
            raise RuntimeError(
                "This job belongs to the external campaign; do not duplicate it"
            )
        return
    root = ROOT / config["output_root"]
    freeze_protocol(config, root)
    with (root / f".{job['condition']}_{job['seed']}.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this evaluation job") from exc
        cfg = run_config(config, job["condition"], job["seed"])
        resume, completed = prepare_run(cfg, args.resume)
        if not completed:
            seed_everything(job["seed"])
            run_training(cfg, resolve_device(args.device), resume_path=resume)
        result = summarize_run(job["condition"], job["seed"], Path(cfg["output_dir"]))
        atomic_write_text(
            Path(cfg["output_dir"]) / "result.json", json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
