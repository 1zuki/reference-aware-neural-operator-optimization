#!/usr/bin/env python
"""Run or resume the full reference-gradient confirmation matrix."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.runner import run_training
from src.utils.device import resolve_device
from src.utils.seed import seed_everything


def _reject_test_path(path: str) -> None:
    if any(part.casefold() == "test" for part in Path(path).parts):
        raise ValueError(f"confirmation refuses test path: {path}")


def _load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("confirmation config must be a mapping")
    if config.get("gate", {}).get("test_access") != "forbidden":
        raise ValueError("confirmation config must declare test_access: forbidden")
    for key in ("train_path", "val_path"):
        _reject_test_path(str(config["data"][key]))
    if any(part.casefold() == "test" for part in Path(config["output_root"]).parts):
        raise ValueError("confirmation output_root cannot contain a test component")
    return config


def _completed_run_reason(output_dir: Path, epoch_horizon: int) -> str | None:
    """Return why a run is complete, using terminal status or history."""
    status_path = output_dir / "run_status.json"
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            status = {}
        if isinstance(status, dict) and status.get("status") == "completed":
            return "run_status_completed"

    history_path = output_dir / "history.json"
    if history_path.is_file():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            history = []
        if isinstance(history, list) and history:
            last = history[-1]
            if isinstance(last, dict) and int(last.get("epoch", 0)) >= epoch_horizon:
                return "history_reached_epoch_horizon"
    return None


def _run_one(
    config: dict[str, Any],
    condition: str,
    seed: int,
    device,
    resume: bool,
) -> None:
    confirmation = config["confirmation"]
    run_config = copy.deepcopy(config)
    for key in ("confirmation", "schema_version", "description", "gate"):
        run_config.pop(key, None)
    run_config["seed"] = int(seed)
    run_config["device"] = str(device)
    output_dir = ROOT / str(config["output_root"]) / condition / f"seed_{seed}"
    run_config["output_dir"] = str(output_dir)
    run_config.setdefault("train", {})["epochs"] = int(confirmation["epochs"])
    run_config["train"]["max_train_batches"] = int(confirmation["max_train_batches"])
    run_config["train"].setdefault("reference_gradient_balancing", {})["enabled"] = (
        condition == "gated_reference_gradient"
    )
    resume_path = None
    if resume:
        completed_reason = _completed_run_reason(
            output_dir, int(confirmation["epochs"])
        )
        if completed_reason is not None:
            print(
                json.dumps(
                    {
                        "condition": condition,
                        "seed": seed,
                        "output": str(output_dir),
                        "resumed": False,
                        "skipped": True,
                        "reason": completed_reason,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return
        resume_path = output_dir / "checkpoints/last.pt"
        if not resume_path.is_file():
            if output_dir.exists() and any(output_dir.iterdir()):
                raise FileNotFoundError(
                    f"Cannot resume {condition}/seed_{seed}: {resume_path}"
                )
            resume_path = None
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty confirmation run: {output_dir}"
        )
    seed_everything(int(seed))
    output = run_training(run_config, device, resume_path=resume_path)
    print(
        json.dumps(
            {
                "condition": condition,
                "seed": seed,
                "resumed": resume_path is not None,
                "output": str(output),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--condition",
        choices=("baseline", "gated_reference_gradient"),
        default=None,
    )
    parser.add_argument("--seed", type=int, choices=(18, 36, 67), default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume incomplete runs from checkpoints/last.pt and skip completed runs",
    )
    args = parser.parse_args()
    config = _load_config(args.config)
    confirmation = config["confirmation"]
    conditions = (
        [args.condition] if args.condition else list(confirmation["conditions"])
    )
    seeds = (
        [args.seed]
        if args.seed is not None
        else [int(x) for x in confirmation["seeds"]]
    )
    device = resolve_device(str(args.device or config.get("device", "auto")))
    for condition in conditions:
        if condition not in {"baseline", "gated_reference_gradient"}:
            raise ValueError(f"unknown condition: {condition}")
        for seed in seeds:
            _run_one(config, condition, int(seed), device, args.resume)


if __name__ == "__main__":
    main()
