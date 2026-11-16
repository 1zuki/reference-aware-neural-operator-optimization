#!/usr/bin/env python
"""Run the bounded reference-gradient train/validation pilot."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.runner import run_training
from src.utils.device import resolve_device
from src.utils.seed import seed_everything


def _reject_test_path(path: str) -> None:
    if any(part.casefold() == "test" for part in Path(path).parts):
        raise ValueError(f"reference-gradient pilot refuses test path: {path}")


def _load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("reference-gradient pilot config must be a mapping")
    if config.get("gate", {}).get("test_access") != "forbidden":
        raise ValueError("pilot config must declare gate.test_access: forbidden")
    for key in ("train_path", "val_path"):
        _reject_test_path(str(config["data"][key]))
    if any(part.casefold() == "test" for part in Path(config["output_root"]).parts):
        raise ValueError("pilot output_root cannot contain a test component")
    return config


def _merge_results(previous: list[dict], current: list[dict]) -> list[dict]:
    merged = {(row["condition"], int(row["seed"])): row for row in previous}
    merged.update({(row["condition"], int(row["seed"])): row for row in current})
    return [merged[key] for key in sorted(merged)]


def _completed_run_reason(output_dir: Path, epoch_horizon: int) -> str | None:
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
    pilot = config["pilot"]
    device = resolve_device(str(args.device or config.get("device", "auto")))
    output_root = ROOT / str(config["output_root"])
    results = []
    seeds = (
        [args.seed]
        if args.seed is not None
        else [int(value) for value in pilot["seeds"]]
    )
    conditions = [args.condition] if args.condition else list(pilot["conditions"])
    for seed in seeds:
        for condition in conditions:
            if condition not in {"baseline", "gated_reference_gradient"}:
                raise ValueError(f"unknown reference-gradient condition: {condition}")
            run_config = copy.deepcopy(config)
            for key in ("pilot", "schema_version", "description", "gate"):
                run_config.pop(key, None)
            run_config["seed"] = seed
            run_config["device"] = str(device)
            run_config["output_dir"] = str(output_root / condition / f"seed_{seed}")
            run_config.setdefault("train", {})["epochs"] = int(pilot["epochs"])
            run_config["train"]["max_train_batches"] = int(pilot["max_train_batches"])
            run_config["train"].setdefault("reference_gradient_balancing", {})[
                "enabled"
            ] = condition == "gated_reference_gradient"
            resume_path = None
            if args.resume:
                completed_reason = _completed_run_reason(
                    output_root / condition / f"seed_{seed}", int(pilot["epochs"])
                )
                if completed_reason is not None:
                    print(
                        f"[reference-gradient-pilot] skip condition={condition} "
                        f"seed={seed} reason={completed_reason}",
                        flush=True,
                    )
                    continue
                resume_path = (
                    output_root / condition / f"seed_{seed}" / "checkpoints/last.pt"
                )
                if not resume_path.is_file():
                    output_dir = output_root / condition / f"seed_{seed}"
                    if output_dir.exists() and any(output_dir.iterdir()):
                        raise FileNotFoundError(
                            f"Cannot resume run without {resume_path}"
                        )
                    resume_path = None
            elif (output_root / condition / f"seed_{seed}").exists() and any(
                (output_root / condition / f"seed_{seed}").iterdir()
            ):
                raise FileExistsError(
                    f"Refusing to overwrite non-empty run: "
                    f"{output_root / condition / f'seed_{seed}'}"
                )
            seed_everything(seed)
            output = run_training(run_config, device, resume_path=resume_path)
            history = json.loads((output / "history.json").read_text(encoding="utf-8"))
            best = min(
                history,
                key=lambda row: float(row["val"]["worst_reference_rel_l2"]),
            )
            results.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "output_dir": str(output),
                    "resumed": resume_path is not None,
                    "best_epoch": int(best["epoch"]),
                    "best_val": {
                        key: value
                        for key, value in best["val"].items()
                        if key.startswith(
                            ("reference_", "mean_reference_", "worst_reference_")
                        )
                        or key in {"loss", "rmse", "mae", "rel_l2"}
                    },
                    "best_train": {
                        key: value
                        for key, value in best["train"].items()
                        if key.startswith("reference_gradient_")
                        or key
                        in {"loss", "wall_time_s", "forward_passes", "backward_passes"}
                    },
                }
            )
            print(
                f"[reference-gradient-pilot] condition={condition} seed={seed} "
                f"worst_rel_l2={best['val']['worst_reference_rel_l2']:.6g} "
                f"output={output}",
                flush=True,
            )
    summary_path = output_root / "pilot_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    previous = []
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8")).get(
            "results", []
        )
    summary_path.write_text(
        json.dumps({"results": _merge_results(previous, results)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[reference-gradient-pilot] summary={summary_path}")


if __name__ == "__main__":
    main()
