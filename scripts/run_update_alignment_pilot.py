#!/usr/bin/env python
"""Run the train/validation-only post-Adam update-alignment pilot."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.runner import run_training
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.seed import seed_everything


def _reject_test_path(path: str) -> None:
    if any(part.casefold() == "test" for part in Path(path).parts):
        raise ValueError(f"update-alignment pilot refuses test path: {path}")


def _load_config(path: Path) -> dict:
    config = load_config(path)
    if config.get("gate", {}).get("test_access") != "forbidden":
        raise ValueError("pilot config must declare gate.test_access: forbidden")
    for key in ("train_path", "val_path"):
        _reject_test_path(str(config["data"][key]))
    if any(part.casefold() == "test" for part in Path(config["output_root"]).parts):
        raise ValueError("pilot output_root cannot contain a test component")
    return config


def _completed(output_dir: Path, epochs: int) -> bool:
    status_path = output_dir / "run_status.json"
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            status = {}
        if isinstance(status, dict) and status.get("status") == "completed":
            return True
    history_path = output_dir / "history.json"
    if history_path.is_file():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            history = []
        return bool(history and int(history[-1].get("epoch", 0)) >= epochs)
    return False


def _merge_results(previous: list[dict], current: list[dict]) -> list[dict]:
    merged = {(row["condition"], int(row["seed"])): row for row in previous}
    merged.update({(row["condition"], int(row["seed"])): row for row in current})
    return [merged[key] for key in sorted(merged)]


def _summarize_run(condition: str, seed: int, output: Path) -> dict:
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    best = min(history, key=lambda row: float(row["val"]["rel_l2"]))
    return {
        "condition": condition,
        "seed": seed,
        "output_dir": str(output),
        "best_epoch": int(best["epoch"]),
        "best_val": {
            key: value
            for key, value in best["val"].items()
            if key.startswith(("reference_", "mean_reference_", "worst_reference_"))
            or key in {"loss", "rel_l2"}
        },
        "best_train": {
            key: value
            for key, value in best["train"].items()
            if key.startswith(
                (
                    "reference_update_alignment",
                    "reference_proposal_blend",
                    "reference_finite_step",
                    "reference_horizon_finite_step",
                    "reference_proposal_blend_loss",
                )
            )
            or key in {"loss", "wall_time_s", "backward_passes", "forward_passes"}
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--condition",
        choices=(
            "baseline",
            "update_alignment",
            "proposal_blend",
            "finite_step_proposal",
            "horizon_aware_proposal",
            "loss_gated_proposal",
        ),
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = _load_config(args.config)
    pilot = config["pilot"]
    device = resolve_device(str(args.device or config.get("device", "auto")))
    output_root = ROOT / str(config["output_root"])
    seeds = (
        [args.seed]
        if args.seed is not None
        else [int(value) for value in pilot["seeds"]]
    )
    conditions = [args.condition] if args.condition else list(pilot["conditions"])
    results = []
    for seed in seeds:
        for condition in conditions:
            run_config = copy.deepcopy(config)
            for key in ("pilot", "schema_version", "description", "gate"):
                run_config.pop(key, None)
            output_dir = output_root / condition / f"seed_{seed}"
            run_config["seed"] = seed
            run_config["device"] = str(device)
            run_config["output_dir"] = str(output_dir)
            run_config["train"]["epochs"] = int(pilot["epochs"])
            run_config["train"]["max_train_batches"] = int(pilot["max_train_batches"])
            run_config["train"]["reference_update_alignment"]["enabled"] = (
                condition != "baseline"
            )
            resume_path = None
            if args.resume:
                if _completed(output_dir, int(pilot["epochs"])):
                    print(f"[update-alignment-pilot] skip completed {output_dir}")
                    results.append(_summarize_run(condition, seed, output_dir))
                    continue
                resume_path = output_dir / "checkpoints/last.pt"
                if not resume_path.is_file():
                    if output_dir.exists() and any(output_dir.iterdir()):
                        raise FileNotFoundError(
                            f"Cannot resume run without {resume_path}"
                        )
                    resume_path = None
            elif output_dir.exists() and any(output_dir.iterdir()):
                raise FileExistsError(
                    f"Refusing to overwrite non-empty run: {output_dir}"
                )
            seed_everything(seed)
            output = run_training(run_config, device, resume_path=resume_path)
            results.append(_summarize_run(condition, seed, output))
            print(
                f"[update-alignment-pilot] condition={condition} seed={seed} "
                f"worst_rel_l2={results[-1]['best_val']['worst_reference_rel_l2']:.6g} "
                f"output={output}",
                flush=True,
            )
    summary_path = output_root / "pilot_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    previous: list[dict] = []
    if summary_path.is_file():
        try:
            saved = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = {}
        if isinstance(saved, dict) and isinstance(saved.get("results"), list):
            previous = [row for row in saved["results"] if isinstance(row, dict)]
    ordered = _merge_results(previous, results)
    summary_path.write_text(
        json.dumps({"results": ordered}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[update-alignment-pilot] summary={summary_path}")


if __name__ == "__main__":
    main()
