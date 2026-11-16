#!/usr/bin/env python
"""Run the bounded reference-Pareto train/validation pilot."""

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
        raise ValueError(f"Pareto pilot refuses test path: {path}")


def _load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("pilot config must be a mapping")
    if config.get("gate", {}).get("test_access") != "forbidden":
        raise ValueError("pilot config must declare gate.test_access: forbidden")
    for key in ("train_path", "val_path"):
        _reject_test_path(str(config["data"][key]))
    if any(part.casefold() == "test" for part in Path(config["output_root"]).parts):
        raise ValueError("pilot output_root cannot contain a test component")
    return config


def _merge_results(previous: list[dict], current: list[dict]) -> list[dict]:
    merged = {(float(row["alpha"]), int(row["seed"])): row for row in previous}
    merged.update({(float(row["alpha"]), int(row["seed"])): row for row in current})
    return [merged[key] for key in sorted(merged)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = _load_config(args.config)
    pilot = config["pilot"]
    preferences = [float(value) for value in pilot["preferences"]]
    seeds = [int(value) for value in pilot["seeds"]]
    output_root = ROOT / str(config["output_root"])
    device = resolve_device(str(args.device or config.get("device", "auto")))
    results = []
    for seed in seeds:
        for alpha in preferences:
            run_config = copy.deepcopy(config)
            run_config.pop("pilot", None)
            run_config.pop("schema_version", None)
            run_config.pop("description", None)
            run_config.pop("gate", None)
            run_config["seed"] = seed
            run_config["device"] = str(device)
            run_config["output_dir"] = str(
                output_root / f"alpha_{alpha:g}" / f"seed_{seed}"
            )
            run_config.setdefault("train", {})["epochs"] = int(pilot["epochs"])
            run_config["train"]["max_train_batches"] = int(pilot["max_train_batches"])
            run_config["train"]["pareto_alpha"] = alpha
            seed_everything(seed)
            output = run_training(run_config, device)
            history = json.loads((output / "history.json").read_text(encoding="utf-8"))
            best = min(
                history, key=lambda row: float(row["val"]["worst_reference_rel_l2"])
            )
            results.append(
                {
                    "alpha": alpha,
                    "seed": seed,
                    "output_dir": str(output),
                    "best_epoch": int(best["epoch"]),
                    "best_val": {
                        key: value
                        for key, value in best["val"].items()
                        if key.startswith(
                            ("reference_", "mean_reference_", "worst_reference_")
                        )
                        or key in {"loss", "rmse", "mae", "rel_l2"}
                    },
                }
            )
            print(
                f"[pareto-pilot] alpha={alpha:g} seed={seed} "
                f"worst_rel_l2={best['val']['worst_reference_rel_l2']:.6g} "
                f"output={output}",
                flush=True,
            )
    summary_path = output_root / "pilot_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    previous = []
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        previous = saved.get("results", [])
    ordered = _merge_results(previous, results)
    summary_path.write_text(
        json.dumps({"results": ordered}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[pareto-pilot] summary={summary_path}")


if __name__ == "__main__":
    main()
