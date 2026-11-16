#!/usr/bin/env python
"""Run the matched train/validation spectral-weighting pilot."""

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


def _load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("spectral pilot config must be a mapping")
    if config.get("gate", {}).get("test_access") != "forbidden":
        raise ValueError("pilot config must declare gate.test_access: forbidden")
    for key in ("train_path", "val_path"):
        if any(part.casefold() == "test" for part in Path(config["data"][key]).parts):
            raise ValueError(f"pilot refuses test path: {config['data'][key]}")
    return config


def _merge_results(previous: list[dict], current: list[dict]) -> list[dict]:
    merged = {(row["condition"], int(row["seed"])): row for row in previous}
    merged.update({(row["condition"], int(row["seed"])): row for row in current})
    return [merged[key] for key in sorted(merged)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = _load_config(args.config)
    pilot = config["pilot"]
    device = resolve_device(str(args.device or config.get("device", "auto")))
    output_root = ROOT / str(config["output_root"])
    results = []
    for seed in (int(value) for value in pilot["seeds"]):
        for condition in pilot["conditions"]:
            if condition not in {"baseline", "spectral"}:
                raise ValueError(f"unknown spectral pilot condition: {condition}")
            run_config = copy.deepcopy(config)
            run_config.pop("pilot", None)
            run_config.pop("schema_version", None)
            run_config.pop("description", None)
            run_config.pop("gate", None)
            run_config["seed"] = seed
            run_config["device"] = str(device)
            run_config["output_dir"] = str(output_root / condition / f"seed_{seed}")
            run_config.setdefault("train", {})["epochs"] = int(pilot["epochs"])
            run_config["train"]["max_train_batches"] = int(pilot["max_train_batches"])
            run_config["train"]["loss"] = (
                "spectral_weighted_mse"
                if condition == "spectral"
                else "horizon_weighted_mse"
            )
            seed_everything(seed)
            output = run_training(run_config, device)
            history = json.loads((output / "history.json").read_text(encoding="utf-8"))
            best = min(
                history, key=lambda row: float(row["val"]["worst_reference_rel_l2"])
            )
            results.append(
                {
                    "condition": condition,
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
                f"[spectral-pilot] condition={condition} seed={seed} "
                f"worst_rel_l2={best['val']['worst_reference_rel_l2']:.6g} output={output}",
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
    print(f"[spectral-pilot] summary={summary_path}")


if __name__ == "__main__":
    main()
