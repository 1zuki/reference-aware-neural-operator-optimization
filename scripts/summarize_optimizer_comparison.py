#!/usr/bin/env python
"""Compare completed optimizer runs at their configured checkpoint rule."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.summarize_gate_a import _describe
from src.training.runner import _checkpoint_metric_value
from src.utils.config import load_config


def _best_row(history: list[dict], train_config: dict) -> dict:
    metric = str(train_config.get("checkpoint_metric", "val_rel_l2"))
    min_delta = float(train_config.get("early_stopping", {}).get("min_delta", 0.0))
    best_value = math.inf
    selected = None
    for row in history:
        value = _checkpoint_metric_value(row, metric)
        if not math.isfinite(value):
            raise ValueError("non-finite checkpoint metric in history")
        if value < best_value - min_delta:
            selected = row
            best_value = value
    if selected is None:
        raise ValueError("history must contain a selectable checkpoint")
    return selected


def _load_run(path: Path) -> dict[str, Any]:
    config = load_config(path / "config.yaml")
    status = json.loads((path / "run_status.json").read_text())
    history_path = path / "history.json"
    history = json.loads(history_path.read_text())
    if status.get("status") != "completed":
        raise ValueError(f"run is incomplete: {path}")
    epochs = int(config["train"]["epochs"])
    if not isinstance(history, list) or [row.get("epoch") for row in history] != list(
        range(1, epochs + 1)
    ):
        raise ValueError(f"run must contain every configured epoch: {path}")
    if int(status.get("epoch", -1)) != epochs:
        raise ValueError(f"run status disagrees with history: {path}")
    for checkpoint in ("best.pt", "checkpoints/last.pt"):
        if not (path / checkpoint).is_file():
            raise FileNotFoundError(path / checkpoint)
    return {
        "path": str(path.resolve()),
        "config": config,
        "history": history,
        "best": _best_row(history, config["train"]),
        "history_sha256": hashlib.sha256(history_path.read_bytes()).hexdigest(),
    }


def _contract(config: dict) -> dict:
    contract = copy.deepcopy(
        {key: config[key] for key in ("seed", "data", "model", "train")}
    )
    for key in ("num_workers", "persistent_workers", "fast_cache_dir"):
        contract["data"].pop(key, None)
    contract["train"].pop("reference_update_alignment", None)
    balancing = contract["train"].pop("reference_gradient_balancing", {})
    if balancing.get("enabled", False):
        raise ValueError("comparison requires reference-gradient balancing disabled")
    for key in ("train_path", "val_path"):
        contract["data"][key] = str(Path(contract["data"][key]).resolve())
    return contract


def compare_runs(pairs: list[tuple[Path, Path]]) -> dict[str, Any]:
    if not pairs:
        raise ValueError("at least one run pair is required")
    rows = []
    seen = set()
    for baseline_path, candidate_path in pairs:
        baseline = _load_run(baseline_path)
        candidate = _load_run(candidate_path)
        if _contract(baseline["config"]) != _contract(candidate["config"]):
            raise ValueError(
                f"scientific contracts differ: {baseline_path}, {candidate_path}"
            )
        seed = int(baseline["config"]["seed"])
        if seed in seen:
            raise ValueError(f"duplicate seed in comparison: {seed}")
        seen.add(seed)
        baseline_policy = baseline["config"]["train"].get(
            "reference_update_alignment", {}
        )
        if baseline_policy.get("enabled", False):
            raise ValueError("baseline must use ordinary AdamW")
        for base_epoch, candidate_epoch in zip(
            baseline["history"], candidate["history"]
        ):
            for key in ("examples", "optimizer_steps"):
                if base_epoch["train"][key] != candidate_epoch["train"][key]:
                    raise ValueError(f"per-epoch {key} budget differs for seed {seed}")
        metrics = {
            key
            for key in baseline["best"]["val"]
            if key
            in {"loss", "rel_l2", "mean_reference_rel_l2", "worst_reference_rel_l2"}
            or (key.startswith("reference_") and key.endswith("_rel_l2"))
        }
        if not metrics <= candidate["best"]["val"].keys():
            raise ValueError(f"candidate metrics are missing for seed {seed}")
        metric_values = {}
        for metric in sorted(metrics):
            base_value = float(baseline["best"]["val"][metric])
            candidate_value = float(candidate["best"]["val"][metric])
            if not all(math.isfinite(value) for value in (base_value, candidate_value)):
                raise ValueError(f"non-finite validation metric for seed {seed}")
            metric_values[metric] = {
                "baseline": base_value,
                "candidate": candidate_value,
                "candidate_minus_baseline": candidate_value - base_value,
            }
        resources = {}
        for field in ("wall_time_s", "backward_passes", "optimizer_steps", "examples"):
            base_total = sum(float(row["train"][field]) for row in baseline["history"])
            candidate_total = sum(
                float(row["train"][field]) for row in candidate["history"]
            )
            resources[field] = {
                "baseline_total": base_total,
                "candidate_total": candidate_total,
                "candidate_over_baseline": candidate_total / base_total
                if base_total
                else None,
            }
        rows.append(
            {
                "seed": seed,
                "baseline_path": baseline["path"],
                "candidate_path": candidate["path"],
                "baseline_history_sha256": baseline["history_sha256"],
                "candidate_history_sha256": candidate["history_sha256"],
                "checkpoint_metric": baseline["config"]["train"].get(
                    "checkpoint_metric", "val_rel_l2"
                ),
                "baseline_selected_epoch": baseline["best"]["epoch"],
                "candidate_selected_epoch": candidate["best"]["epoch"],
                "metrics": metric_values,
                "resources": resources,
            }
        )
    common_metrics = set.intersection(*(set(row["metrics"]) for row in rows))
    summary = {}
    for metric in sorted(common_metrics):
        differences = [
            row["metrics"][metric]["candidate_minus_baseline"] for row in rows
        ]
        summary[metric] = {
            **_describe(differences),
            "degrees_of_freedom": len(differences) - 1,
            "improved_seeds": sum(value < 0 for value in differences),
            "deltas": differences,
        }
    return {
        "schema_version": "optimizer-paired-comparison.v1",
        "sampling_unit": "paired training seed on fixed train/validation splits",
        "interval_method": "two-sided Student t, df = seed count minus one",
        "interpretation": "descriptive exploratory intervals; seed replication does not measure split uncertainty",
        "runs": rows,
        "metrics": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        nargs=2,
        type=Path,
        required=True,
        metavar=("BASELINE_RUN", "CANDIDATE_RUN"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_runs(args.pair)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for metric in ("worst_reference_rel_l2", "mean_reference_rel_l2"):
        print(metric, json.dumps(report["metrics"][metric]))


if __name__ == "__main__":
    main()
