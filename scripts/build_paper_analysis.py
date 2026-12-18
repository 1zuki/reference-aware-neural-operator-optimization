#!/usr/bin/env python
"""Build the paper analysis table and four evidence figures.

The script reads completed train/validation artifacts and imports one existing
parent-project prior-test summary for contextual reference frequencies. It
does not open any test data root, start training, or change an existing run.
The output is one row per seed/condition in JSON and CSV, plus four editable
SVG figures and PNG renderings when ImageMagick is available.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import shutil
import statistics
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
REFERENCES = ("hydrostatic", "muscl_hr", "boussinesq")
REFERENCE_LABELS = {
    "hydrostatic": "Hydrostatic",
    "muscl_hr": "MUSCL-HR",
    "boussinesq": "Boussinesq",
}
T_CRITICAL_95 = {1: 0.0, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def reject_test_path(path: Path) -> None:
    if any(part.casefold() == "test" for part in path.parts):
        raise ValueError(f"analysis refuses test paths: {path}")


def describe(values: Iterable[float]) -> dict[str, Any]:
    values = [float(value) for value in values]
    result: dict[str, Any] = {"n": len(values)}
    if not values:
        return result
    mean = statistics.fmean(values)
    result.update({"mean": mean, "std": 0.0 if len(values) == 1 else statistics.stdev(values)})
    if len(values) > 1:
        sem = result["std"] / math.sqrt(len(values))
        margin = T_CRITICAL_95.get(len(values), 1.96) * sem
        result["sem"] = sem
        result["ci95"] = [mean - margin, mean + margin]
    else:
        result["sem"] = None
        result["ci95"] = None
    result["values"] = values
    return result


def load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"selected checkpoint is missing: {path}")
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"invalid checkpoint payload: {path}")
    return checkpoint


def history_resources(history: list[dict[str, Any]]) -> dict[str, float]:
    fields = ("optimizer_steps", "forward_passes", "backward_passes", "examples", "wall_time_s")
    values: dict[str, float] = {}
    for field in fields:
        values[f"train_{field}"] = sum(
            float(row.get("train", {}).get(field, 0.0) or 0.0) for row in history
        )
    values["validation_wall_time_s"] = sum(
        float(row.get("val", {}).get("wall_time_s", 0.0) or 0.0) for row in history
    )
    return values


def metric_fields(validation: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in ("loss", "mae", "rmse", "rel_l2", "mean_reference_rel_l2", "worst_reference_rel_l2"):
        if metric in validation:
            output[metric] = float(validation[metric])
    for index, reference in enumerate(REFERENCES):
        for metric in ("mse", "mae", "rmse", "rel_l2"):
            key = f"reference_{index}_{metric}"
            if key in validation:
                output[f"{reference}_{metric}"] = float(validation[key])
    for metric in ("mse", "mae", "rmse", "rel_l2"):
        values = [output[f"{reference}_{metric}"] for reference in REFERENCES if f"{reference}_{metric}" in output]
        if len(values) == len(REFERENCES):
            output.setdefault(f"mean_reference_{metric}", float(statistics.fmean(values)))
            output.setdefault(f"worst_reference_{metric}", float(max(values)))
    if output:
        output["metric_space"] = "normalized_target_coordinates"
    return output


def run_row(
    run_dir: Path,
    *,
    block: str,
    condition: str,
    role: str,
    source_artifact: Path,
    evidence_class: str,
    reviewed_status: str | None = None,
) -> dict[str, Any]:
    reject_test_path(run_dir)
    history_path = run_dir / "history.json"
    status_path = run_dir / "run_status.json"
    history = read_json(history_path)
    status = read_json(status_path) if status_path.is_file() else {}
    if not isinstance(history, list) or not history:
        raise ValueError(f"invalid history: {history_path}")
    checkpoint_path = run_dir / "best.pt"
    checkpoint = load_checkpoint(checkpoint_path)
    selected = checkpoint.get("metrics")
    checkpoint_epoch = checkpoint.get("epoch")
    if not isinstance(selected, dict):
        raise TypeError(f"checkpoint metrics have invalid type: {checkpoint_path}")
    if not isinstance(selected.get("val"), dict):
        raise TypeError(f"checkpoint validation metrics have invalid type: {checkpoint_path}")
    raw_selected_epoch = checkpoint_epoch if checkpoint_epoch is not None else selected.get("epoch")
    if raw_selected_epoch is None:
        raise ValueError(f"checkpoint has no selected epoch: {checkpoint_path}")
    selected_epoch = int(raw_selected_epoch)
    if int(selected.get("epoch", selected_epoch)) != selected_epoch:
        raise ValueError(f"checkpoint epoch and saved metric epoch disagree: {checkpoint_path}")
    resources = history_resources(history)
    current_status = str(status.get("status", "missing"))
    row: dict[str, Any] = {
        "block": block,
        "condition": condition,
        "role": role,
        "seed": int(run_dir.name.removeprefix("seed_")),
        "split": "train_validation",
        "test_access": "forbidden",
        "evidence_class": evidence_class,
        "best_epoch": selected_epoch,
        "checkpoint_epoch": selected_epoch,
        "selected_epoch_source": "best_checkpoint",
        "source_artifact": rel(source_artifact),
        "run_dir": rel(run_dir),
        "history_path": rel(history_path),
        "run_status_path": rel(status_path),
        "status_current": current_status,
        "status_reviewed": reviewed_status or current_status,
        "status_discrepancy": bool(reviewed_status and reviewed_status != current_status),
        "status_basis": str(status.get("status_basis", "run_status")),
        "latest_attempt_status": str(status.get("latest_attempt_status", current_status)),
        "latest_attempt_error_type": status.get("latest_attempt_error_type"),
        "latest_attempt_started_at": status.get("latest_attempt_started_at"),
        "latest_attempt_finished_at": status.get("latest_attempt_finished_at"),
        "checkpoint": rel(checkpoint_path),
    }
    row.update(metric_fields(selected["val"]))
    row.update(resources)
    diagnostics = selected.get("train", {}).get("update_diagnostics", {})
    if "parameter_count" in diagnostics:
        row["parameter_count"] = int(diagnostics["parameter_count"])
    row["history_epochs"] = len(history)
    return row


def reviewed_gate_a_status() -> dict[str, str]:
    path = ROOT / "configs/generated/gate_a_parent_trainval/gate_a_review.json"
    payload = read_json(path)
    statuses: dict[str, str] = {}
    for item in payload.get("artifact_validation", {}).get("artifacts", []):
        statuses[str(item["label"])] = "completed" if item.get("final_ready") else str(item.get("status", "unknown"))
    return statuses


def collect_gate_a(rows: list[dict[str, Any]]) -> None:
    statuses = reviewed_gate_a_status()
    run_map = {
        "anonymous": ROOT / "experiments/gate_a/anonymous_equal_updates",
        "conditioned": ROOT / "experiments/gate_a/conditioned_equal_updates",
        "shared_trunk_heads": ROOT / "experiments/gate_a/shared_trunk_heads",
        "independent": ROOT / "experiments/gate_a/independent",
    }
    source = ROOT / "configs/generated/gate_a_parent_trainval/gate_a_review.json"
    for condition, base in run_map.items():
        for seed in (18, 36, 67):
            run_dir = base / f"seed_{seed}"
            label = f"{condition}_seed_{seed}"
            row = run_row(
                run_dir,
                block="model_contract",
                condition=condition,
                role="model_control",
                source_artifact=source,
                evidence_class="reviewed_gate_a",
                reviewed_status=statuses.get(label),
            )
            rows.append(row)


def collect_pilot_rows(
    rows: list[dict[str, Any]],
    summary_path: Path,
    *,
    block: str,
    condition_override: str | None = None,
    role: str = "optimizer_comparator",
    evidence_class: str = "train_validation_pilot",
) -> None:
    payload = read_json(summary_path)
    for result in payload.get("results", []):
        if "seed" not in result or "best_val" not in result:
            continue
        condition = condition_override or str(result.get("condition", "unknown"))
        row: dict[str, Any] = {
            "block": block,
            "condition": condition,
            "role": role,
            "seed": int(result["seed"]),
            "split": "train_validation",
            "test_access": "forbidden",
            "evidence_class": evidence_class,
            "best_epoch": int(result.get("best_epoch", 0)),
            "source_artifact": rel(summary_path),
            "run_dir": rel(Path(result["output_dir"])) if result.get("output_dir") else None,
            "status_current": "completed",
            "status_reviewed": "completed",
            "status_discrepancy": False,
        }
        row.update(metric_fields(result["best_val"]))
        if block == "pair_baseline":
            # The pair runner locally remaps MUSCL-HR/Boussinesq to
            # reference_0/reference_1.  Preserve the physical names in the
            # aggregate table so the pair is never mistaken for the primary
            # three-reference objective.
            for metric in ("mse", "mae", "rmse", "rel_l2"):
                left = result["best_val"].get(f"reference_0_{metric}")
                right = result["best_val"].get(f"reference_1_{metric}")
                if left is not None and right is not None:
                    row[f"muscl_hr_{metric}"] = float(left)
                    row[f"boussinesq_{metric}"] = float(right)
            for metric in ("mse", "mae", "rmse", "rel_l2"):
                values = [row.get(f"muscl_hr_{metric}"), row.get(f"boussinesq_{metric}")]
                if all(value is not None for value in values):
                    row[f"mean_reference_{metric}"] = float(statistics.fmean(values))
                    row[f"worst_reference_{metric}"] = float(max(values))
                row.pop(f"hydrostatic_{metric}", None)
        best_train = result.get("best_train", {}) or {}
        for source_key, destination in (
            ("forward_passes", "train_forward_passes_selected"),
            ("backward_passes", "train_backward_passes_selected"),
            ("wall_time_s", "train_wall_time_selected_s"),
            ("optimizer_steps", "train_optimizer_steps_selected"),
        ):
            if source_key in best_train:
                row[destination] = float(best_train[source_key])
        output_dir = Path(result["output_dir"]) if result.get("output_dir") else None
        if output_dir and not output_dir.is_absolute():
            output_dir = ROOT / output_dir
        if output_dir and (output_dir / "history.json").is_file():
            history = read_json(output_dir / "history.json")
            row.update(history_resources(history))
            row["history_epochs"] = len(history)
            row["history_path"] = rel(output_dir / "history.json")
            row["checkpoint"] = rel(output_dir / "best.pt")
        rows.append(row)


def add_optimizer_deltas(rows: list[dict[str, Any]], baseline_block: str, candidate_block: str) -> None:
    baseline = {int(row["seed"]): row for row in rows if row.get("block") == baseline_block}
    for row in rows:
        if row.get("block") != candidate_block:
            continue
        base = baseline.get(int(row["seed"]))
        if not base:
            continue
        for metric in ("mean_reference_rel_l2", "worst_reference_rel_l2", "rel_l2"):
            if metric in row and metric in base:
                row[f"delta_{metric}_vs_baseline"] = float(row[metric]) - float(base[metric])
        for cost in ("train_backward_passes", "train_forward_passes", "train_wall_time_s"):
            if cost in row and cost in base and float(base[cost]):
                row[f"{cost}_ratio_vs_baseline"] = float(row[cost]) / float(base[cost])


def collect_finite_step(rows: list[dict[str, Any]], path: Path) -> None:
    payload = read_json(path)
    for result in payload["results"]:
        seed = int(result["seed"])
        for condition in result["conditions"]:
            name = str(condition["condition"])
            row: dict[str, Any] = {
                "block": "optimizer_finite_step",
                "condition": name,
                "role": "optimizer_comparator",
                "seed": seed,
                "split": "train_validation",
                "test_access": "forbidden",
                "evidence_class": "train_validation_screen",
                "best_epoch": int(condition["best_epoch"]),
                "source_artifact": rel(path),
                "status_current": "completed",
                "status_reviewed": "completed",
                "status_discrepancy": False,
                "mean_reference_rel_l2": float(condition["mean_reference_rel_l2"]),
                "worst_reference_rel_l2": float(condition["worst_reference_rel_l2"]),
                "delta_mean_reference_rel_l2_vs_baseline": float(condition["mean_delta_vs_baseline"]),
                "delta_worst_reference_rel_l2_vs_baseline": float(condition["worst_delta_vs_baseline"]),
                "train_forward_passes": float(condition["forward_passes"] * payload["protocol"]["epochs"]),
                "train_backward_passes": float(condition["backward_passes"] * payload["protocol"]["epochs"]),
                "train_wall_time_s": float(condition["train_wall_time_s"] * payload["protocol"]["epochs"]),
            }
            rows.append(row)


def collect_robust_loss(rows: list[dict[str, Any]], path: Path) -> None:
    payload = read_json(path)
    results = payload.get("results", [])
    result_by_condition = {str(result.get("condition")): result for result in results}
    result = result_by_condition.get("worst_reference")
    baseline = result_by_condition.get("pareto_alpha_1")
    if result is None or baseline is None:
        raise ValueError(f"robust-loss artifact lacks candidate or equal-scalarization baseline: {path}")
    candidate_metrics = result["best_val"]
    baseline_metrics = baseline["best_val"]
    if result.get("seed") != baseline.get("seed"):
        raise ValueError(f"robust-loss candidate and baseline seeds do not match: {path}")
    worst_delta = float(candidate_metrics["worst_reference_rel_l2"]) - float(
        baseline_metrics["worst_reference_rel_l2"]
    )
    mean_delta = float(candidate_metrics["mean_reference_rel_l2"]) - float(
        baseline_metrics["mean_reference_rel_l2"]
    )
    candidate_history_path = Path(str(result["history_path"]))
    if not candidate_history_path.is_absolute():
        candidate_history_path = ROOT / candidate_history_path
    reject_test_path(candidate_history_path)
    candidate_history = read_json(candidate_history_path)
    if not isinstance(candidate_history, list) or not candidate_history:
        raise ValueError(f"robust-loss run has no usable history: {candidate_history_path}")
    baseline_history_path = Path(str(baseline["history_path"]))
    if not baseline_history_path.is_absolute():
        baseline_history_path = ROOT / baseline_history_path
    reject_test_path(baseline_history_path)
    baseline_history = read_json(baseline_history_path)
    if not isinstance(baseline_history, list) or not baseline_history:
        raise ValueError(f"robust-loss baseline has no usable history: {baseline_history_path}")
    candidate_resources = history_resources(candidate_history)
    baseline_resources = history_resources(baseline_history)
    row: dict[str, Any] = {
        "block": "optimizer_robust_loss",
        "condition": "worst_reference",
        "role": "loss_control",
        "seed": int(result["seed"]),
        "split": "train_validation",
        "test_access": "forbidden",
        "evidence_class": "short_exploratory_pilot",
        "best_epoch": int(result["best_epoch"]),
        "source_artifact": rel(path),
        "status_current": "completed",
        "status_reviewed": "completed",
        "status_discrepancy": False,
        "matched_baseline_condition": "pareto_alpha_1",
        "matched_baseline_worst_reference_rel_l2": float(
            baseline_metrics["worst_reference_rel_l2"]
        ),
        "matched_baseline_mean_reference_rel_l2": float(
            baseline_metrics["mean_reference_rel_l2"]
        ),
        "delta_worst_reference_rel_l2_vs_baseline": worst_delta,
        "delta_mean_reference_rel_l2_vs_baseline": mean_delta,
        "metric_space": "normalized_target_coordinates",
    }
    row.update(metric_fields(candidate_metrics))
    row.update(candidate_resources)
    row["history_epochs"] = len(candidate_history)
    row["history_path"] = rel(candidate_history_path)
    row["train_backward_passes_ratio_vs_baseline"] = (
        candidate_resources["train_backward_passes"]
        / baseline_resources["train_backward_passes"]
    )
    row["train_forward_passes_ratio_vs_baseline"] = (
        candidate_resources["train_forward_passes"]
        / baseline_resources["train_forward_passes"]
    )
    rows.append(row)


def collect_trust_region(rows: list[dict[str, Any]], path: Path) -> None:
    payload = read_json(path)
    improvements = payload["worst_loss_improvements"]
    for branch in ("baseline", "candidate"):
        for index, result in enumerate(payload[branch]):
            row: dict[str, Any] = {
                "block": "trust_region_synthetic_gate",
                "condition": branch,
                "role": "mechanism_gate",
                "seed": int(result["seed"]),
                "split": "synthetic_quadratic",
                "test_access": "not_applicable",
                "evidence_class": "failed_synthetic_gate",
                "source_artifact": rel(path),
                "status_current": "completed",
                "status_reviewed": "completed",
                "status_discrepancy": False,
                "finite_trajectory": bool(result["finite"]),
                "primary_metric": "worst_loss",
                "primary_value": float(result["worst_loss"]),
                "mean_loss": float(result["mean_loss"]),
                "gate_count": int(result["gate_count"]),
            }
            if branch == "candidate":
                row["worst_loss_improvement_vs_baseline"] = float(improvements[index])
            rows.append(row)


def collect_preregistered(rows: list[dict[str, Any]], path: Path) -> None:
    payload = read_json(path)
    for result in payload.get("runs", []):
        for condition, key in (("baseline", "baseline"), ("proposal_blend", "candidate")):
            row: dict[str, Any] = {
                "block": "optimizer_preregistered_replication",
                "condition": condition,
                "role": "optimizer_comparator",
                "seed": int(result["seed"]),
                "split": "train_validation",
                "test_access": "forbidden",
                "evidence_class": "preregistered_train_validation",
                "best_epoch": int(result[f"{key}_selected_epoch"]),
                "source_artifact": rel(path),
                "status_current": "completed",
                "status_reviewed": "completed",
                "status_discrepancy": False,
            }
            metrics = result["metrics"]
            row["mean_reference_rel_l2"] = float(metrics["mean_reference_rel_l2"][key])
            row["worst_reference_rel_l2"] = float(metrics["worst_reference_rel_l2"][key])
            row["rel_l2"] = float(metrics["rel_l2"][key])
            run_dir = Path(result[f"{key}_path"])
            if not run_dir.is_absolute():
                run_dir = ROOT / run_dir
            reject_test_path(run_dir)
            history_path = run_dir / "history.json"
            history = read_json(history_path)
            if not isinstance(history, list) or not history:
                raise ValueError(f"preregistered run has no usable history: {history_path}")
            row.update(history_resources(history))
            row["history_epochs"] = len(history)
            row["history_path"] = rel(history_path)
            row["run_dir"] = rel(run_dir)
            row["checkpoint"] = rel(run_dir / "best.pt")
            row["metric_space"] = "normalized_target_coordinates"
            rows.append(row)


def parent_nearest_reference_context(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    datasets = payload.get("reference_datasets", {})
    if payload.get("evaluation_type") != "pooled_reference_ablation":
        raise ValueError(f"unexpected parent evaluation type in {path}")
    if int(payload.get("num_paired_scenarios", 0)) != 2500:
        raise ValueError(f"parent nearest-reference source is not the expected 2,500-scenario evaluation: {path}")
    if set(datasets) != set(REFERENCES) or any(
        not str(dataset).rstrip("/").endswith("/test") for dataset in datasets.values()
    ):
        raise ValueError(f"parent nearest-reference source is not bound to the prior test split: {path}")
    seeds = (18, 36, 67)
    per_seed: dict[str, dict[str, float]] = {}
    for seed in seeds:
        model = payload.get("models", {}).get(f"anonymous_equal_s{seed}")
        if model is None:
            raise ValueError(f"parent evaluation is missing anonymous seed {seed}: {path}")
        per_seed[str(seed)] = {
            reference: float(model["nearest_reference_identity_frequency"][reference]["fraction"])
            for reference in REFERENCES
        }
    fractions = {
        reference: float(statistics.fmean(per_seed[str(seed)][reference] for seed in seeds))
        for reference in REFERENCES
    }
    return {
        "fractions": fractions,
        "per_seed_fractions": per_seed,
        "split": "prior_parent_test",
        "scenario_count_per_seed": int(payload["num_paired_scenarios"]),
        "seeds": list(seeds),
        "source": "../" + str(path.resolve().relative_to(ROOT.resolve().parent))
        if path.resolve().is_relative_to(ROOT.resolve().parent)
        else str(path.resolve()),
        "status": "imported_existing_prior_test_summary_only",
        "raw_test_data_opened": False,
    }


def compute_geometry(
    root: Path,
    cache_dir: Path | None,
    sample_size: int,
    parent_evaluation_path: Path,
) -> dict[str, Any]:
    val_root = root / "tsunami-surrogate/data/processed/pooled_reference_ablation/anonymous/val"
    reject_test_path(val_root)
    diagnostic = read_json(root / "experiments/reference_pair_baseline_pilot/pair_setup_diagnostic.json")
    try:
        from src.data.pooled_adapter import PooledReferenceDataset
    except ModuleNotFoundError as exc:  # pragma: no cover - only used outside the project venv
        raise RuntimeError("run with the project environment so the pooled adapter is importable") from exc
    dataset = PooledReferenceDataset(val_root, fast_cache_dir=cache_dir)
    sample_count = min(int(sample_size), len(dataset))
    indices = np.linspace(0, len(dataset) - 1, sample_count, dtype=int)
    target_scale = float(diagnostic["splits"]["val"]["target_denormalization_scale"])
    gaps: dict[str, list[float]] = {"hydrostatic-muscl_hr": [], "hydrostatic-boussinesq": [], "muscl_hr-boussinesq": []}
    pairs = ((0, 1, "hydrostatic-muscl_hr"), (0, 2, "hydrostatic-boussinesq"), (1, 2, "muscl_hr-boussinesq"))
    for index in indices:
        targets = dataset[int(index)]["y"].numpy()
        for left, right, name in pairs:
            gaps[name].append(float(np.sqrt(np.mean(((targets[left] - targets[right]) * target_scale) ** 2))))
    distributions = {}
    for name, values in gaps.items():
        distributions[name] = {
            "sample_count": len(values),
            "quantiles": {str(q): float(np.quantile(values, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "mean": float(np.mean(values)),
            "rmse": float(np.sqrt(np.mean(np.square(values)))),
        }
    pair_val = diagnostic["splits"]["val"]
    return {
        "split": "validation",
        "sample_count": sample_count,
        "target_gap_units": "m RMSE over 50x64x64 target fields",
        "target_denormalization_scale": target_scale,
        "sample_distributions": distributions,
        "pair_diagnostic_full_validation": {
            "scenario_count": int(pair_val["scenario_count"]),
            "muscl_hr_boussinesq_rmse": float(pair_val["pairwise_solver_gap_rmse"]),
            "muscl_hr_boussinesq_median_mse": float(pair_val["pairwise_solver_gap_median_mse"]),
            "muscl_hr_boussinesq_p95_mse": float(pair_val["pairwise_solver_gap_p95_mse"]),
        },
        "anonymous_nearest_reference_prior_test": parent_nearest_reference_context(
            parent_evaluation_path
        ),
    }


def paired_summary(rows: list[dict[str, Any]], candidate_block: str) -> dict[str, Any]:
    baseline_block = "parent_row_baseline"
    baseline_condition: str | None = None
    if candidate_block in {
        "optimizer_finite_step",
        "optimizer_preregistered_replication",
    }:
        baseline_block = candidate_block
        baseline_condition = "baseline"
    baseline = {
        int(row["seed"]): row
        for row in rows
        if row.get("block") == baseline_block
        and (baseline_condition is None or row.get("condition") == baseline_condition)
    }
    candidate = [row for row in rows if row.get("block") == candidate_block]
    candidate_condition = {
        "optimizer_finite_step": "finite_step_corrected",
        "optimizer_preregistered_replication": "proposal_blend",
    }.get(candidate_block)
    if candidate_condition is not None:
        candidate = [row for row in candidate if row.get("condition") == candidate_condition]
    output: dict[str, Any] = {"candidate_block": candidate_block, "rows": []}
    for row in candidate:
        base = baseline.get(int(row["seed"]))
        if not base:
            continue
        output["rows"].append(
            {
                "seed": int(row["seed"]),
                "worst_delta": float(row.get("delta_worst_reference_rel_l2_vs_baseline", row.get("worst_reference_rel_l2", 0.0) - base.get("worst_reference_rel_l2", 0.0))),
                "mean_delta": float(row.get("delta_mean_reference_rel_l2_vs_baseline", row.get("mean_reference_rel_l2", 0.0) - base.get("mean_reference_rel_l2", 0.0))),
                "backward_ratio": float(row.get("train_backward_passes_ratio_vs_baseline", float(row.get("train_backward_passes", 0.0)) / float(base.get("train_backward_passes", 1.0)))),
                "forward_ratio": float(row.get("train_forward_passes_ratio_vs_baseline", float(row.get("train_forward_passes", 0.0)) / float(base.get("train_forward_passes", 1.0)))),
                "wall_ratio": float(row.get("train_wall_time_s_ratio_vs_baseline", float(row.get("train_wall_time_s", 0.0)) / float(base.get("train_wall_time_s", 1.0)))),
            }
        )
    worst = [item["worst_delta"] for item in output["rows"]]
    mean = [item["mean_delta"] for item in output["rows"]]
    output["worst"] = describe(worst)
    output["mean"] = describe(mean)
    output["cost"] = describe([item["backward_ratio"] for item in output["rows"]])
    return output


def model_contract_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_condition = {
        condition: {
            int(row["seed"]): row
            for row in rows
            if row.get("block") == "model_contract" and row.get("condition") == condition
        }
        for condition in ("anonymous", "conditioned", "shared_trunk_heads", "independent")
    }
    comparisons: dict[str, Any] = {}
    conditioned = by_condition["conditioned"]
    for comparator in ("anonymous", "independent", "shared_trunk_heads"):
        paired = []
        for seed, condition_row in conditioned.items():
            reference_row = by_condition[comparator].get(seed)
            if reference_row is None:
                continue
            paired.append(
                {
                    "seed": seed,
                    "global_delta_conditioned_minus_comparator": float(
                        condition_row["rel_l2"] - reference_row["rel_l2"]
                    ),
                    "worst_delta_conditioned_minus_comparator": float(
                        condition_row["worst_reference_rel_l2"]
                        - reference_row["worst_reference_rel_l2"]
                    ),
                }
            )
        comparisons[comparator] = {
            "n": len(paired),
            "rows": paired,
            "global": describe(
                [row["global_delta_conditioned_minus_comparator"] for row in paired]
            ),
            "worst_reference": describe(
                [row["worst_delta_conditioned_minus_comparator"] for row in paired]
            ),
        }
    return comparisons


class Svg:
    def __init__(self, width: int, height: int, title: str):
        self.width = width
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<title>{html.escape(title)}</title>',
            '<style>text{font-family:DejaVu Sans,Arial,sans-serif} .axis{stroke:#334155;stroke-width:1} .grid{stroke:#e2e8f0;stroke-width:1} .muted{fill:#64748b} .small{font-size:12px} .label{font-size:14px} .title{font-size:20px;font-weight:700} .subtitle{font-size:12px}</style>',
        ]

    def text(self, x: float, y: float, value: str, *, size: int = 14, fill: str = "#0f172a", anchor: str = "start", weight: str = "400", cls: str = ""):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}px" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" class="{cls}">{html.escape(str(value))}</text>')

    def rotated_text(self, x: float, y: float, value: str, *, size: int = 14, fill: str = "#0f172a", angle: int = -90, weight: str = "400"):
        self.parts.append(f'<text transform="translate({x:.2f},{y:.2f}) rotate({angle})" font-size="{size}px" fill="{fill}" text-anchor="middle" font-weight="{weight}">{html.escape(str(value))}</text>')

    def line(self, x1: float, y1: float, x2: float, y2: float, *, stroke: str = "#334155", width: float = 1, dash: str | None = None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width}"{extra}/>')

    def rect(self, x: float, y: float, width: float, height: float, *, fill: str = "none", stroke: str = "none", sw: float = 1, rx: float = 0):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"/>')

    def circle(self, x: float, y: float, radius: float, *, fill: str, stroke: str = "none", sw: float = 1):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def polyline(self, points: list[tuple[float, float]], *, stroke: str, width: float = 2, fill: str = "none"):
        values = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.parts.append(f'<polyline points="{values}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts + ["</svg>",]), encoding="utf-8")


COLORS = {"hydrostatic": "#2563eb", "muscl_hr": "#d97706", "boussinesq": "#9333ea", "anonymous": "#64748b", "conditioned": "#0f766e", "shared_trunk_heads": "#0891b2", "independent": "#dc2626", "proposal_blend": "#0f766e", "preregistered_proposal_blend": "#059669", "update_alignment": "#2563eb", "gated_reference_gradient": "#d97706", "finite_step_corrected": "#9333ea", "worst_reference": "#dc2626"}


def scale(value: float, low: float, high: float, out_low: float, out_high: float) -> float:
    if high == low:
        return (out_low + out_high) / 2.0
    return out_low + (float(value) - low) * (out_high - out_low) / (high - low)


def draw_axes(svg: Svg, x0: float, y0: float, x1: float, y1: float, *, ymin: float, ymax: float, y_ticks: list[float], ylabel: str):
    svg.line(x0, y1, x1, y1, stroke="#334155")
    svg.line(x0, y0, x0, y1, stroke="#334155")
    for tick in y_ticks:
        y = scale(tick, ymin, ymax, y1, y0)
        svg.line(x0, y, x1, y, stroke="#e2e8f0", dash="3,3")
        svg.text(x0 - 8, y + 4, f"{tick:.3g}", size=11, anchor="end", fill="#475569")
    svg.rotated_text(x0 - 48, (y0 + y1) / 2, ylabel, size=13, fill="#334155")


def figure_geometry(geometry: dict[str, Any], output: Path) -> None:
    svg = Svg(1100, 660, "Benchmark and reference geometry")
    svg.text(55, 38, "Figure 1. Benchmark and reference geometry", size=22, weight="700")
    svg.text(55, 61, "Validation target gaps use a matched-scenario sample; the right panel imports an existing prior-test summary.", size=12, fill="#475569")
    x0, y0, x1, y1 = 90, 120, 680, 540
    distributions = geometry["sample_distributions"]
    names = list(distributions)
    values = [v["quantiles"]["0.9"] for v in distributions.values()]
    max_value = max(values) * 1.15
    draw_axes(svg, x0, y0, x1, y1, ymin=0.0, ymax=max_value, y_ticks=[0.0, max_value / 4, max_value / 2, max_value * 3 / 4, max_value], ylabel="gap (m RMSE)")
    slot = (x1 - x0) / len(names)
    for index, name in enumerate(names):
        q = distributions[name]["quantiles"]
        cx = x0 + slot * (index + 0.5)
        y10 = scale(q["0.1"], 0, max_value, y1, y0)
        y25 = scale(q["0.25"], 0, max_value, y1, y0)
        y50 = scale(q["0.5"], 0, max_value, y1, y0)
        y75 = scale(q["0.75"], 0, max_value, y1, y0)
        y90 = scale(q["0.9"], 0, max_value, y1, y0)
        color = ("#2563eb", "#d97706", "#9333ea")[index]
        svg.line(cx, y10, cx, y90, stroke=color, width=2)
        svg.line(cx - 12, y10, cx + 12, y10, stroke=color, width=2)
        svg.line(cx - 12, y90, cx + 12, y90, stroke=color, width=2)
        svg.rect(cx - 24, y75, 48, y25 - y75, fill=color, stroke=color, sw=1, rx=3)
        svg.line(cx - 24, y50, cx + 24, y50, stroke="white", width=2)
        svg.text(cx, y1 + 28, name.replace("-", "–"), size=12, anchor="middle")
        svg.text(cx, y50 - 10, f"median {q['0.5']:.3g}", size=10, anchor="middle", fill="#334155")
    svg.text(820, 125, "Anonymous nearest-reference", size=16, weight="700")
    svg.text(820, 148, "PRIOR PARENT TEST · 2,500 scenarios/seed", size=11, fill="#b91c1c", weight="700")
    svg.text(820, 166, "Mean over seeds 18, 36, 67 [E11]", size=11, fill="#64748b")
    fractions = geometry["anonymous_nearest_reference_prior_test"]["fractions"]
    by_name = list(fractions)
    max_fraction = 0.60
    for index, name in enumerate(by_name):
        y = 200 + index * 68
        value = float(fractions[name])
        svg.text(820, y + 18, REFERENCE_LABELS[name], size=13)
        svg.rect(820, y + 28, 210, 24, fill="#e2e8f0", rx=4)
        svg.rect(820, y + 28, 210 * value / max_fraction, 24, fill=COLORS[name], rx=4)
        svg.text(1040, y + 46, f"{value:.1%}", size=13, anchor="start", weight="700")
    svg.text(820, 430, "≈55/33/12 nearest-reference assignments.", size=12, fill="#334155")
    svg.text(820, 450, "Not unequal row sampling.", size=12, fill="#334155")
    full = geometry["pair_diagnostic_full_validation"]
    svg.text(820, 500, "Full validation pair check", size=15, weight="700")
    svg.text(820, 526, f"MUSCL-HR/Boussinesq RMSE: {full['muscl_hr_boussinesq_rmse']:.4f} m", size=12)
    svg.text(820, 548, f"Median MSE: {full['muscl_hr_boussinesq_median_mse']:.3g} m²", size=12)
    svg.text(820, 570, f"95th percentile MSE: {full['muscl_hr_boussinesq_p95_mse']:.3g} m²", size=12)
    svg.text(55, 610, f"Gap panels: n={geometry['sample_count']} of 1,000 current validation scenarios; targets are in physical units.", size=11, fill="#64748b")
    svg.text(55, 630, "Nearest-reference frequencies: imported parent prior-test summary; the reserved fresh-test pool was not accessed.", size=11, fill="#64748b")
    svg.save(output)


def group_model_contract(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for condition in ("anonymous", "conditioned", "shared_trunk_heads", "independent"):
        subset = [row for row in rows if row.get("block") == "model_contract" and row.get("condition") == condition]
        grouped[condition] = {}
        for reference in REFERENCES:
            values = [float(row[f"{reference}_rel_l2"]) for row in subset]
            grouped[condition][reference] = describe(values)
        grouped[condition]["global"] = describe([float(row["rel_l2"]) for row in subset])
        grouped[condition]["worst"] = describe([float(row["worst_reference_rel_l2"]) for row in subset])
    return grouped


def figure_model_contract(rows: list[dict[str, Any]], output: Path) -> None:
    grouped = group_model_contract(rows)
    svg = Svg(1100, 680, "Anonymous and conditioned model contract")
    svg.text(55, 38, "Figure 2. Anonymous versus conditioned model contract", size=22, weight="700")
    svg.text(55, 61, "Normalized-target validation relative L2; points are seed means and whiskers are descriptive t intervals across seeds 18, 36, and 67.", size=12, fill="#475569")
    x0, y0, x1, y1 = 95, 120, 610, 535
    ymin, ymax = 0.20, 0.36
    draw_axes(svg, x0, y0, x1, y1, ymin=ymin, ymax=ymax, y_ticks=[0.20, 0.24, 0.28, 0.32, 0.36], ylabel="normalized rel L2")
    conditions = ["anonymous", "conditioned", "shared_trunk_heads", "independent"]
    slot = (x1 - x0) / len(REFERENCES)
    offsets = {condition: offset for condition, offset in zip(conditions, (-30, -10, 10, 30))}
    for rindex, reference in enumerate(REFERENCES):
        cx = x0 + slot * (rindex + 0.5)
        svg.text(cx, y1 + 28, REFERENCE_LABELS[reference], size=12, anchor="middle")
        for condition in conditions:
            stats = grouped[condition][reference]
            x = cx + offsets[condition]
            y = scale(stats["mean"], ymin, ymax, y1, y0)
            ci = stats.get("ci95") or [stats["mean"], stats["mean"]]
            ylo = scale(ci[0], ymin, ymax, y1, y0)
            yhi = scale(ci[1], ymin, ymax, y1, y0)
            color = COLORS[condition]
            svg.line(x, ylo, x, yhi, stroke=color, width=2)
            svg.line(x - 6, ylo, x + 6, ylo, stroke=color, width=2)
            svg.line(x - 6, yhi, x + 6, yhi, stroke=color, width=2)
            svg.circle(x, y, 5, fill=color, stroke="white", sw=1)
    svg.text(735, 125, "Objective summaries", size=16, weight="700")
    svg.text(735, 148, "Lower is better; the full vector remains the primary readout.", size=11, fill="#64748b")
    sx0, sy0, sx1, sy1 = 735, 195, 1040, 520
    draw_axes(svg, sx0, sy0, sx1, sy1, ymin=0.20, ymax=0.36, y_ticks=[0.20, 0.24, 0.28, 0.32, 0.36], ylabel="normalized rel L2")
    summary_names = [("global", "global"), ("worst", "worst-reference")]
    for index, (metric, label) in enumerate(summary_names):
        base_x = sx0 + 62 + index * 145
        svg.text(base_x, sy1 + 27, label, size=11, anchor="middle")
        for cindex, condition in enumerate(conditions):
            stats = grouped[condition][metric]
            x = base_x + (cindex - 1.5) * 22
            y = scale(stats["mean"], 0.20, 0.36, sy1, sy0)
            ci = stats.get("ci95") or [stats["mean"], stats["mean"]]
            svg.line(
                x,
                scale(ci[0], 0.20, 0.36, sy1, sy0),
                x,
                scale(ci[1], 0.20, 0.36, sy1, sy0),
                stroke=COLORS[condition],
                width=2,
            )
            svg.circle(x, y, 5, fill=COLORS[condition], stroke="white", sw=1)
    legend_y = 585
    for index, condition in enumerate(conditions):
        x = 180 + index * 215
        svg.circle(x, legend_y, 5, fill=COLORS[condition])
        svg.text(x + 10, legend_y + 4, condition.replace("_", " "), size=12)
    svg.text(55, 625, "All four conditions use the Gate A train/validation review artifact; no fresh-test rows are included.", size=11, fill="#64748b")
    svg.save(output)


def figure_optimizer(rows: list[dict[str, Any]], summaries: dict[str, Any], output: Path) -> None:
    candidates = ["update_alignment", "gated_reference_gradient", "proposal_blend", "finite_step_corrected", "preregistered_proposal_blend"]
    labels = {"update_alignment": "alignment", "gated_reference_gradient": "gated gradient", "proposal_blend": "proposal blend", "finite_step_corrected": "finite-step", "preregistered_proposal_blend": "preregistered"}
    stats = {name: summaries.get(name, {}) for name in candidates}
    svg = Svg(1100, 680, "Optimizer quality versus cost audit")
    svg.text(55, 38, "Figure 3. Optimizer quality-versus-cost audit", size=22, weight="700")
    svg.text(55, 61, "Candidate minus matched-baseline normalized-target validation relative L2; negative values improve the metric.", size=12, fill="#475569")
    x0, y0, x1, y1 = 100, 125, 560, 525
    robust = [row for row in rows if row.get("block") == "optimizer_robust_loss"]
    all_ci = [bound for name in candidates for bound in (stats[name].get("worst", {}).get("ci95") or [0.0, 0.0])]
    observed = all_ci + [float(robust[0]["delta_worst_reference_rel_l2_vs_baseline"])] if robust else all_ci
    ymin = min(-0.003, min(observed) * 1.2 if observed else -0.003)
    ymax = max(0.001, max(observed) * 1.2 if observed else 0.001)
    draw_axes(svg, x0, y0, x1, y1, ymin=ymin, ymax=ymax, y_ticks=[ymin, 0.0, ymax], ylabel="Δ worst rel L2")
    slot = (x1 - x0) / len(candidates)
    svg.text(x0 + slot * 2, y0 - 12, "Exploratory screens", size=10, anchor="middle", fill="#64748b")
    svg.text(x0 + slot * 4.5, y0 - 12, "Preregistered replication", size=10, anchor="middle", fill="#047857")
    separator_x = x0 + slot * 4
    svg.line(separator_x, y0, separator_x, y1, stroke="#94a3b8", dash="4,4")
    for index, name in enumerate(candidates):
        x = x0 + slot * (index + 0.5)
        item = stats[name]
        mean = float(item.get("worst", {}).get("mean", 0.0))
        ci = item.get("worst", {}).get("ci95") or [mean, mean]
        y = scale(mean, ymin, ymax, y1, y0)
        ylo = scale(ci[0], ymin, ymax, y1, y0)
        yhi = scale(ci[1], ymin, ymax, y1, y0)
        color = COLORS[name]
        svg.line(x, ylo, x, yhi, stroke=color, width=3)
        svg.line(x - 9, ylo, x + 9, ylo, stroke=color, width=2)
        svg.line(x - 9, yhi, x + 9, yhi, stroke=color, width=2)
        svg.circle(x, y, 6, fill=color, stroke="white", sw=1)
        svg.text(x, y1 + 28, labels[name], size=10, anchor="middle")
        n = int(item.get("worst", {}).get("n", 0))
        svg.text(x, y1 + 45, f"n={n}", size=10, anchor="middle", fill="#64748b")
    svg.text(675, 125, "Quality versus backward-pass cost", size=16, weight="700")
    svg.text(675, 148, "Candidate / matched-baseline backward-pass ratio.", size=11, fill="#64748b")
    svg.text(675, 165, "Robust-loss point uses the α=1 scalarization baseline.", size=11, fill="#64748b")
    sx0, sy0, sx1, sy1 = 720, 190, 1040, 520
    cost_values = [float(stats[name].get("cost", {}).get("mean", 1.0)) for name in candidates]
    sxmax = max(3.4, max(cost_values) * 1.1)
    draw_axes(svg, sx0, sy0, sx1, sy1, ymin=ymin, ymax=ymax, y_ticks=[ymin, 0.0, ymax], ylabel="Δ normalized rel L2")
    svg.line(sx0, scale(0.0, ymin, ymax, sy1, sy0), sx1, scale(0.0, ymin, ymax, sy1, sy0), stroke="#64748b", dash="4,4")
    for index, name in enumerate(candidates):
        x = scale(float(stats[name].get("cost", {}).get("mean", 1.0)), 1.0, sxmax, sx0, sx1)
        mean = float(stats[name].get("worst", {}).get("mean", 0.0))
        y = scale(mean, ymin, ymax, sy1, sy0)
        color = COLORS[name]
        svg.circle(x, y, 7, fill=color, stroke="white", sw=1)
    for tick in (1.0, 2.0, 3.0):
        if tick <= sxmax:
            x = scale(tick, 1.0, sxmax, sx0, sx1)
            svg.line(x, sy1, x, sy1 + 6, stroke="#334155")
            svg.text(x, sy1 + 21, f"{tick:.0f}×", size=11, anchor="middle")
    legend_labels = {
        "update_alignment": "alignment",
        "gated_reference_gradient": "gated gradient",
        "proposal_blend": "exploratory blend",
        "finite_step_corrected": "finite-step",
        "preregistered_proposal_blend": "preregistered replication",
    }
    for index, name in enumerate(candidates):
        column = index // 3
        row_index = index % 3
        x = 735 + column * 160
        y = 553 + row_index * 18
        svg.circle(x, y - 3, 5, fill=COLORS[name])
        svg.text(x + 10, y + 1, legend_labels[name], size=10, fill=COLORS[name])
    if robust:
        item = robust[0]
        cost_ratio = float(item.get("train_backward_passes_ratio_vs_baseline", 1.0))
        x = scale(cost_ratio, 1.0, sxmax, sx0, sx1)
        y = scale(float(item["delta_worst_reference_rel_l2_vs_baseline"]), ymin, ymax, sy1, sy0)
        svg.circle(x, y, 6, fill=COLORS["worst_reference"], stroke="white", sw=1)
        svg.text(x + 9, y + 16, "robust loss vs α=1 (n=1)", size=11, fill=COLORS["worst_reference"])
    svg.text(55, 625, "Exploratory and preregistered intervals cross zero; the one-seed robust-loss pilot regressed.", size=11, fill="#64748b")
    svg.save(output)


def figure_sensitivity(rows: list[dict[str, Any]], geometry: dict[str, Any], output: Path) -> None:
    svg = Svg(1100, 700, "Pair sensitivity and trust-region failure boundary")
    svg.text(55, 38, "Figure 4. Pair sensitivity and trust-region failure boundary", size=22, weight="700")
    svg.text(55, 61, "The pair pilot changes the objective; the trust-region branch is shown only as its pre-integration synthetic gate.", size=12, fill="#475569")
    pair = [row for row in rows if row.get("block") == "pair_baseline"]
    x0, y0, x1, y1 = 100, 125, 555, 500
    draw_axes(svg, x0, y0, x1, y1, ymin=0.32, ymax=0.36, y_ticks=[0.32, 0.33, 0.34, 0.35, 0.36], ylabel="normalized pair rel L2")
    slot = (x1 - x0) / 2
    for rindex, reference in enumerate(("muscl_hr", "boussinesq")):
        cx = x0 + slot * (rindex + 0.5)
        svg.text(cx, y1 + 28, REFERENCE_LABELS[reference], size=12, anchor="middle")
        vals = [float(row[f"{reference}_rel_l2"]) for row in pair]
        for index, (row, value) in enumerate(zip(pair, vals)):
            x = cx + (index - 1) * 22
            svg.circle(x, scale(value, 0.32, 0.36, y1, y0), 6, fill=COLORS[reference], stroke="white", sw=1)
            svg.text(x, scale(value, 0.32, 0.36, y1, y0) - 10, str(row["seed"]), size=9, anchor="middle", fill="#475569")
        mean = statistics.fmean(vals)
        svg.line(cx - 35, scale(mean, 0.32, 0.36, y1, y0), cx + 35, scale(mean, 0.32, 0.36, y1, y0), stroke=COLORS[reference], width=2)
        svg.text(cx, scale(mean, 0.32, 0.36, y1, y0) + 24, f"mean {mean:.4f}", size=11, anchor="middle", fill=COLORS[reference])
    svg.text(680, 125, "Pair target-gap check", size=16, weight="700")
    svg.text(680, 148, "MUSCL-HR/Boussinesq physical target gap", size=11, fill="#64748b")
    gap_values = [geometry["pair_diagnostic_full_validation"]["muscl_hr_boussinesq_rmse"], 0.003033760497671717]
    gap_labels = ["validation", "train"]
    max_gap = max(gap_values) * 1.25
    for index, (label, value) in enumerate(zip(gap_labels, gap_values)):
        y = 205 + index * 70
        svg.text(680, y + 18, label, size=13)
        svg.rect(780, y, 230, 28, fill="#e2e8f0", rx=4)
        svg.rect(780, y, 230 * value / max_gap, 28, fill="#d97706", rx=4)
        svg.text(1020, y + 20, f"{value:.4f} m", size=12, anchor="start", weight="700")
    svg.text(680, 370, "Trust-region synthetic gate", size=16, weight="700")
    trust = read_json(ROOT / "results/evidence/TRUST_REGION_QUADRATIC_SANITY.json")
    improvements = trust["worst_loss_improvements"]
    tx0, ty0, tx1, ty1 = 690, 410, 1030, 610
    low = min(improvements) * 1.2
    high = max(improvements) * 1.2
    draw_axes(svg, tx0, ty0, tx1, ty1, ymin=low, ymax=high, y_ticks=[low, 0.0, high], ylabel="worst-loss improvement")
    slot = (tx1 - tx0) / len(improvements)
    for index, value in enumerate(improvements):
        x = tx0 + slot * (index + 0.5)
        y = scale(value, low, high, ty1, ty0)
        color = "#16a34a" if value > 0 else "#dc2626"
        svg.line(x, scale(0.0, low, high, ty1, ty0), x, y, stroke=color, width=5)
        svg.circle(x, y, 5, fill=color)
        svg.text(x, ty1 + 21, str(trust["protocol"]["seeds"][index]), size=10, anchor="middle")
    svg.text(690, 654, "Gate: ≥4/5; observed 2/5 improvements and 3/5 regressions.", size=11, fill="#334155")
    svg.text(55, 590, "Boussinesq is the worst retained reference on all three pair-pilot seeds.", size=12, fill="#334155")
    svg.text(55, 612, "This is sensitivity evidence, not an optimizer promotion.", size=12, fill="#334155")
    svg.save(output)


def flatten_for_csv(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not isinstance(value, (dict, list))}


def write_table(payload: dict[str, Any], output_dir: Path) -> None:
    rows = payload["rows"]
    (output_dir / "aggregate_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    flat = [flatten_for_csv(row) for row in rows]
    columns = sorted({key for row in flat for key in row})
    with (output_dir / "aggregate_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)


def write_evidence_manifest(output_dir: Path, parent_evaluation_path: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    parent_relative = (
        "../" + str(parent_evaluation_path.resolve().relative_to(ROOT.resolve().parent))
        if parent_evaluation_path.resolve().is_relative_to(ROOT.resolve().parent)
        else str(parent_evaluation_path.resolve())
    )
    manifest = {
        "schema_version": "reference-aware.paper-evidence.v2",
        "scope": "train_validation_with_imported_prior_parent_test_context",
        "fresh_test_access": "closed",
        "prior_test_context": {
            "source_is_existing_evaluation_summary": True,
            "raw_test_data_opened": False,
        },
        "sources": {
            "E1": {"path": "configs/generated/gate_a_parent_trainval/gate_a_review.json", "role": "reviewed anonymous, conditioned, shared-trunk, and independent model-contract controls; metrics read from linked best checkpoints"},
            "E2": {"path": "experiments/parent_row_parity_pilot/pilot_summary.json", "role": "three-seed parent-compatible equal-AdamW baseline"},
            "E3": {"path": "experiments/reference_update_alignment_parent_confirmation/pilot_summary.json", "role": "post-Adam update-alignment comparator"},
            "E4": {"path": "experiments/reference_proposal_blend_parent_confirmation/pilot_summary.json", "role": "exploratory Adam-space proposal-blend comparator"},
            "E5": {"path": "experiments/reference_gradient_parent_row_pilot/pilot_summary.json", "role": "corrected gated reference-gradient screen"},
            "E6": {"path": "experiments/reference_pair_baseline_pilot/pair_setup_diagnostic.json", "role": "pair roster, target-gap, and balanced-batch diagnostic"},
            "E7": {"path": "experiments/reference_pair_baseline_pilot/pilot_summary.json", "role": "three-seed MUSCL-HR/Boussinesq pair baseline"},
            "E8": {"path": "results/evidence/FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.json", "role": "corrected finite-step proposal screen"},
            "E9": {"path": "results/evidence/LOSS_ONLY_ROBUST_CONTROL_PILOT.json", "role": "short loss-only robust control; difference computed against matched alpha=1 baseline"},
            "E10": {"path": "results/evidence/TRUST_REGION_QUADRATIC_SANITY.json", "role": "failed five-seed synthetic trust-region gate"},
            "E11": {"path": parent_relative, "role": "existing parent-project evaluation summary with anonymous nearest-reference frequencies over the prior 2,500-scenario test split; summary imported, raw test data not opened"},
            "E12": {"path": "results/evidence/PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json", "role": "separate preregistered three-seed proposal-blend replication"},
            "E13": {"path": "results/paper_analysis/aggregate_results.json", "role": "derived aggregate table and paired summaries generated by scripts/build_paper_analysis.py"},
            "E14": {"path": "configs/generated/gate_a_parent_trainval/execution.jsonl", "role": "Gate A execution log used to distinguish independent seed 67's completed epoch-148 artifact from its later interrupted resume attempt"},
        },
    }
    (output_dir / "evidence_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def render_pngs(figures_dir: Path) -> None:
    magick = shutil.which("magick")
    if not magick:
        return
    for svg_path in sorted(figures_dir.glob("figure_*.svg")):
        png_path = svg_path.with_suffix(".png")
        subprocess.run([magick, "-background", "white", str(svg_path), str(png_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/paper_analysis")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "results/paper_figures")
    parser.add_argument("--gap-sample-size", type=int, default=512)
    parser.add_argument("--fast-cache", type=Path, default=ROOT / "experiments/reference_gradient_parent_confirmation/fast_cache/val")
    parser.add_argument(
        "--parent-evaluation-json",
        type=Path,
        default=ROOT.parent / "tsunami-surrogate/evaluation_runs/pooled-reference-ablation-r6/primary_equal_updates.json",
        help="existing parent evaluation summary used only for prior-test nearest-reference context",
    )
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    figures_dir = args.figures_dir if args.figures_dir.is_absolute() else ROOT / args.figures_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.fast_cache if args.fast_cache.is_absolute() else ROOT / args.fast_cache
    if not cache_dir.is_dir():
        cache_dir = None
    parent_evaluation_path = args.parent_evaluation_json
    if not parent_evaluation_path.is_absolute():
        parent_evaluation_path = ROOT / parent_evaluation_path

    rows: list[dict[str, Any]] = []
    collect_gate_a(rows)
    collect_pilot_rows(rows, ROOT / "experiments/parent_row_parity_pilot/pilot_summary.json", block="parent_row_baseline", role="primary_baseline")
    collect_pilot_rows(rows, ROOT / "experiments/reference_update_alignment_parent_confirmation/pilot_summary.json", block="optimizer_update_alignment")
    collect_pilot_rows(rows, ROOT / "experiments/reference_proposal_blend_parent_confirmation/pilot_summary.json", block="optimizer_proposal_blend")
    collect_pilot_rows(rows, ROOT / "experiments/reference_gradient_parent_row_pilot/pilot_summary.json", block="optimizer_gated_gradient")
    collect_pilot_rows(rows, ROOT / "experiments/reference_pair_baseline_pilot/pilot_summary.json", block="pair_baseline", role="sensitivity_baseline")
    collect_finite_step(rows, ROOT / "results/evidence/FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.json")
    collect_robust_loss(rows, ROOT / "results/evidence/LOSS_ONLY_ROBUST_CONTROL_PILOT.json")
    collect_preregistered(rows, ROOT / "results/evidence/PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json")
    collect_trust_region(rows, ROOT / "results/evidence/TRUST_REGION_QUADRATIC_SANITY.json")
    add_optimizer_deltas(rows, "parent_row_baseline", "optimizer_update_alignment")
    add_optimizer_deltas(rows, "parent_row_baseline", "optimizer_proposal_blend")
    add_optimizer_deltas(rows, "parent_row_baseline", "optimizer_gated_gradient")
    for row in rows:
        if row.get("split") == "train_validation":
            row.setdefault("metric_space", "normalized_target_coordinates")

    geometry = compute_geometry(ROOT, cache_dir, args.gap_sample_size, parent_evaluation_path)
    canonical_blocks = {
        "update_alignment": "optimizer_update_alignment",
        "gated_reference_gradient": "optimizer_gated_gradient",
        "proposal_blend": "optimizer_proposal_blend",
        "finite_step_corrected": "optimizer_finite_step",
        "preregistered_proposal_blend": "optimizer_preregistered_replication",
    }
    summaries = {name: paired_summary(rows, block) for name, block in canonical_blocks.items()}
    payload = {
        "schema_version": "reference-aware.paper-analysis.v2",
        "title": "When the Solver Is the Label: Reference-Aware Evaluation of Neural Operators for Tsunami Surrogates",
        "scope": {
            "primary_references": list(REFERENCES),
            "secondary_references": ["muscl_hr", "boussinesq"],
            "splits": ["train", "validation"],
            "contextual_prior_evaluation_split": "prior_parent_test",
            "prior_test_access": "existing_summary_only",
            "fresh_test_access": "closed",
            "claim_boundary": "controlled evaluation and mixed/null optimizer evidence",
        },
        "metric_definitions": {
            "metric_space": "normalized_target_coordinates",
            "rmse_mae": "normalized target units; not physical metres",
            "mse": "squared normalized target units",
            "relative_l2": "computed directly on normalized targets; no physical target offset restoration",
            "solver_gap_rmse": "physical metres after applying the recorded target denormalization scale",
        },
        "geometry": geometry,
        "paired_summaries": summaries,
        "model_contract_comparisons": model_contract_comparisons(rows),
        "rows": rows,
        "source_manifest": [
            "configs/generated/gate_a_parent_trainval/gate_a_review.json",
            "experiments/parent_row_parity_pilot/pilot_summary.json",
            "experiments/reference_update_alignment_parent_confirmation/pilot_summary.json",
            "experiments/reference_proposal_blend_parent_confirmation/pilot_summary.json",
            "experiments/reference_gradient_parent_row_pilot/pilot_summary.json",
            "experiments/reference_pair_baseline_pilot/pilot_summary.json",
            "results/evidence/FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.json",
            "results/evidence/LOSS_ONLY_ROBUST_CONTROL_PILOT.json",
            "results/evidence/PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json",
            "results/evidence/TRUST_REGION_QUADRATIC_SANITY.json",
            "../tsunami-surrogate/evaluation_runs/pooled-reference-ablation-r6/primary_equal_updates.json",
        ],
    }
    write_table(payload, output_dir)
    write_evidence_manifest(output_dir, parent_evaluation_path)
    figure_geometry(geometry, figures_dir / "figure_1_benchmark_geometry.svg")
    figure_model_contract(rows, figures_dir / "figure_2_model_contract.svg")
    figure_optimizer(rows, summaries, figures_dir / "figure_3_optimizer_quality_cost.svg")
    figure_sensitivity(rows, geometry, figures_dir / "figure_4_pair_sensitivity_trust_region.svg")
    render_pngs(figures_dir)
    print(f"wrote {len(rows)} aggregate rows to {output_dir}")
    print(f"wrote figures to {figures_dir}")


if __name__ == "__main__":
    main()
