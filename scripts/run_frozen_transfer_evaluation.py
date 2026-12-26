#!/usr/bin/env python3
"""Evaluate frozen optimizer checkpoints on validation transfer slices."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pooled_adapter import PooledReferenceRowDataset
from src.models import build_model
from src.utils.config import load_config
from src.utils.device import resolve_device

LABELS = {
    "adamw": "AdamW",
    "cagrad_adamw": "CAGrad--AdamW",
    "pcgrad_adamw": "PCGrad--AdamW",
    "config_adamw": "ConFIG--AdamW",
    "cagrad_adam": "CAGrad--Adam",
    "cagrad_madam_adam": "CAGrad--MAdam--Adam",
}
REFERENCE_NAMES = ("hydrostatic", "muscl_hr", "boussinesq")


class RowSubset(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = tuple(int(i) for i in indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.dataset[self.indices[index]]


def _canonical_solver(value: str) -> str:
    value = str(value).casefold()
    return {"swe_hydrostatic": "hydrostatic", "swe_muscl_hr": "muscl_hr"}.get(value, value)


def _validation_metadata(root: Path) -> tuple[dict[str, float], dict[int, str], dict[int, float]]:
    scenario_strength: dict[str, float] = {}
    row_solver: dict[int, str] = {}
    row_strength: dict[int, float] = {}
    offset = 0
    manifest = json.loads((root / "shards_manifest.json").read_text())
    for shard in manifest["shards"]:
        with np.load(root / shard["file"], allow_pickle=False) as payload:
            scenario = payload["scenario_id"].astype(str)
            solver = payload["solver_name"].astype(str)
            strength = payload["source_strength"].astype(float)
        for local, (sid, name, value) in enumerate(zip(scenario, solver, strength)):
            scenario_strength.setdefault(sid, float(value))
            if abs(scenario_strength[sid] - float(value)) > 1e-7:
                raise ValueError(f"source-strength mismatch for {sid}")
            row_solver[offset + local] = _canonical_solver(name)
            row_strength[offset + local] = float(value)
        offset += len(scenario)
    return scenario_strength, row_solver, row_strength


def _indices(root: Path, dataset: Dataset) -> dict[str, list[int]]:
    scenario_strength, row_solver, _ = _validation_metadata(root)
    threshold = float(np.quantile(np.asarray(list(scenario_strength.values())), 0.75))
    high = {sid for sid, value in scenario_strength.items() if value >= threshold}
    expected_scenarios = 2500 if "test" in {part.casefold() for part in root.resolve().parts} else 1000
    if len(scenario_strength) != expected_scenarios or len(high) != expected_scenarios // 4:
        raise ValueError(f"Unexpected split contract: scenarios={len(scenario_strength)}, high_strength={len(high)}")
    slices = {
        "all_validation": list(range(len(dataset))),
        "reference_hydrostatic": [],
        "reference_muscl_hr": [],
        "reference_boussinesq": [],
        "iid_high_strength_q75": high,
    }
    for index in range(len(dataset)):
        solver = row_solver[index]
        slices[f"reference_{solver}"].append(index)
    slices["metadata"] = {"high_strength_threshold": threshold, "high_strength_scenarios": len(high)}
    return slices


def _empty_accumulator(reference_count: int) -> dict:
    return {
        "error": torch.zeros(reference_count, 50, dtype=torch.float64),
        "target": torch.zeros(reference_count, 50, dtype=torch.float64),
        "absolute": torch.zeros(reference_count, 50, dtype=torch.float64),
        "count": torch.zeros(reference_count, 50, dtype=torch.float64),
    }


def _finalize_accumulator(accumulator: dict) -> dict:
    error = accumulator["error"]
    target = accumulator["target"]
    absolute = accumulator["absolute"]
    count = accumulator["count"]
    horizon = (error.sqrt() / target.sqrt().clamp_min(1e-12)).numpy()
    rows = []
    names = REFERENCE_NAMES if error.shape[0] == len(REFERENCE_NAMES) else ("selected",)
    for index, name in enumerate(names):
        rows.append({
            "reference": name,
            "rel_l2": float(np.sqrt(error[index].sum().item()) / max(np.sqrt(target[index].sum().item()), 1e-12)),
            "mae": float((absolute[index].sum() / count[index].sum().clamp_min(1)).item()),
            "rmse": float(np.sqrt((error[index].sum() / count[index].sum().clamp_min(1)).item())),
            "horizon_rel_l2": horizon[index].tolist(),
        })
    values = [row["rel_l2"] for row in rows]
    return {
        "references": rows,
        "mean_reference_rel_l2": float(np.mean(values)),
        "worst_reference_rel_l2": float(np.max(values)),
        "horizon_mean_rel_l2": np.mean(horizon, axis=0).tolist(),
    }


def _evaluate(model, loader, device: torch.device, reference_count: int, accumulators: dict[str, dict], high_scenarios: set[str]) -> tuple[dict, dict[str, list[float]]]:
    scenario_scores: dict[str, list[float]] = {}
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            ref = batch["reference_index"].to(device)
            pred = model(x, ref)
            delta = pred - y
            row_scores = (
                delta.square().sum(dim=(-1, -2, -3)).sqrt()
                / y.square().sum(dim=(-1, -2, -3)).sqrt().clamp_min(1e-12)
            ).detach().cpu().tolist()
            for scenario, reference, score in zip(
                batch["scenario_id"], ref.detach().cpu().tolist(), row_scores
            ):
                scenario_scores[f"{scenario}|{reference}"] = float(score)
            _update(accumulators["all_validation"], delta, y, ref, reference_count)
            high_mask = torch.tensor(
                [str(value) in high_scenarios for value in batch["scenario_id"]],
                device=device,
                dtype=torch.bool,
            )
            if bool(high_mask.any()):
                _update(
                    accumulators["iid_high_strength_q75"],
                    delta[high_mask],
                    y[high_mask],
                    ref[high_mask],
                    reference_count,
                )
            for index, reference in enumerate(REFERENCE_NAMES):
                mask = ref == index
                if bool(mask.any()):
                    _update(
                        accumulators[f"reference_{reference}"],
                        delta[mask],
                        y[mask],
                        torch.zeros(int(mask.sum()), dtype=ref.dtype, device=ref.device),
                        1,
                    )
    return {name: _finalize_accumulator(acc) for name, acc in accumulators.items()}, scenario_scores


def _evaluate_forced_reference(model, loader, device: torch.device, forced_reference: int) -> dict:
    """Score each target reference while forcing one conditioning ID."""
    error = torch.zeros(3, 50, dtype=torch.float64)
    target = torch.zeros_like(error)
    count = torch.zeros_like(error)
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            target_ref = batch["reference_index"].to(device)
            forced_ref = torch.full_like(target_ref, int(forced_reference))
            prediction = model(x, forced_ref)
            delta = prediction - y
            for index in range(3):
                mask = target_ref == index
                if bool(mask.any()):
                    error[index] += delta[mask].square().sum(dim=(-1, -2)).sum(dim=0).cpu().double()
                    target[index] += y[mask].square().sum(dim=(-1, -2)).sum(dim=0).cpu().double()
                    count[index] += delta[mask].shape[0] * delta.shape[-1] * delta.shape[-2]
    rel_l2 = error.sqrt() / target.sqrt().clamp_min(1e-12)
    return {
        "forced_reference": REFERENCE_NAMES[forced_reference],
        "reference_rel_l2": [
            float(error[index].sum().sqrt() / target[index].sum().sqrt().clamp_min(1e-12))
            for index in range(3)
        ],
        "horizon_rel_l2": rel_l2.tolist(),
        "mean_reference_rel_l2": float(rel_l2.mean(dim=1).mean().item()),
    }


def _update(accumulator: dict, delta: torch.Tensor, target: torch.Tensor, ref: torch.Tensor, reference_count: int) -> None:
    for index in range(reference_count):
        mask = ref == index
        if bool(mask.any()):
            d = delta[mask]
            t = target[mask]
            accumulator["error"][index] += d.square().sum(dim=(-1, -2)).sum(dim=0).cpu().double()
            accumulator["target"][index] += t.square().sum(dim=(-1, -2)).sum(dim=0).cpu().double()
            accumulator["absolute"][index] += d.abs().sum(dim=(-1, -2)).sum(dim=0).cpu().double()
            accumulator["count"][index] += d.shape[0] * d.shape[-1] * d.shape[-2]


def _load_model(run_dir: Path, dataset: Dataset, device: torch.device):
    config = load_config(run_dir / "config.yaml")
    model = build_model(config, input_channels=dataset.input_channels, output_channels=dataset.output_channels, num_references=3).to(device)
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _plot(results: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    conditions = list(LABELS)
    slices = ["all_validation", "reference_hydrostatic", "reference_muscl_hr", "reference_boussinesq", "iid_high_strength_q75"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(conditions))
    width = 0.16
    for i, split in enumerate(slices):
        values = [results[c][split]["mean_reference_rel_l2"] for c in conditions]
        axes[0].bar(x + (i - 2) * width, values, width, label=split.replace("_", " "))
    axes[0].set_xticks(x, [LABELS[c] for c in conditions], rotation=28, ha="right")
    axes[0].set_ylabel("Mean reference relative $L_2$")
    axes[0].grid(axis="y", alpha=.25)
    axes[0].legend(fontsize=7, frameon=False)
    for condition in conditions:
        curve = results[condition]["all_validation"]["horizon_mean_rel_l2"]
        axes[1].plot(np.arange(1, len(curve) + 1), curve, label=LABELS[condition])
    axes[1].set_xlabel("Output frame")
    axes[1].set_ylabel("Relative $L_2$")
    axes[1].grid(alpha=.25)
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle("Frozen-checkpoint transfer on the validation pool")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "tsunami-surrogate/data/processed/pooled_reference_ablation/conditioned/val")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "experiments/published_optimizers_256")
    parser.add_argument("--output", type=Path, default=ROOT / "results/frozen_transfer/summary.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--expected-checkpoints", type=int, default=26)
    parser.add_argument("--fast-cache", type=Path)
    parser.add_argument(
        "--wrong-id-output",
        type=Path,
        help="also evaluate all nine target/conditioning ID mappings",
    )
    args = parser.parse_args()
    is_test = args.data_root.resolve().name.casefold() == "test" or "test" in {part.casefold() for part in args.data_root.resolve().parts}
    if is_test and not args.allow_test:
        raise ValueError("Frozen transfer evaluation refuses test paths")
    device = resolve_device(args.device)
    base = PooledReferenceRowDataset(args.data_root, fast_cache_dir=args.fast_cache)
    slices = _indices(args.data_root, base)
    metadata = slices.pop("metadata")
    high_scenarios = set()
    scenario_strength, _, _ = _validation_metadata(args.data_root)
    threshold = metadata["high_strength_threshold"]
    high_scenarios = {sid for sid, value in scenario_strength.items() if value >= threshold}
    loader_kwargs = {"batch_size": 63, "shuffle": False, "num_workers": 0, "pin_memory": device.type == "cuda"}
    results = {}
    scenario_results = {}
    wrong_id_results = {}
    completed = sorted(args.runs_root.glob("*/seed_*/best.pt"))
    if len(completed) != args.expected_checkpoints:
        raise ValueError(f"Expected {args.expected_checkpoints} completed frozen checkpoints, found {len(completed)}")
    for checkpoint in completed:
        condition = checkpoint.parent.parent.name
        run_dir = checkpoint.parent
        model = _load_model(run_dir, base, device)
        results.setdefault(condition, {})
        loader = DataLoader(base, **loader_kwargs)
        accumulators = {
            name: _empty_accumulator(1 if name.startswith("reference_") else 3)
            for name in slices
        }
        evaluated, scenario_scores = _evaluate(model, loader, device, 3, accumulators, high_scenarios)
        scenario_results.setdefault(condition, {})[str(run_dir.name.split("_")[-1])] = scenario_scores
        for name in slices:
            results[condition][name] = results[condition].get(name, [])
            results[condition][name].append({"seed": int(run_dir.name.split("_")[-1]), **evaluated[name]})
        if args.wrong_id_output is not None:
            wrong_id_results.setdefault(condition, {})[str(run_dir.name.split("_")[-1])] = {
                "forced_reference": [
                    _evaluate_forced_reference(model, loader, device, reference)
                    for reference in range(3)
                ],
            }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if set(results) != set(LABELS) or any(
        len(splits["all_validation"]) != len(splits["iid_high_strength_q75"])
        for splits in results.values()
    ):
        raise ValueError("Frozen transfer result roster is incomplete")
    split_name = "test" if is_test else "validation"
    aggregate = {"schema_version": "frozen-transfer.v1", "split": split_name, "high_strength_definition": "upper quartile of unique scenarios", "high_strength_threshold": metadata["high_strength_threshold"], "high_strength_scenarios": metadata["high_strength_scenarios"], "results": {}}
    for condition, splits in results.items():
        aggregate["results"][condition] = {}
        for name, rows in splits.items():
            aggregate["results"][condition][name] = {
                "runs": rows,
                "mean_reference_rel_l2": float(np.mean([r["mean_reference_rel_l2"] for r in rows])),
                "worst_reference_rel_l2": float(np.mean([r["worst_reference_rel_l2"] for r in rows])),
                "horizon_mean_rel_l2": np.mean([r["horizon_mean_rel_l2"] for r in rows], axis=0).tolist(),
            }
    table_path = args.output.with_name("frozen_transfer_summary.csv")
    with table_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "all_validation", "hydrostatic", "muscl_hr", "boussinesq", "iid_high_strength_q75"])
        for condition in LABELS:
            values = aggregate["results"].get(condition, {})
            writer.writerow([condition] + [values[name]["mean_reference_rel_l2"] for name in ("all_validation", "reference_hydrostatic", "reference_muscl_hr", "reference_boussinesq", "iid_high_strength_q75")])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregate, indent=2) + "\n")
    scenario_output = args.output.with_name("scenario_scores.json")
    scenario_output.write_text(json.dumps({"scenario_strength": scenario_strength, "runs": scenario_results}, indent=2) + "\n")
    if args.wrong_id_output is not None:
        args.wrong_id_output.parent.mkdir(parents=True, exist_ok=True)
        args.wrong_id_output.write_text(
            json.dumps(
                {
                    "schema_version": "wrong-conditioning-id.v1",
                    "split": split_name,
                    "reference_names": list(REFERENCE_NAMES),
                    "runs": wrong_id_results,
                },
                indent=2,
            )
            + "\n"
        )
    try:
        _plot(aggregate["results"], args.output.parent / "frozen_transfer")
        figure_status = " and figures"
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        figure_status = "; figures pending because matplotlib is unavailable in this environment"
    print(f"wrote {args.output}{figure_status}; high-strength threshold={metadata['high_strength_threshold']:.8f}")


if __name__ == "__main__":
    main()
