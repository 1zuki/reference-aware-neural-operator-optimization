#!/usr/bin/env python
"""Run R0 directly from the external parent train/validation pools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pooled_adapter import PooledReferenceDataset
from src.evaluation.r0_signal import (
    analyze_signal_arrays,
    compute_signal_arrays,
    json_ready,
)
from src.models import build_model


def _reject_test_path(path: Path) -> None:
    if any(part.casefold() == "test" for part in path.parts):
        raise ValueError(f"R0 refuses test path: {path}")


def _validate_checkpoint_config(checkpoint: object, config: dict) -> dict:
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must contain a mapping")
    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, dict):
        raise TypeError("checkpoint is missing its saved training config")
    for section in ("model", "data"):
        if saved_config.get(section) != config.get(section):
            raise ValueError(
                f"checkpoint {section} contract differs from the requested R0 config"
            )
    return checkpoint


def _summarize_split(
    model: torch.nn.Module,
    dataset: PooledReferenceDataset,
    *,
    device: torch.device,
    batch_size: int,
    max_scenarios: int | None,
) -> tuple[object, int]:
    count = (
        min(len(dataset), max_scenarios) if max_scenarios is not None else len(dataset)
    )
    if count <= 0:
        raise ValueError(f"Empty split: {dataset.contract.split}")
    summaries = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            rows = [
                dataset[index] for index in range(start, min(start + batch_size, count))
            ]
            inputs = torch.stack([row["x"] for row in rows]).to(device)
            targets = torch.stack([row["y"] for row in rows]).numpy()
            predictions = torch.stack(
                [
                    model(
                        inputs,
                        torch.full(
                            (inputs.shape[0],),
                            reference,
                            device=device,
                            dtype=torch.long,
                        ),
                    ).cpu()
                    for reference in range(dataset.num_references)
                ],
                dim=1,
            ).numpy()
            summaries.append(
                compute_signal_arrays(inputs.cpu().numpy(), targets, predictions)
            )
            print(
                f"[{dataset.contract.split}] {min(start + batch_size, count)}/{count}",
                flush=True,
            )

    fields = (
        "absolute_disagreement",
        "relative_disagreement",
        "baseline_rmse",
        "target_energy",
        "source_amplitude",
        "source_spatial_variance",
        "single_reference_difficulty",
    )
    merged = type(summaries[0])(
        **{
            field: np.concatenate([getattr(item, field) for item in summaries], axis=0)
            for field in fields
        }
    )
    return merged, count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument(
        "--disagreement",
        choices=("absolute_disagreement", "relative_disagreement"),
        default="relative_disagreement",
    )
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = config["data"]
    train_root = (ROOT / data_cfg["train_path"]).resolve()
    val_root = (ROOT / data_cfg["val_path"]).resolve()
    _reject_test_path(train_root)
    _reject_test_path(val_root)
    train_dataset = PooledReferenceDataset(train_root)
    val_dataset = PooledReferenceDataset(val_root)
    if train_dataset.reference_names != val_dataset.reference_names:
        raise ValueError("train and validation reference rosters differ")
    device = torch.device(args.device)
    model = build_model(
        config,
        input_channels=train_dataset.input_channels,
        output_channels=train_dataset.output_channels,
        num_references=train_dataset.num_references,
    ).to(device)
    checkpoint = _validate_checkpoint_config(
        torch.load(args.checkpoint, map_location=device, weights_only=False), config
    )
    model.load_state_dict(checkpoint["model"])
    train_arrays, train_count = _summarize_split(
        model,
        train_dataset,
        device=device,
        batch_size=args.batch_size,
        max_scenarios=args.max_scenarios,
    )
    val_arrays, val_count = _summarize_split(
        model,
        val_dataset,
        device=device,
        batch_size=args.batch_size,
        max_scenarios=args.max_scenarios,
    )
    report = analyze_signal_arrays(
        train_arrays,
        val_arrays,
        reference_names=tuple(train_dataset.reference_names),
        train_scenarios=train_count,
        validation_scenarios=val_count,
        disagreement=args.disagreement,
        bins=args.bins,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    report["provenance"] = {
        "checkpoint": str(args.checkpoint),
        "train_root": str(train_root),
        "validation_root": str(val_root),
        "max_scenarios": args.max_scenarios,
        "device": str(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(json_ready(report), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[r0-parent] decision={report['decision']} "
        f"train={train_count} val={val_count} output={args.output}"
    )
    if report["decision"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
