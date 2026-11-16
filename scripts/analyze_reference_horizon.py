#!/usr/bin/env python
"""Compare validation error by solver reference and output horizon."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pooled_adapter import PooledReferenceRowDataset
from src.data.reference_dataset import create_parent_row_loader
from src.models import build_model
from src.utils.config import load_config
from src.utils.device import resolve_device


def _reject_test_path(path: str | Path) -> None:
    if any(part.casefold() == "test" for part in Path(path).parts):
        raise ValueError(f"horizon analysis refuses test path: {path}")


def _load_run(run_dir: Path, device: torch.device) -> dict[str, Any]:
    config = load_config(run_dir / "config.yaml")
    data_cfg = config["data"]
    _reject_test_path(data_cfg["train_path"])
    _reject_test_path(data_cfg["val_path"])
    fast_cache_dir = data_cfg.get("fast_cache_dir")
    cache_dir = Path(fast_cache_dir) / "val" if fast_cache_dir else None
    dataset = PooledReferenceRowDataset(data_cfg["val_path"], fast_cache_dir=cache_dir)
    loader = create_parent_row_loader(
        dataset,
        batch_size=int(data_cfg.get("batch_size", 63)),
        shuffle=False,
        seed=int(config.get("seed", 42)),
        num_workers=0,
    )
    model = build_model(
        config,
        input_channels=dataset.input_channels,
        output_channels=dataset.output_channels,
        num_references=dataset.num_references,
    ).to(device)
    checkpoint = torch.load(
        run_dir / "best.pt", map_location=device, weights_only=False
    )
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model"), dict
    ):
        raise TypeError(f"invalid checkpoint: {run_dir / 'best.pt'}")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    error_sum = torch.zeros(
        dataset.num_references, dataset.output_channels, dtype=torch.float64
    )
    target_sum = torch.zeros_like(error_sum)
    with torch.no_grad():
        for raw_batch in loader:
            x = raw_batch["x"].to(device)
            y = raw_batch["y"].to(device)
            reference = raw_batch["reference_index"].to(device)
            prediction = model(x, reference)
            if prediction.shape != y.shape:
                raise ValueError(
                    f"prediction/target mismatch: {prediction.shape} vs {y.shape}"
                )
            squared_error = (prediction - y).square().sum(dim=(-1, -2))
            squared_target = y.square().sum(dim=(-1, -2))
            for index in range(dataset.num_references):
                mask = reference == index
                if bool(mask.any()):
                    error_sum[index] += squared_error[mask].sum(dim=0).cpu().double()
                    target_sum[index] += squared_target[mask].sum(dim=0).cpu().double()
    rel_l2 = error_sum.sqrt() / target_sum.sqrt().clamp_min(1e-12)
    return {
        "run_dir": str(run_dir.resolve()),
        "seed": int(config["seed"]),
        "reference_names": list(dataset.reference_names),
        "horizon_rel_l2": rel_l2.tolist(),
        "reference_rel_l2": (
            error_sum.sum(dim=1).sqrt() / target_sum.sum(dim=1).sqrt().clamp_min(1e-12)
        ).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, action="append", required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if len(args.baseline) != len(args.candidate):
        raise ValueError("baseline and candidate counts must match")
    device = resolve_device(args.device)
    rows = []
    for baseline_path, candidate_path in zip(args.baseline, args.candidate):
        baseline = _load_run(baseline_path, device)
        candidate = _load_run(candidate_path, device)
        if baseline["seed"] != candidate["seed"]:
            raise ValueError("paired run seeds differ")
        if baseline["reference_names"] != candidate["reference_names"]:
            raise ValueError("paired reference rosters differ")
        baseline_horizon = torch.tensor(baseline["horizon_rel_l2"])
        candidate_horizon = torch.tensor(candidate["horizon_rel_l2"])
        rows.append(
            {
                "seed": baseline["seed"],
                "reference_names": baseline["reference_names"],
                "baseline_reference_rel_l2": baseline["reference_rel_l2"],
                "candidate_reference_rel_l2": candidate["reference_rel_l2"],
                "candidate_minus_baseline_horizon_rel_l2": (
                    candidate_horizon - baseline_horizon
                ).tolist(),
            }
        )
    output = {
        "schema_version": "reference-horizon-comparison.v1",
        "split": "validation",
        "device": str(device),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
