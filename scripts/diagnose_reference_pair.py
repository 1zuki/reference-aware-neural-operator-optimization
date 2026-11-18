#!/usr/bin/env python
"""Validate the MUSCL-HR/Boussinesq train/validation pair setup."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pooled_adapter import (  # noqa: E402
    PooledReferenceDataset,
    PooledReferenceRowDataset,
    PooledReferenceRowSubsetDataset,
)
from src.data.reference_dataset import create_parent_row_loader  # noqa: E402


PAIR = ("muscl_hr", "boussinesq")


def _reject_test_path(path: Path) -> None:
    if any(part.casefold() == "test" for part in path.parts):
        raise ValueError(f"Pair diagnostic refuses test paths: {path}")


def _check_split(
    path: Path,
    *,
    cache_dir: Path | None,
    batch_size: int,
    sample_count: int,
) -> dict[str, Any]:
    _reject_test_path(path)
    rows = PooledReferenceRowDataset(path, fast_cache_dir=cache_dir)
    counts = Counter(rows._solver_by_index)
    expected = {"hydrostatic", *PAIR}
    if set(counts) != expected:
        raise ValueError(f"Unexpected solver roster in {path}: {dict(counts)}")
    if counts[PAIR[0]] != counts[PAIR[1]]:
        raise ValueError(f"Pair row counts differ in {path}: {dict(counts)}")

    matched = PooledReferenceDataset(path, fast_cache_dir=cache_dir)
    stats_path = path.parent / "normalization_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    target_scale = float(stats["targets"]["scale"])
    pair_left = matched.reference_names.index(PAIR[0])
    pair_right = matched.reference_names.index(PAIR[1])
    pair_gap_mse: list[float] = []
    checked = min(int(sample_count), len(matched))
    for index in range(len(matched)):
        item = matched[index]
        if item["x"].shape[0] != 3 or item["y"].shape[0] != 3:
            raise ValueError(f"Matched reference shape mismatch at {path} index {index}")
        pair_gap_mse.append(
            float(
                np.mean(
                    (
                        (item["y"][pair_left] - item["y"][pair_right]).numpy()
                        * target_scale
                    )
                    ** 2
                )
            )
        )

    pair = PooledReferenceRowSubsetDataset(
        path, PAIR, fast_cache_dir=cache_dir
    )
    if pair.reference_names != PAIR or set(pair._reference_by_index) != {0, 1}:
        raise ValueError("Pair reference IDs were not remapped to 0/1")
    if len(pair) != counts[PAIR[0]] + counts[PAIR[1]]:
        raise ValueError("Pair row count does not match retained solver rows")

    loader = create_parent_row_loader(
        pair,
        batch_size=int(batch_size),
        shuffle=True,
        seed=18,
        num_workers=0,
    )
    batches_checked = 0
    for batch in loader:
        values = Counter(int(value) for value in batch["reference_index"].tolist())
        expected_per_reference = int(batch["reference_index"].shape[0]) // len(PAIR)
        if values != {0: expected_per_reference, 1: expected_per_reference}:
            raise ValueError(f"Unbalanced pair batch in {path}: {dict(values)}")
        batches_checked += 1
        if batches_checked >= 4:
            break

    return {
        "path": str(path),
        "scenario_count": len(rows.scenario_ids),
        "full_rows": len(rows),
        "full_solver_counts": dict(counts),
        "pair_reference_names": list(pair.reference_names),
        "pair_rows": len(pair),
        "pair_rows_per_reference": counts[PAIR[0]],
        "sampled_matched_input_checks": checked,
        "pairwise_solver_gap_rmse": float(np.sqrt(np.mean(pair_gap_mse))),
        "pairwise_solver_gap_median_mse": float(np.median(pair_gap_mse)),
        "pairwise_solver_gap_p95_mse": float(np.percentile(pair_gap_mse, 95.0)),
        "target_denormalization_scale": target_scale,
        "batch_size": int(batch_size),
        "batches_checked": batches_checked,
        "per_reference_batch_rows": int(batch_size) // len(PAIR),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, required=True)
    parser.add_argument("--val-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=42)
    parser.add_argument("--sample-count", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.batch_size % len(PAIR):
        raise ValueError("batch size must be positive and divisible by the pair size")
    result = {
        "schema_id": "reference-aware.muscl-boussinesq-pair-diagnostic.v1",
        "pair": list(PAIR),
        "test_access": "forbidden",
        "splits": {
            "train": _check_split(
                args.train_path,
                cache_dir=(args.cache_dir / "train" if args.cache_dir else None),
                batch_size=args.batch_size,
                sample_count=args.sample_count,
            ),
            "val": _check_split(
                args.val_path,
                cache_dir=(args.cache_dir / "val" if args.cache_dir else None),
                batch_size=args.batch_size,
                sample_count=args.sample_count,
            ),
        },
    }
    if result["splits"]["train"]["pair_reference_names"] != result["splits"]["val"]["pair_reference_names"]:
        raise ValueError("Train and validation pair rosters differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"[pair-diagnostic] wrote {args.output}")


if __name__ == "__main__":
    main()
