#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.benchmark_contract import validate_benchmark_contract


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the frozen parent benchmark contract"
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=ROOT / "configs/benchmark/pooled_reference_ablation_r6.yaml",
    )
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument(
        "--verify-rows",
        action="store_true",
        help="Load every pooled shard and validate scenario/input pairing",
    )
    parser.add_argument(
        "--allow-parent-commit-mismatch",
        action="store_true",
        help="Skip the parent checkout HEAD check",
    )
    args = parser.parse_args()
    report = validate_benchmark_contract(
        args.contract,
        args.parent_root,
        verify_rows=args.verify_rows,
        expected_parent_commit=not args.allow_parent_commit_mismatch,
    )
    print(
        "[contract] valid "
        f"modes={','.join(report.checked_modes)} "
        f"splits={','.join(report.checked_splits)} "
        f"row_validation={report.row_validation}"
    )


if __name__ == "__main__":
    main()
