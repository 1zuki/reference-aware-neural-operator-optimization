#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.fresh_test_reservation import validate_fresh_test_reservation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the unopened fresh-test reservation"
    )
    parser.add_argument(
        "--reservation",
        type=Path,
        default=ROOT / "configs/benchmark/fresh_final_test_reservation.yaml",
    )
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument(
        "--allow-parent-commit-mismatch",
        action="store_true",
        help="Skip the parent checkout HEAD check",
    )
    args = parser.parse_args()
    report = validate_fresh_test_reservation(
        args.reservation,
        args.parent_root,
        expected_parent_commit=not args.allow_parent_commit_mismatch,
    )
    print(
        "[fresh-test] reservation valid "
        f"status={report.status} seed={report.candidate_seed} "
        f"scenarios={report.scenario_count} "
        f"raw_root_absent={report.existing_test_roots_absent}"
    )


if __name__ == "__main__":
    main()
