#!/usr/bin/env python
"""Run the train/validation-only DCRP R0 signal gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.r0_signal import analyze_r0, json_ready, load_signal_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bundle", type=Path, required=True)
    parser.add_argument("--val-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--disagreement",
        choices=("absolute_disagreement", "relative_disagreement"),
        default="relative_disagreement",
    )
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    train = load_signal_bundle(args.train_bundle, expected_split="train")
    validation = load_signal_bundle(args.val_bundle, expected_split="val")
    report = analyze_r0(
        train,
        validation,
        disagreement=args.disagreement,
        bins=args.bins,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(json_ready(report), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[r0] decision={report['decision']} "
        f"delta_rmse={report['true']['delta_rmse_augmented_minus_base']:.6g} "
        f"output={args.output}"
    )
    if report["decision"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
