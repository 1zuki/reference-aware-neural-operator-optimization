#!/usr/bin/env python
"""Audit residual energy by radial Fourier band for an R0 prediction bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from src.evaluation.r0_signal import load_signal_bundle
from src.evaluation.spectral import spectral_band_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--bins", type=int, default=8)
    args = parser.parse_args()
    bundle = load_signal_bundle(args.bundle, expected_split=args.split)
    prediction = bundle.predictions.reshape(-1, *bundle.predictions.shape[2:])
    target = bundle.targets.reshape(-1, *bundle.targets.shape[2:])
    report = spectral_band_report(prediction, target, bins=args.bins)
    report["split"] = bundle.split
    report["scenario_count"] = len(bundle.scenario_ids)
    report["reference_count"] = len(bundle.reference_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[spectral-audit] split={bundle.split} scenarios={len(bundle.scenario_ids)} "
        f"high_frequency_residual_fraction={report['high_frequency_residual_fraction']:.6g} "
        f"output={args.output}"
    )


if __name__ == "__main__":
    main()
