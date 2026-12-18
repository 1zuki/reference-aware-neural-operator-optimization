#!/usr/bin/env python3
"""Compute paired scenario bootstrap summaries from frozen transfer scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LABELS = {
    "cagrad_adamw": "CAGrad--AdamW",
    "pcgrad_adamw": "PCGrad--AdamW",
    "config_adamw": "ConFIG--AdamW",
    "cagrad_adam": "CAGrad--Adam",
    "cagrad_madam_adam": "CAGrad--MAdam--Adam",
}


def bootstrap(values: np.ndarray, rng: np.random.Generator, samples: int) -> dict:
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return {
        "mean_delta": float(values.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "win_fraction": float(np.mean(values < 0.0)),
        "n_scenarios": int(len(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/frozen_transfer/scenario_scores.json"))
    parser.add_argument("--output", type=Path, default=Path("results/frozen_transfer/bootstrap_summary.json"))
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    runs = payload["runs"]
    rng = np.random.default_rng(args.seed)
    output = {"schema_version": "frozen-transfer-bootstrap.v1", "control": "adamw", "bootstrap_samples": args.samples, "comparisons": {}}
    for condition in LABELS:
        common = sorted(set(runs["adamw"]) & set(runs[condition]))
        slices = {"all_validation": [], "iid_high_strength_q75": []}
        strength = payload["scenario_strength"]
        threshold = float(np.quantile(np.asarray(list(strength.values())), 0.75))
        high = {sid for sid, value in strength.items() if float(value) >= threshold}
        by_scenario = {"all_validation": {}, "iid_high_strength_q75": {}}
        for seed in common:
            baseline = runs["adamw"][seed]
            candidate = runs[condition][seed]
            per_scenario = {}
            for key in sorted(set(baseline) & set(candidate)):
                scenario = key.split("|", 1)[0]
                per_scenario.setdefault(scenario, []).append(candidate[key] - baseline[key])
            for scenario, values in per_scenario.items():
                by_scenario["all_validation"].setdefault(scenario, []).append(float(np.mean(values)))
                if scenario in high:
                    by_scenario["iid_high_strength_q75"].setdefault(scenario, []).append(float(np.mean(values)))
        for name in slices:
            slices[name] = [float(np.mean(values)) for values in by_scenario[name].values()]
        output["comparisons"][condition] = {name: bootstrap(np.asarray(values), rng, args.samples) for name, values in slices.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
