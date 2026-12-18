#!/usr/bin/env python3
"""Compute paired scenario bootstrap summaries from frozen transfer scores."""

from __future__ import annotations

import argparse
import csv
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


def strength_contrasts(payload, samples, seed):
    """Compare disjoint strata while retaining all reference rows of each scenario."""
    rng = np.random.default_rng(seed)
    strength = payload["scenario_strength"]
    ids = sorted(strength)
    keys = [f"{sid}|{r}" for sid in ids for r in range(3)]
    x = np.array([strength[sid] for sid in ids])
    high = x >= np.quantile(x, .75)
    assert len(ids) == 1000 and high.sum() == 250 and np.isfinite(x).all()
    runs = payload["runs"]

    def scores(rows):
        assert rows.keys() == set(keys)
        values = np.array([rows[k] for k in keys]).reshape(-1, 3)
        assert np.isfinite(values).all()
        return values

    for name in LABELS:
        common = sorted(runs[name].keys() & runs["adamw"].keys())
        assert len(common) == (2 if name == "cagrad_madam_adam" else 4)
        differences = np.array([scores(runs[name][s]) - scores(runs["adamw"][s]) for s in common])
        wins = (differences.mean(axis=0) < 0).sum(axis=1)
        paired = differences.mean(axis=2)
        lower, upper = paired[:, ~high], paired[:, high]
        shifts = upper.mean(axis=1) - lower.mean(axis=1)

        def resample(group):
            return rng.choice(group.mean(axis=0), (samples, group.shape[1])).mean(axis=1)

        lo, hi = np.quantile(resample(upper) - resample(lower), [.025, .975])
        row = dict(condition=name, pairs=len(common), lower=lower.mean(), upper=upper.mean(),
                   shift=shifts.mean(), low95=lo, high95=hi, positive_seeds=int(sum(shifts > 0)))
        for label, values in (("all", wins), ("high", wins[high])):
            for count in range(4):
                row[f"{label}_wins_{count}"] = int(sum(values == count))
        yield row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/frozen_transfer/scenario_scores.json"))
    parser.add_argument("--output", type=Path, default=Path("results/frozen_transfer/bootstrap_summary.json"))
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--strength-csv", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    if args.strength_csv:
        rows = list(strength_contrasts(payload, args.samples, args.seed))
        with args.strength_csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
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
