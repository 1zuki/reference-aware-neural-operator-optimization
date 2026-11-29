#!/usr/bin/env python
"""Summarize only completed validation runs; report missing pairs explicitly."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scipy.stats import t

from scripts.run_cagrad_pilot import read_status, summarize_run
from scripts.run_optimizer_evaluation import load_campaign, plan_jobs
from src.utils.io import atomic_write_text


def aggregate(config, jobs):
    rows, missing = [], []
    for job in jobs:
        reuse = job["reuse"]
        if reuse and reuse["state"] == "reused":
            row = {**reuse["result"], "origin": "reused"}
        elif read_status(Path(job["output_dir"])).get("status") == "completed":
            row = {
                **summarize_run(job["condition"], job["seed"], Path(job["output_dir"])),
                "origin": "evaluation",
            }
        else:
            missing.append({"condition": job["condition"], "seed": job["seed"]})
            continue
        diagnostic = Path(row["output_dir"]) / "diagnostics.jsonl"
        row["hardware"] = None
        if diagnostic.is_file():
            with diagnostic.open() as handle:
                metadata = json.loads(handle.readline())
            row["hardware"] = metadata.get("device")
        rows.append(row)
    comparisons = {}
    for candidate, control in config["campaign"]["controls"].items():
        pairs = []
        for seed in config["campaign"]["seeds"]:
            matched = {r["condition"]: r for r in rows if r["seed"] == seed}
            if candidate not in matched or control not in matched:
                continue
            a, b = matched[candidate], matched[control]
            if (
                not a["initial_model_sha256"]
                or a["initial_model_sha256"] != b["initial_model_sha256"]
            ):
                raise ValueError(f"Unmatched initialization: {candidate}, seed {seed}")
            pairs.append(
                {
                    "seed": seed,
                    **{
                        metric: a["best_val"][metric] - b["best_val"][metric]
                        for metric in (
                            "worst_reference_rel_l2",
                            "mean_reference_rel_l2",
                            "rel_l2",
                        )
                    },
                }
            )
        intervals = {}
        for metric in ("worst_reference_rel_l2", "mean_reference_rel_l2", "rel_l2"):
            values = [p[metric] for p in pairs]
            mean = statistics.mean(values) if values else None
            margin = (
                float(t.ppf(0.975, len(values) - 1))
                * statistics.stdev(values)
                / len(values) ** 0.5
                if len(values) > 1
                else None
            )
            intervals[metric] = {
                "n": len(values),
                "mean_delta": mean,
                "ci95_descriptive": [mean - margin, mean + margin]
                if margin is not None
                else None,
                "improved_seeds": sum(x < 0 for x in values),
            }
        comparisons[candidate] = {
            "control": control,
            "pairs": pairs,
            "intervals": intervals,
        }
    return {
        "schema_version": "published-optimizer-summary.v1",
        "test_access": "forbidden",
        "status": "partial" if missing else "completed",
        "missing_runs": missing,
        "results": rows,
        "comparisons": comparisons,
        "interval_scope": "descriptive paired t intervals; no multiplicity-adjusted superiority claim",
        "timing_scope": "recorded per-run hardware; cross-hardware times are not a controlled speed comparison",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiment/published_optimizers_256.yaml",
    )
    parser.add_argument("--reuse-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_campaign(args.config)
    result = aggregate(config, plan_jobs(config, args.reuse_root))
    atomic_write_text(args.output, json.dumps(result, indent=2) + "\n")
    print(f"{len(result['results'])} completed; {len(result['missing_runs'])} missing")


if __name__ == "__main__":
    main()
