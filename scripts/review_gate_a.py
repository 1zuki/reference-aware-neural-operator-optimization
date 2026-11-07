#!/usr/bin/env python
"""Create a train/validation-only, paired-seed Gate A evidence review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.summarize_gate_a import _describe, summarize_suite
from scripts.validate_gate_a_artifacts import validate_suite

DEFAULT_RUNS_FILE = ROOT / "configs/generated/gate_a_parent_trainval/runs.tsv"
_REVIEW_CONTROLS = ("independent", "shared_trunk_heads")


def _run_metric(run: dict[str, Any], metric: str) -> float | None:
    if metric == "best_checkpoint_value":
        value = run.get(metric)
    else:
        value = run.get("best_val", {}).get(metric)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _completed_runs(summary: dict[str, Any], control: str) -> dict[int, dict[str, Any]]:
    return {
        int(run["seed"]): run
        for run in summary["runs"]
        if run.get("control") == control and run.get("status") == "completed"
    }


def _paired_comparison(
    summary: dict[str, Any], *, baseline: str, comparator: str, metric: str
) -> dict[str, Any]:
    left = _completed_runs(summary, baseline)
    right = _completed_runs(summary, comparator)
    seeds = sorted(set(left) & set(right))
    rows: list[dict[str, Any]] = []
    differences: list[float] = []
    for seed in seeds:
        left_value = _run_metric(left[seed], metric)
        right_value = _run_metric(right[seed], metric)
        if left_value is None or right_value is None:
            continue
        difference = left_value - right_value
        differences.append(difference)
        rows.append(
            {
                "seed": seed,
                "baseline_value": left_value,
                "comparator_value": right_value,
                "baseline_minus_comparator": difference,
            }
        )
    stats = _describe(differences)
    positive_count = sum(value > 0 for value in differences)
    stats.update(
        {
            "baseline": baseline,
            "comparator": comparator,
            "metric": metric,
            "seeds": [row["seed"] for row in rows],
            "positive_fraction": positive_count / len(differences)
            if differences
            else None,
            "paired_rows": rows,
        }
    )
    return stats


def _resource_comparison(summary: dict[str, Any], comparator: str) -> dict[str, Any]:
    controls = {item["control"]: item for item in summary["controls"]}
    conditioned = controls.get("conditioned", {})
    other = controls.get(comparator, {})
    conditioned_total = conditioned.get("resource_totals", {})
    other_total = other.get("resource_totals", {})
    fields = (
        "completed_train_wall_time_s",
        "completed_validation_wall_time_s",
        "completed_optimizer_diagnostic_wall_time_s",
        "observed_peak_process_rss_bytes",
    )
    return {
        "comparator": comparator,
        "conditioned": {field: conditioned_total.get(field) for field in fields},
        "comparison_control": {field: other_total.get(field) for field in fields},
        "conditioned_minus_comparison": {
            field: (
                conditioned_total.get(field) - other_total.get(field)
                if conditioned_total.get(field) is not None
                and other_total.get(field) is not None
                else None
            )
            for field in fields
        },
    }


def build_review(summary: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    comparisons: list[dict[str, Any]] = []
    metrics = {"best_checkpoint_value"}
    for run in summary["runs"]:
        metrics.update(run.get("best_val", {}).keys())
    for comparator in _REVIEW_CONTROLS:
        for metric in sorted(metrics):
            comparison = _paired_comparison(
                summary,
                baseline="conditioned",
                comparator=comparator,
                metric=metric,
            )
            if comparison["paired_rows"]:
                comparisons.append(comparison)

    overall = [
        item for item in comparisons if item["metric"] == "best_checkpoint_value"
    ]
    positive_consistent = bool(overall) and all(
        item.get("mean", 0.0) > 0 and item.get("positive_fraction") == 1.0
        for item in overall
    )
    negative_consistent = bool(overall) and all(
        item.get("mean", 0.0) < 0 and item.get("positive_fraction") == 0.0
        for item in overall
    )
    if positive_consistent:
        verdict = "supports_gate_a_followup"
    elif negative_consistent:
        verdict = "does_not_support_sharing_cost"
    else:
        verdict = "inconclusive"
    return {
        "suite_id": summary["suite_id"],
        "test_access": "forbidden",
        "artifact_validation": validation,
        "final_ready": bool(validation.get("final_ready")),
        "decision_support": {
            "verdict": verdict,
            "interpretation": (
                "Conditioned error exceeds both paired controls for every seed. "
                "Review Gate B before implementing a method."
                if verdict == "supports_gate_a_followup"
                else "The paired overall metric does not consistently show a sharing cost."
                if verdict == "does_not_support_sharing_cost"
                else "The paired overall metric is mixed or lacks complete comparison rows."
            ),
            "metric_direction": "positive conditioned-minus-control means worse conditioned validation error",
            "caveat": "This is train/validation evidence only; it is not a final-test result.",
        },
        "comparisons": comparisons,
        "resource_comparisons": [
            _resource_comparison(summary, comparator) for comparator in _REVIEW_CONTROLS
        ],
    }


def _markdown(review: dict[str, Any]) -> str:
    decision = review["decision_support"]
    lines = [
        "# Gate A train/validation evidence review",
        "",
        f"- Final-ready artifacts: `{review['final_ready']}`",
        "- Test access: `forbidden`",
        f"- Decision support: `{decision['verdict']}`",
        "",
        decision["interpretation"],
        "",
        decision["metric_direction"],
        "",
        "## Paired overall comparisons",
        "",
        "| Comparison | Seeds | Mean difference | 95% interval | Positive fraction |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in review["comparisons"]:
        if item["metric"] != "best_checkpoint_value":
            continue
        interval = item.get("ci95")
        interval_text = (
            "unavailable"
            if interval is None
            else f"[{interval[0]:.6g}, {interval[1]:.6g}]"
        )
        lines.append(
            f"| conditioned − {item['comparator']} | {item['n']} | "
            f"{item['mean']:.6g} | {interval_text} | "
            f"{item['positive_fraction']:.3g} |"
        )
    lines.extend(
        [
            "",
            "## Resource totals",
            "",
            "Resource totals are summed over completed runs; peak RSS is the maximum observed run peak.",
            "",
        ]
    )
    for item in review["resource_comparisons"]:
        lines.append(
            f"- Conditioned versus `{item['comparator']}`: `{item['conditioned_minus_comparison']}`"
        )
    lines.extend(["", decision["caveat"], ""])
    return "\n".join(lines)


def review_suite(
    runs_file: str | Path = DEFAULT_RUNS_FILE,
    *,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    runs_path = Path(runs_file)
    if not runs_path.is_absolute():
        runs_path = ROOT / runs_path
    validation = validate_suite(runs_path)
    if not validation["final_ready"]:
        raise RuntimeError("Gate A artifacts are not final-ready; review is blocked")
    json_path = (
        Path(output_json)
        if output_json is not None
        else runs_path.parent / "gate_a_review.json"
    )
    if not json_path.is_absolute():
        json_path = ROOT / json_path
    summary_path = runs_path.parent / "gate_a_summary.json"
    summary = summarize_suite(runs_path, output_json=summary_path)
    review = build_review(summary, validation)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(review, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    json_path.with_suffix(".md").write_text(_markdown(review), encoding="utf-8")
    return review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS_FILE)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    review = review_suite(args.runs_file, output_json=args.output_json)
    print(
        f"[gate-a-review] verdict={review['decision_support']['verdict']} "
        f"output={args.output_json or Path(args.runs_file).parent / 'gate_a_review.json'}"
    )


if __name__ == "__main__":
    main()
