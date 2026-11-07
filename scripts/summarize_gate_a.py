#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_gate_a_suite import GateARun, load_runs, validate_run
from scripts.validate_gate_a_artifacts import validate_artifacts

DEFAULT_RUNS_FILE = ROOT / "configs/generated/gate_a_parent_trainval/runs.tsv"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _metric(row: dict[str, Any], name: str) -> float | None:
    value = row.get("val", {}).get(name)
    return _finite_float(value)


def _best_epoch(
    history: list[dict[str, Any]], metric_name: str
) -> dict[str, Any] | None:
    candidates = [row for row in history if _metric(row, metric_name) is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row["val"][metric_name]))


def _sum_history(history: list[dict[str, Any]], section: str, key: str) -> float:
    return sum(_finite_float(row.get(section, {}).get(key)) or 0.0 for row in history)


def _max_history(history: list[dict[str, Any]], section: str, key: str) -> float | None:
    values = [
        value
        for row in history
        if (value := _finite_float(row.get(section, {}).get(key))) is not None
    ]
    return max(values) if values else None


_T_CRITICAL_95 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
    11: 2.228,
    12: 2.201,
}


def _describe(values: list[float]) -> dict[str, Any]:
    count = len(values)
    result: dict[str, Any] = {"n": count}
    if not values:
        return result
    mean = statistics.fmean(values)
    result["mean"] = mean
    result["std"] = statistics.stdev(values) if count > 1 else 0.0
    if count > 1:
        sem = result["std"] / math.sqrt(count)
        result["sem"] = sem
        margin = _T_CRITICAL_95.get(count, 1.96) * sem
        result["ci95"] = [mean - margin, mean + margin]
    else:
        result["sem"] = None
        result["ci95"] = None
    return result


def summarize_run(run: GateARun, *, root: Path = ROOT) -> dict[str, Any]:
    checked = validate_run(run, root=root, check_data=False, allow_existing_output=True)
    artifact = validate_artifacts(run, root=root)
    output_path = Path(checked["output_path"])
    result: dict[str, Any] = {
        "label": run.label,
        "control": run.label.rsplit("_seed_", 1)[0],
        "seed": run.seed,
        "config_path": run.config_path,
        "output_dir": run.output_dir,
        "status": artifact["status"],
        "artifact_valid": artifact["valid"],
        "artifact_issues": artifact["issues"],
        "artifact_warnings": artifact["warnings"],
        "epochs_recorded": 0,
    }
    if not output_path.is_dir() or not any(output_path.iterdir()):
        return result
    history_path = output_path / "history.json"
    diagnostics_path = output_path / "diagnostics.jsonl"
    if not history_path.is_file():
        return result
    history = _read_json(history_path)
    if not isinstance(history, list):
        raise TypeError(f"History must be a list: {history_path}")
    result["epochs_recorded"] = len(history)
    metric_name = str(
        checked["config"].get("train", {}).get("checkpoint_metric", "val_rel_l2")
    ).removeprefix("val_")
    best = _best_epoch(history, metric_name)
    if best is not None:
        result["best_epoch"] = int(best["epoch"])
        result["best_checkpoint_metric"] = metric_name
        result["best_checkpoint_value"] = float(best["val"][metric_name])
        result["best_val"] = {
            key: value
            for key, value in best.get("val", {}).items()
            if key.startswith("reference_") or key in {"loss", "rel_l2", "rmse", "mae"}
        }
    result["wall_time_s"] = {
        "train": _sum_history(history, "train", "wall_time_s"),
        "validation": _sum_history(history, "val", "wall_time_s"),
        "optimizer_diagnostics": _sum_history(
            history, "train", "optimizer_diagnostic_wall_time_s"
        ),
    }
    result["resource_peaks"] = {
        key: _max_history(history, "resources", key)
        for key in (
            "process_peak_rss_bytes",
            "cuda_peak_memory_allocated_bytes",
            "cuda_peak_memory_reserved_bytes",
        )
    }
    result["optimizer_diagnostic_count"] = sum(
        int(row.get("train", {}).get("optimizer_diagnostic_count", 0))
        for row in history
    )
    if diagnostics_path.is_file():
        result["diagnostic_rows"] = len(
            diagnostics_path.read_text(encoding="utf-8").splitlines()
        )
    result["resource_observations"] = {
        key: value
        for key, value in result["resource_peaks"].items()
        if value is not None
    }
    return result


def _aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    controls = sorted({str(result["control"]) for result in results})
    summaries: list[dict[str, Any]] = []
    for control in controls:
        group = [result for result in results if result["control"] == control]
        values = [
            float(result["best_checkpoint_value"])
            for result in group
            if result.get("status") == "completed"
            and result.get("best_checkpoint_value") is not None
        ]
        summary: dict[str, Any] = {
            "control": control,
            "run_count": len(group),
            "completed_count": sum(result["status"] == "completed" for result in group),
            "incomplete_count": sum(
                result["status"] == "incomplete" for result in group
            ),
            "missing_count": sum(result["status"] == "missing" for result in group),
            "running_count": sum(result["status"] == "running" for result in group),
            "invalid_count": sum(result["status"] == "invalid" for result in group),
            "seeds": sorted(result["seed"] for result in group),
            "completed_seeds": sorted(
                result["seed"] for result in group if result["status"] == "completed"
            ),
        }
        if values:
            summary["best_checkpoint_value"] = _describe(values)
            summary["best_checkpoint_value_mean"] = summary["best_checkpoint_value"][
                "mean"
            ]
            summary["best_checkpoint_value_std"] = summary["best_checkpoint_value"][
                "std"
            ]
        metric_values: dict[str, list[float]] = {}
        for result in group:
            if result.get("status") != "completed":
                continue
            for name, value in result.get("best_val", {}).items():
                number = _finite_float(value)
                if number is not None:
                    metric_values.setdefault(name, []).append(number)
        summary["metrics"] = {
            name: _describe(metric_values[name]) for name in sorted(metric_values)
        }
        completed = [result for result in group if result.get("status") == "completed"]
        summary["resource_totals"] = {
            "completed_train_wall_time_s": sum(
                result.get("wall_time_s", {}).get("train", 0.0) for result in completed
            ),
            "completed_validation_wall_time_s": sum(
                result.get("wall_time_s", {}).get("validation", 0.0)
                for result in completed
            ),
            "completed_optimizer_diagnostic_wall_time_s": sum(
                result.get("wall_time_s", {}).get("optimizer_diagnostics", 0.0)
                for result in completed
            ),
            "observed_peak_process_rss_bytes": max(
                (
                    result.get("resource_peaks", {}).get("process_peak_rss_bytes")
                    for result in group
                    if result.get("resource_peaks", {}).get("process_peak_rss_bytes")
                    is not None
                ),
                default=None,
            ),
        }
        summaries.append(summary)
    return summaries


def summarize_suite(
    runs_file: str | Path,
    *,
    root: Path = ROOT,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    runs = load_runs(runs_file, root=root)
    results = [summarize_run(run, root=root) for run in runs]
    summary = {
        "suite_id": Path(runs_file).parent.name,
        "test_access": "forbidden",
        "run_count": len(results),
        "runs": results,
        "controls": _aggregate(results),
        "validation": {
            "valid": all(result.get("artifact_valid", False) for result in results),
            "final_ready": all(
                result.get("status") == "completed" for result in results
            ),
            "statuses": {
                status: sum(result["status"] == status for result in results)
                for status in (
                    "completed",
                    "running",
                    "incomplete",
                    "missing",
                    "invalid",
                )
            },
        },
    }
    output_path = output_json
    if output_path is None:
        runs_path = Path(runs_file)
        if not runs_path.is_absolute():
            runs_path = root / runs_path
        output_path = runs_path.parent / "gate_a_summary.json"
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    tsv_path = output_path.with_suffix(".tsv")
    columns = (
        "label",
        "control",
        "seed",
        "status",
        "epochs_recorded",
        "best_epoch",
        "best_checkpoint_value",
        "wall_time_train_s",
        "wall_time_validation_s",
        "optimizer_diagnostic_count",
        "artifact_valid",
        "artifact_issue_count",
        "process_peak_rss_bytes",
    )
    with tsv_path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for result in results:
            wall_time = result.get("wall_time_s", {})
            row_values = {
                **result,
                "wall_time_train_s": wall_time.get("train", ""),
                "wall_time_validation_s": wall_time.get("validation", ""),
                "artifact_issue_count": len(result.get("artifact_issues", [])),
                "process_peak_rss_bytes": result.get("resource_peaks", {}).get(
                    "process_peak_rss_bytes", ""
                ),
            }
            handle.write(
                "\t".join(str(row_values.get(key, "")) for key in columns) + "\n"
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize train/validation-only Gate A outputs"
    )
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS_FILE)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    summary = summarize_suite(args.runs_file, output_json=args.output_json)
    counts = {
        status: sum(run["status"] == status for run in summary["runs"])
        for status in ("completed", "running", "incomplete", "missing", "invalid")
    }
    print(
        f"[gate-a-summary] runs={summary['run_count']} "
        f"completed={counts['completed']} incomplete={counts['incomplete']} "
        f"running={counts['running']} missing={counts['missing']} "
        f"invalid={counts['invalid']}"
    )


if __name__ == "__main__":
    main()
