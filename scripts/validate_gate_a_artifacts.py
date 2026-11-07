#!/usr/bin/env python
"""Validate train/validation-only Gate A output artifacts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_gate_a_suite import GateARun, load_runs, validate_run

DEFAULT_RUNS_FILE = ROOT / "configs/generated/gate_a_parent_trainval/runs.tsv"
_ALLOWED_RUN_STATUSES = {"running", "completed", "interrupted", "failed"}


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _issue(code: str, message: str, *, severity: str = "error") -> dict[str, str]:
    return {"code": code, "message": message, "severity": severity}


def _validate_history(
    path: Path,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, str]]]:
    try:
        history = _read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return None, [_issue("history_unreadable", f"{path}: {exc}")]
    if not isinstance(history, list) or any(
        not isinstance(row, dict) for row in history
    ):
        return None, [
            _issue("history_shape", "history.json must be a list of mappings")
        ]
    issues: list[dict[str, str]] = []
    epochs = [row.get("epoch") for row in history]
    expected = list(range(1, len(history) + 1))
    if epochs != expected:
        issues.append(
            _issue(
                "history_epochs",
                f"history epochs are not contiguous from 1: observed {epochs[:5]}...",
            )
        )
    for index, row in enumerate(history, start=1):
        val = row.get("val")
        train = row.get("train")
        if not isinstance(val, dict) or not isinstance(train, dict):
            issues.append(
                _issue("history_sections", f"epoch {index} lacks train/val mappings")
            )
            continue
        for name in ("loss", "rel_l2"):
            if name not in val or not _finite(val[name]):
                issues.append(
                    _issue("history_metric", f"epoch {index} has invalid val.{name}")
                )
        for name in ("wall_time_s",):
            if name in train and not _finite(train[name]):
                issues.append(
                    _issue("history_timing", f"epoch {index} has invalid train.{name}")
                )
    return history, issues


def _validate_diagnostics(path: Path) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [_issue("diagnostics_unreadable", f"{path}: {exc}")]
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append(
                _issue(
                    "diagnostics_json",
                    f"{path}:{line_number}: {exc.msg}",
                )
            )
            continue
        if not isinstance(payload, dict):
            issues.append(
                _issue("diagnostics_shape", f"{path}:{line_number} is not a mapping")
            )
    return issues


def validate_artifacts(run: GateARun, *, root: Path = ROOT) -> dict[str, Any]:
    """Return a stable artifact verdict without opening parent data."""

    result: dict[str, Any] = {
        "label": run.label,
        "control": run.label.rsplit("_seed_", 1)[0],
        "seed": run.seed,
        "output_dir": run.output_dir,
        "status": "missing",
        "valid": True,
        "final_ready": False,
        "issues": [],
        "warnings": [],
    }
    try:
        checked = validate_run(
            run, root=root, check_data=False, allow_existing_output=True
        )
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        result["status"] = "invalid"
        result["valid"] = False
        result["issues"] = [_issue("run_contract", str(exc))]
        return result

    output_path = Path(checked["output_path"])
    result["config_path"] = run.config_path
    if not output_path.is_dir() or not any(output_path.iterdir()):
        return result

    status_path = output_path / "run_status.json"
    history_path = output_path / "history.json"
    diagnostics_path = output_path / "diagnostics.jsonl"
    try:
        run_status = _read_json(status_path) if status_path.is_file() else {}
    except (OSError, json.JSONDecodeError) as exc:
        result["status"] = "invalid"
        result["valid"] = False
        result["issues"] = [_issue("run_status", str(exc))]
        return result
    if not isinstance(run_status, dict):
        result["status"] = "invalid"
        result["valid"] = False
        result["issues"] = [
            _issue("run_status_shape", "run_status.json must be a mapping")
        ]
        return result
    run_status_name = str(run_status.get("status", ""))
    if run_status_name not in _ALLOWED_RUN_STATUSES:
        result["status"] = "invalid"
        result["valid"] = False
        result["issues"] = [
            _issue("run_status_value", f"unknown run status {run_status_name!r}")
        ]
        return result

    history: list[dict[str, Any]] | None = None
    if history_path.is_file():
        history, history_issues = _validate_history(history_path)
        result["issues"].extend(history_issues)
    elif run_status_name == "running":
        result["warnings"].append(
            _issue(
                "history_pending", "running run has no history yet", severity="warning"
            )
        )
    else:
        result["issues"].append(_issue("history_missing", "history.json is missing"))

    if diagnostics_path.is_file():
        diagnostic_issues = _validate_diagnostics(diagnostics_path)
        if run_status_name == "running":
            result["warnings"].extend(
                {**issue, "severity": "warning"} for issue in diagnostic_issues
            )
        else:
            result["issues"].extend(diagnostic_issues)
    elif history:
        result["issues"].append(
            _issue("diagnostics_missing", "diagnostics.jsonl is missing")
        )

    if history:
        result["epochs_recorded"] = len(history)
        result["last_epoch"] = int(history[-1]["epoch"])
        result["history_mtime"] = history_path.stat().st_mtime
    if run_status_name == "completed":
        for checkpoint in (
            output_path / "best.pt",
            output_path / "checkpoints/last.pt",
        ):
            if not checkpoint.is_file():
                result["issues"].append(
                    _issue("checkpoint_missing", f"missing {checkpoint}")
                )
    if run_status_name == "running":
        result["status"] = "running"
    elif run_status_name == "completed" and not result["issues"]:
        result["status"] = "completed"
        result["final_ready"] = True
    else:
        result["status"] = "incomplete" if not result["issues"] else "invalid"
    result["valid"] = not result["issues"]
    return result


def validate_suite(
    runs_file: str | Path = DEFAULT_RUNS_FILE, *, root: Path = ROOT
) -> dict[str, Any]:
    runs = load_runs(runs_file, root=root)
    artifacts = [validate_artifacts(run, root=root) for run in runs]
    return {
        "suite_id": Path(runs_file).parent.name,
        "test_access": "forbidden",
        "run_count": len(artifacts),
        "valid": all(item["valid"] for item in artifacts),
        "final_ready": all(item["final_ready"] for item in artifacts),
        "artifacts": artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS_FILE)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Exit non-zero unless every listed run is a valid completed artifact",
    )
    args = parser.parse_args()
    report = validate_suite(args.runs_file)
    output_path = args.output_json
    if output_path is None:
        runs_path = (
            args.runs_file if args.runs_file.is_absolute() else ROOT / args.runs_file
        )
        output_path = runs_path.parent / "gate_a_validation.json"
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    counts = {
        status: sum(item["status"] == status for item in report["artifacts"])
        for status in ("completed", "running", "incomplete", "missing", "invalid")
    }
    print(
        "[gate-a-validation] "
        + " ".join(f"{key}={value}" for key, value in counts.items())
        + f" valid={report['valid']} final_ready={report['final_ready']} "
        + f"output={output_path}"
    )
    if not report["valid"] or (args.require_complete and not report["final_ready"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
