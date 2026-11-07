#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_reference_dataset
from src.training.runner import run_training
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.seed import seed_everything

DEFAULT_RUNS_FILE = ROOT / "configs/generated/gate_a_parent_trainval/runs.tsv"
EXPECTED_REFERENCES = ("hydrostatic", "muscl_hr", "boussinesq")


@dataclass(frozen=True)
class GateARun:
    label: str
    config_path: str
    output_dir: str
    seed: int


def _repo_path(raw_path: str, root: Path, name: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be a repository-relative path: {raw_path!r}")
    resolved = (root / path).resolve()
    if resolved == root.resolve() or root.resolve() not in resolved.parents:
        raise ValueError(f"{name} must stay within the repository: {raw_path!r}")
    return resolved


def _split_path(raw_path: Any, expected_split: str, name: str) -> str:
    value = str(raw_path).strip()
    path = Path(value)
    parts = path.parts
    if (
        not value
        or path.is_absolute()
        or path.name != expected_split
        or ".." in parts
        or any(part.casefold() == "test" for part in parts)
    ):
        raise ValueError(
            f"{name} must point to the {expected_split!r} split only, got {value!r}"
        )
    return value


def load_runs(runs_file: str | Path, *, root: Path = ROOT) -> tuple[GateARun, ...]:
    path = Path(runs_file)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Gate A run list: {path}. Run scripts/prepare_gate_a_suite.py first."
        )
    runs: list[GateARun] = []
    labels: set[str] = set()
    outputs: set[str] = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 4:
            raise ValueError(f"Malformed Gate A run list line {line_number}: {line!r}")
        label, config_path, output_dir, seed_text = fields
        if not label or label in labels:
            raise ValueError(f"Duplicate or empty Gate A label at line {line_number}")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError(f"Invalid Gate A seed at line {line_number}") from exc
        _repo_path(config_path, root, "config_path")
        _repo_path(output_dir, root, "output_dir")
        if output_dir in outputs:
            raise ValueError(f"Duplicate Gate A output directory: {output_dir}")
        labels.add(label)
        outputs.add(output_dir)
        runs.append(
            GateARun(
                label=label,
                config_path=config_path,
                output_dir=output_dir,
                seed=seed,
            )
        )
    if not runs:
        raise ValueError(f"Gate A run list is empty: {path}")
    return tuple(runs)


def validate_run(
    run: GateARun,
    *,
    root: Path = ROOT,
    check_data: bool = True,
    allow_existing_output: bool = False,
) -> dict[str, Any]:
    config_path = _repo_path(run.config_path, root, "config_path")
    output_path = _repo_path(run.output_dir, root, "output_dir")
    config = load_config(config_path)
    if int(config.get("seed", -1)) != run.seed:
        raise ValueError(f"{run.label} seed does not match its run list entry")
    if str(config.get("output_dir", "")) != run.output_dir:
        raise ValueError(f"{run.label} output_dir does not match its run list entry")

    suite = config.get("gate_a_suite")
    if not isinstance(suite, dict) or suite.get("test_access") != "forbidden":
        raise ValueError(f"{run.label} is missing the train/validation-only guard")
    data = config.get("data")
    if not isinstance(data, dict):
        raise TypeError(f"{run.label}.data must be a mapping")
    if any("test" in str(key).casefold() for key in data):
        raise ValueError(f"{run.label} data contract contains a test field")
    train_path = _split_path(data.get("train_path"), "train", f"{run.label}.train_path")
    val_path = _split_path(data.get("val_path"), "val", f"{run.label}.val_path")
    if train_path == val_path:
        raise ValueError(f"{run.label} train and validation paths must differ")
    if "test" in run.output_dir.casefold().split("/"):
        raise ValueError(f"{run.label} output path contains a test component")
    if (
        not allow_existing_output
        and output_path.exists()
        and any(output_path.iterdir())
    ):
        raise FileExistsError(
            f"Refusing to overwrite a non-empty Gate A output directory: {output_path}"
        )

    if check_data:
        datasets = {}
        for split, raw_path in (("train", train_path), ("val", val_path)):
            data_path = Path(raw_path)
            if not data_path.is_absolute():
                data_path = root / data_path
            if not data_path.is_dir() and not data_path.is_file():
                raise FileNotFoundError(data_path)
            dataset = load_reference_dataset(data_path)
            contract = getattr(dataset, "contract", None)
            observed_split = getattr(contract, "split", None)
            if observed_split is not None and observed_split != split:
                raise ValueError(
                    f"{run.label} {split} path resolves to split {observed_split!r}"
                )
            if tuple(dataset.reference_names) != EXPECTED_REFERENCES:
                raise ValueError(
                    f"{run.label} {split} reference roster mismatch: "
                    f"{dataset.reference_names!r}"
                )
            datasets[split] = {
                "path": str(data_path),
                "samples": len(dataset),
                "references": list(dataset.reference_names),
            }
    else:
        datasets = {
            "train": {"path": train_path},
            "val": {"path": val_path},
        }
    return {
        "run": asdict(run),
        "config": config,
        "config_path": str(config_path),
        "output_path": str(output_path),
        "datasets": datasets,
    }


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_execution_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def execute_suite(
    runs: tuple[GateARun, ...],
    *,
    root: Path = ROOT,
    device_override: str | None = None,
    execution_log: str | Path,
    continue_on_error: bool = False,
    resume: bool = False,
    num_workers: int | None = None,
) -> tuple[dict[str, Any], ...]:
    log_path = Path(execution_log)
    if not log_path.is_absolute():
        log_path = root / log_path
    records: list[dict[str, Any]] = []
    for run in runs:
        checked = validate_run(
            run,
            root=root,
            check_data=True,
            allow_existing_output=resume,
        )
        config = deepcopy(checked["config"])
        if num_workers is not None:
            config.setdefault("data", {})["num_workers"] = int(num_workers)
        resume_path = None
        if resume:
            resume_path = Path(checked["output_path"]) / "checkpoints/last.pt"
            if not resume_path.is_file():
                raise FileNotFoundError(
                    f"Cannot resume {run.label}; missing checkpoint {resume_path}"
                )
        started = _timestamp()
        record: dict[str, Any] = {
            "kind": "gate_a_execution",
            "label": run.label,
            "seed": run.seed,
            "config_path": run.config_path,
            "output_dir": run.output_dir,
            "started_at": started,
            "status": "started",
            "resumed": resume,
        }
        if resume_path is not None:
            record["resume_checkpoint"] = str(resume_path)
        _append_execution_record(log_path, record)
        try:
            seed_everything(run.seed)
            device = resolve_device(
                str(device_override or config.get("device", "auto"))
            )
            run_training(config, device, resume_path=resume_path)
        except KeyboardInterrupt:
            record.update(
                {
                    "finished_at": _timestamp(),
                    "status": "interrupted",
                    "error_type": "KeyboardInterrupt",
                }
            )
            _append_execution_record(log_path, record)
            records.append(record)
            raise
        except Exception as exc:
            record.update(
                {
                    "finished_at": _timestamp(),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            _append_execution_record(log_path, record)
            records.append(record)
            if not continue_on_error:
                raise
        else:
            record.update({"finished_at": _timestamp(), "status": "completed"})
            _append_execution_record(log_path, record)
            records.append(record)
    return tuple(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate or execute the train/validation-only Gate A suite"
    )
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS_FILE)
    parser.add_argument(
        "--run",
        dest="labels",
        action="append",
        help="Select one label; repeat for multiple labels (default: all)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override only the data-loader worker count; scientific settings stay fixed",
    )
    parser.add_argument(
        "--skip-data-check",
        action="store_true",
        help="Validate config guards without opening external train/validation metadata",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run selected training jobs; default is review-only",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume selected runs from checkpoints/last.pt instead of requiring empty outputs",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    os.chdir(ROOT)
    runs = load_runs(args.runs_file)
    selected = (
        tuple(run for run in runs if run.label in set(args.labels))
        if args.labels
        else runs
    )
    if args.labels and len(selected) != len(set(args.labels)):
        requested = set(args.labels or ())
        observed = {run.label for run in selected}
        missing = sorted(requested - observed)
        raise ValueError(f"Unknown Gate A run label(s): {', '.join(missing)}")

    suite_dir = Path(args.runs_file)
    if not suite_dir.is_absolute():
        suite_dir = ROOT / suite_dir
    suite_dir = suite_dir.parent
    execution_log = suite_dir / "execution.jsonl"
    print(
        f"[gate-a] reviewing {len(selected)} train/validation-only runs; "
        f"test access is forbidden"
    )
    for run in selected:
        checked = validate_run(
            run,
            check_data=not args.skip_data_check,
            allow_existing_output=args.resume,
        )
        datasets = checked["datasets"]
        print(
            f"[gate-a] ready {run.label} seed={run.seed} "
            f"train={datasets['train'].get('samples', '?')} "
            f"val={datasets['val'].get('samples', '?')} "
            f"output={run.output_dir}"
        )
    if not args.execute:
        print("[gate-a] review-only; no training started")
        return
    results = execute_suite(
        selected,
        device_override=args.device,
        execution_log=execution_log,
        continue_on_error=args.continue_on_error,
        resume=args.resume,
        num_workers=args.num_workers,
    )
    completed = sum(result["status"] == "completed" for result in results)
    failed = sum(result["status"] == "failed" for result in results)
    print(f"[gate-a] completed={completed} failed={failed} log={execution_log}")


if __name__ == "__main__":
    main()
