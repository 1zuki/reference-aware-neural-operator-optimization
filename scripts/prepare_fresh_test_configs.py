#!/usr/bin/env python
"""Materialize frozen fresh-test configs without generating test data."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.fresh_test_reservation import (
    load_fresh_test_reservation,
    validate_fresh_test_reservation,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return value


def _set_dotted(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    current: dict[str, Any] = mapping
    for part in parts[:-1]:
        child = current.setdefault(part, {})
        if not isinstance(child, dict):
            raise TypeError(f"Cannot descend through non-mapping key {part!r}")
        current = child
    current[parts[-1]] = value


def _resolve_override(value: Any, parent_root: Path, storage_root: Path | None) -> Any:
    if isinstance(value, str) and ("/" in value or value.startswith(".")):
        if storage_root is not None and value.startswith("data/"):
            return str(storage_root / value)
        return str(parent_root / value)
    return value


def _apply_overrides(
    config: dict[str, Any],
    overrides: dict[str, Any],
    parent_root: Path,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    resolved = copy.deepcopy(config)
    for key, value in overrides.items():
        _set_dotted(resolved, key, _resolve_override(value, parent_root, storage_root))
    return resolved


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reservation",
        type=Path,
        default=ROOT / "configs/benchmark/fresh_final_test_reservation.yaml",
    )
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=None,
        help="relocate reservation paths under data/ to this target root",
    )
    args = parser.parse_args()

    reservation_path = args.reservation.resolve()
    parent_root = args.parent_root.resolve()
    storage_root = args.storage_root.resolve() if args.storage_root else None
    report = validate_fresh_test_reservation(reservation_path, parent_root)
    reservation = load_fresh_test_reservation(reservation_path)
    source = reservation["source"]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    generation_path = parent_root / str(source["generation_config"])
    preprocess_path = parent_root / str(source["preprocess_config"])
    generation = _apply_overrides(
        _load_yaml(generation_path),
        dict(source.get("generation_overrides", {})),
        parent_root,
        storage_root,
    )
    preprocess = _apply_overrides(
        _load_yaml(preprocess_path),
        dict(source.get("preprocess_overrides", {})),
        parent_root,
        storage_root,
    )
    generation_output = output_dir / "dataset_test_resolved.yaml"
    preprocess_output = output_dir / "preprocess_test_resolved.yaml"
    _write_yaml(generation_output, generation)
    _write_yaml(preprocess_output, preprocess)

    manifest = {
        "schema_version": "reference-aware.fresh-test-resolved-configs.v1",
        "reservation": str(reservation_path),
        "reservation_sha256": hashlib.sha256(reservation_path.read_bytes()).hexdigest(),
        "parent_root": str(parent_root),
        "storage_root": str(storage_root) if storage_root else None,
        "parent_commit": report.parent_commit,
        "candidate_seed": report.candidate_seed,
        "scenario_count": report.scenario_count,
        "generation_config": str(generation_output),
        "preprocess_config": str(preprocess_output),
        "data_generation_started": False,
    }
    (output_dir / "resolution_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[fresh-test] resolved configs written to {output_dir}")
    print(
        "[fresh-test] generation command: "
        f"python scripts/make_dataset.py --config {generation_output} --continue"
    )
    print(
        "[fresh-test] preprocessing command: "
        f"python src/data_gen/preprocess.py --config {preprocess_output}"
    )
    print("[fresh-test] data generation started: false")


if __name__ == "__main__":
    main()
