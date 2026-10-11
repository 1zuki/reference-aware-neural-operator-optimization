from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.vendor.tsunami_surrogate.utils.hashing import sha256_file

FRESH_TEST_RESERVATION_SCHEMA_ID = "reference-aware.fresh-final-test-reservation.v1"


@dataclass(frozen=True)
class FreshTestReservationReport:
    reservation_path: Path
    parent_root: Path
    parent_commit: str
    candidate_seed: int
    scenario_count: int
    status: str
    existing_test_roots_absent: bool


def load_fresh_test_reservation(path: str | Path) -> dict[str, Any]:
    reservation_path = Path(path)
    with reservation_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected YAML mapping in {reservation_path}")
    if payload.get("schema_version") != FRESH_TEST_RESERVATION_SCHEMA_ID:
        raise ValueError(
            f"Unsupported fresh-test reservation schema in {reservation_path}: "
            f"{payload.get('schema_version')!r}"
        )
    if payload.get("status") != "reserved_not_generated":
        raise ValueError("Fresh-test reservation must remain reserved_not_generated")
    for key in ("source", "outputs", "generation_gate"):
        if not isinstance(payload.get(key), dict):
            raise TypeError(f"Fresh-test reservation field {key!r} must be a mapping")
    return payload


def validate_fresh_test_reservation(
    reservation_path: str | Path,
    parent_root: str | Path,
    *,
    expected_parent_commit: bool = True,
) -> FreshTestReservationReport:
    reservation_path = Path(reservation_path)
    parent_root = Path(parent_root)
    reservation = load_fresh_test_reservation(reservation_path)
    if not parent_root.is_dir():
        raise FileNotFoundError(parent_root)
    source = reservation["source"]
    outputs = reservation["outputs"]
    observed_commit = _git_head(parent_root)
    required_commit = str(source.get("parent_commit", "")).strip()
    if expected_parent_commit and not _commit_is_ancestor(
        parent_root, required_commit, observed_commit or ""
    ):
        raise ValueError(
            "Parent commit is not the frozen commit or its descendant: "
            f"expected={required_commit}, observed={observed_commit}"
        )
    if observed_commit is None:
        raise ValueError(f"Cannot verify parent commit for {parent_root}")

    config_keys = (
        ("generation_config", "generation_config_sha256"),
        ("preprocess_config", "preprocess_config_sha256"),
        (
            "pooled_anonymous_preprocess_config",
            "pooled_anonymous_preprocess_config_sha256",
        ),
        (
            "pooled_conditioned_preprocess_config",
            "pooled_conditioned_preprocess_config_sha256",
        ),
        ("evaluation_protocol", "evaluation_protocol_sha256"),
    )
    for path_key, hash_key in config_keys:
        config_path = parent_root / str(source[path_key])
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        observed_hash = sha256_file(config_path)
        expected_hash = str(source[hash_key])
        if observed_hash != expected_hash:
            raise RuntimeError(
                f"Parent test protocol config hash mismatch: {config_path} "
                f"expected={expected_hash}, observed={observed_hash}"
            )

    generation_config = _yaml_mapping(parent_root / str(source["generation_config"]))
    dataset_config = _mapping(generation_config, "dataset")
    expected_scenarios = int(source["num_scenarios"])
    if int(dataset_config.get("num_samples", -1)) != expected_scenarios:
        raise ValueError(
            "Fresh-test scenario count does not match the parent template: "
            f"expected={expected_scenarios}, observed={dataset_config.get('num_samples')}"
        )
    candidate_seed = int(source["candidate_seed"])
    template_seed = int(dataset_config.get("seed", -1))
    if candidate_seed == template_seed:
        raise ValueError(
            "Fresh-test candidate seed must differ from the parent template seed"
        )
    generation_overrides = _mapping(source, "generation_overrides")
    raw_root = Path(str(outputs["raw_root"]))
    expected_generation_overrides = {
        "dataset.seed": candidate_seed,
        "dataset.bathymetry_dir": raw_root / "bathymetry",
        "dataset.source_dir": raw_root / "sources",
        "dataset.output_dir": raw_root / "raw",
        "dataset.manifest_path": raw_root / "synthetic/scenario_manifest.jsonl",
        "paired_inputs.inventory_path": raw_root
        / "synthetic/native_input_inventory.jsonl",
    }
    for key, expected in expected_generation_overrides.items():
        observed = generation_overrides.get(key)
        if key == "dataset.seed":
            if int(observed) != int(expected):
                raise ValueError(
                    f"Fresh-test generation override mismatch for {key}: "
                    f"expected={expected}, observed={observed}"
                )
        elif Path(str(observed)) != expected:
            raise ValueError(
                f"Fresh-test generation override mismatch for {key}: "
                f"expected={expected}, observed={observed}"
            )

    _validate_isolated_output_roots(outputs)
    forbidden_paths = (
        parent_root / str(outputs["forbidden_existing_test_root"]),
        parent_root / str(outputs["forbidden_existing_processed_root"]),
    )
    if forbidden_paths[0].exists():
        raise ValueError(
            "Reserved final-test raw root already exists; refusing to treat it "
            f"as a fresh unopened pool: {forbidden_paths[0]}"
        )
    if not all(path.exists() for path in forbidden_paths[1:]):
        raise FileNotFoundError(forbidden_paths[1])

    return FreshTestReservationReport(
        reservation_path=reservation_path,
        parent_root=parent_root,
        parent_commit=observed_commit,
        candidate_seed=candidate_seed,
        scenario_count=expected_scenarios,
        status=str(reservation["status"]),
        existing_test_roots_absent=not forbidden_paths[0].exists(),
    )


def _validate_isolated_output_roots(outputs: dict[str, Any]) -> None:
    raw_root = Path(str(outputs["raw_root"]))
    processed_root = Path(str(outputs["processed_root"]))
    forbidden_raw = Path(str(outputs["forbidden_existing_test_root"]))
    forbidden_processed = Path(str(outputs["forbidden_existing_processed_root"]))
    if raw_root.is_absolute() or processed_root.is_absolute():
        raise ValueError("Fresh-test output roots must be relative to parent root")
    if raw_root == forbidden_raw or forbidden_raw in raw_root.parents:
        raise ValueError("Fresh-test raw output overlaps the existing test root")
    if (
        processed_root == forbidden_processed
        or forbidden_processed in processed_root.parents
    ):
        raise ValueError(
            "Fresh-test processed output overlaps the existing pooled test root"
        )


def _yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return payload


def _mapping(container: dict[str, Any], key: str) -> dict[str, Any]:
    value = container.get(key)
    if not isinstance(value, dict):
        raise TypeError(f"Fresh-test reservation field {key!r} must be a mapping")
    return value


def _git_head(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def _commit_is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor, descendant],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0
