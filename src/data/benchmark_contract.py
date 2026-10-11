from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.vendor.tsunami_surrogate.utils.hashing import sha256_file

from .pooled_adapter import DEFAULT_SOLVERS, validate_pooled_root

BENCHMARK_CONTRACT_SCHEMA_ID = "reference-aware.benchmark-contract.v1"


@dataclass(frozen=True)
class BenchmarkValidationReport:
    contract_path: Path
    parent_root: Path
    parent_commit: str | None
    checked_modes: tuple[str, ...]
    checked_splits: tuple[str, ...]
    row_validation: bool


def load_benchmark_contract(path: str | Path) -> dict[str, Any]:
    contract_path = Path(path)
    with contract_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a YAML mapping in {contract_path}")
    if payload.get("schema_version") != BENCHMARK_CONTRACT_SCHEMA_ID:
        raise ValueError(
            f"Unsupported benchmark contract schema in {contract_path}: "
            f"{payload.get('schema_version')!r}"
        )
    _require_mapping(payload, "source")
    _require_mapping(payload, "references")
    _require_mapping(payload, "data")
    _require_mapping(payload, "lineage")
    _require_mapping(payload, "protocol")
    return payload


def validate_benchmark_contract(
    contract_path: str | Path,
    parent_root: str | Path,
    *,
    verify_rows: bool = False,
    expected_parent_commit: bool = True,
) -> BenchmarkValidationReport:
    contract_path = Path(contract_path)
    parent_root = Path(parent_root)
    contract = load_benchmark_contract(contract_path)
    if not parent_root.is_dir():
        raise FileNotFoundError(parent_root)

    source = _mapping(contract, "source")
    observed_commit = _git_head(parent_root)
    required_commit = str(source.get("parent_commit", "")).strip()
    if expected_parent_commit and required_commit:
        if observed_commit is None:
            raise ValueError(
                f"Cannot verify parent commit because {parent_root} is not a git checkout"
            )
        if not _commit_is_ancestor(parent_root, required_commit, observed_commit):
            raise ValueError(
                "Parent commit is not the frozen commit or its descendant: "
                f"expected={required_commit}, observed={observed_commit}"
            )

    _validate_configuration_hashes(parent_root, _mapping(contract, "protocol"))
    references = _mapping(contract, "references")
    solvers = tuple(str(value) for value in references.get("canonical_names", ()))
    if solvers != DEFAULT_SOLVERS:
        raise ValueError(
            f"Benchmark contract solver roster must be {DEFAULT_SOLVERS}, got {solvers}"
        )
    if tuple(str(value) for value in references.get("source_lineage_names", ())) != (
        "boussinesq",
        "hydrostatic",
        "muscl_hr",
    ):
        raise ValueError("Benchmark contract source lineage roster is not canonical")

    data = _mapping(contract, "data")
    modes = _mapping(data, "modes")
    lineage = _mapping(contract, "lineage")
    lineage_splits = _mapping(lineage, "splits")
    checked_modes: list[str] = []
    checked_splits: set[str] = set()
    for mode_name in modes:
        mode = _mapping(modes, str(mode_name))
        mode_root = parent_root / str(data["relative_root"]) / str(mode_name)
        _validate_normalization(
            mode_root, _mapping(mode, "normalization"), data, lineage
        )
        mode_splits = _mapping(mode, "splits")
        for split_name in mode_splits:
            split = _mapping(mode_splits, str(split_name))
            split_root = (
                parent_root / str(data["relative_root"]) / str(split["relative_path"])
            )
            _validate_split(
                split_root,
                split,
                mode,
                data,
                lineage,
                _mapping(lineage_splits, str(split_name)),
                references,
                verify_rows,
            )
            checked_splits.add(str(split_name))
        checked_modes.append(str(mode_name))

    if set(checked_modes) != {"anonymous", "conditioned"}:
        raise ValueError(
            f"Benchmark contract must cover anonymous and conditioned modes, got {checked_modes}"
        )
    return BenchmarkValidationReport(
        contract_path=contract_path,
        parent_root=parent_root,
        parent_commit=observed_commit,
        checked_modes=tuple(checked_modes),
        checked_splits=tuple(sorted(checked_splits)),
        row_validation=bool(verify_rows),
    )


def _validate_configuration_hashes(
    parent_root: Path, protocol: Mapping[str, Any]
) -> None:
    hashes = protocol.get("configuration_sha256", {})
    if not isinstance(hashes, Mapping) or not hashes:
        raise ValueError("Benchmark contract has no configuration hashes")
    for relative, expected in hashes.items():
        path = parent_root / str(relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = sha256_file(path)
        if observed != str(expected):
            raise RuntimeError(
                f"Benchmark configuration hash mismatch: {path} "
                f"expected={expected}, observed={observed}"
            )


def _validate_normalization(
    mode_root: Path,
    spec: Mapping[str, Any],
    data: Mapping[str, Any],
    lineage: Mapping[str, Any],
) -> None:
    relative_path = Path(str(spec["relative_path"]))
    expected_path = Path(mode_root.name) / "normalization_stats.json"
    path = mode_root / "normalization_stats.json"
    if relative_path != expected_path:
        raise ValueError(
            f"Normalization path mismatch: expected={expected_path}, observed={relative_path}"
        )
    if not path.is_file():
        raise FileNotFoundError(path)
    expected_hash = str(spec["sha256"])
    observed_hash = sha256_file(path)
    if observed_hash != expected_hash:
        raise RuntimeError(
            f"Benchmark normalization hash mismatch: {path} "
            f"expected={expected_hash}, observed={observed_hash}"
        )
    payload = _json_object(path)
    for key in ("schema_id", "method"):
        if payload.get(key) != spec[key]:
            raise ValueError(
                f"Normalization {key} mismatch in {path}: "
                f"expected={spec[key]!r}, observed={payload.get(key)!r}"
            )
    if payload.get("source", {}).get("mode") != spec["source_mode"]:
        raise ValueError(f"Normalization source mode mismatch in {path}")
    target = _mapping(data, "target_statistics")
    observed_target = _mapping(payload, "targets")
    for key in ("mean", "std", "min", "max"):
        if float(
            observed_target.get(
                "offset" if key == "mean" else "scale" if key == "std" else key
            )
        ) != float(target[key]):
            raise ValueError(
                f"Normalization target statistic mismatch for {key} in {path}"
            )
    source = _mapping(payload, "source")
    source_lineage = _mapping(source, "lineage")
    if source_lineage.get("contract_hash") != lineage["contract_hash"]:
        raise ValueError(f"Normalization lineage contract mismatch in {path}")
    if source_lineage.get("code_state_hash") != lineage["code_state_hash"]:
        raise ValueError(f"Normalization lineage code-state mismatch in {path}")


def _validate_split(
    split_root: Path,
    spec: Mapping[str, Any],
    mode: Mapping[str, Any],
    data: Mapping[str, Any],
    lineage: Mapping[str, Any],
    split_lineage: Mapping[str, Any],
    references: Mapping[str, Any],
    verify_rows: bool,
) -> None:
    manifest_path = split_root / "shards_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    expected_manifest_hash = str(spec["manifest_sha256"])
    observed_manifest_hash = sha256_file(manifest_path)
    if observed_manifest_hash != expected_manifest_hash:
        raise RuntimeError(
            f"Benchmark manifest hash mismatch: {manifest_path} "
            f"expected={expected_manifest_hash}, observed={observed_manifest_hash}"
        )
    manifest = _json_object(manifest_path)
    if manifest.get("schema_id") != data["schema_id"]:
        raise ValueError(f"Processed schema mismatch in {manifest_path}")
    if manifest.get("split") != split_root.name:
        raise ValueError(f"Split name mismatch in {manifest_path}")
    expected_counts = {
        "sharded": True,
        "num_samples": spec["num_samples"],
        "num_shards": spec["shard_count"],
        "shard_size": spec["shard_size"],
    }
    for key, expected in expected_counts.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"Manifest {key} mismatch in {manifest_path}: "
                f"expected={expected!r}, observed={manifest.get(key)!r}"
            )
    if tuple(manifest.get("input_order", ())) != tuple(mode["input_order"]):
        raise ValueError(f"Input order mismatch in {manifest_path}")
    for key in ("target_mode", "target_variable", "normalized_targets"):
        if manifest.get(key) != data[key]:
            raise ValueError(f"Manifest {key} mismatch in {manifest_path}")
    expected_shape = [int(value) for value in data["target_shape"]]
    for shard in manifest.get("shards", []):
        if list(shard.get("targets_shape", [])[1:]) != expected_shape:
            raise ValueError(f"Target shape mismatch in {manifest_path}")
        if list(shard.get("inputs_shape", []))[1:] != [
            int(mode["input_channels"]),
            *data["spatial_shape"],
        ]:
            raise ValueError(f"Input shape mismatch in {manifest_path}")
    provenance = _mapping(manifest, "provenance")
    preprocess = _mapping(provenance, "preprocess_config")
    if preprocess.get("sha256") != spec["preprocess_config_sha256"]:
        raise ValueError(f"Preprocess configuration hash mismatch in {manifest_path}")
    source_lineage = _mapping(provenance, "source_lineage")
    if source_lineage.get("status") != lineage["status"]:
        raise ValueError(f"Source lineage status mismatch in {manifest_path}")
    for key in (
        "contract_hash",
        "code_state_hash",
        "sample_count",
        "sample_identity_sha256",
        "solver_names",
        "resolved_config_hashes",
    ):
        expected = split_lineage.get(key, lineage.get(key))
        if source_lineage.get(key) != expected:
            raise ValueError(f"Source lineage {key} mismatch in {manifest_path}")
    if verify_rows:
        validate_pooled_root(
            split_root,
            expected_solvers=tuple(
                str(value) for value in references["canonical_names"]
            ),
            expected_input_channels=int(mode["input_channels"]),
        )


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


def _json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def _mapping(container: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = container.get(key)
    return _require_mapping_value(value, key)


def _require_mapping(container: Mapping[str, Any], key: str) -> None:
    _require_mapping_value(container.get(key), key)


def _require_mapping_value(value: Any, key: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Benchmark contract field {key!r} must be a mapping")
    return value
