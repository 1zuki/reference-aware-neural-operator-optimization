from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.reference_dataset import save_reference_dataset
from src.parent_surrogate.data.dataset import (
    PROCESSED_MANIFEST_SCHEMA_ID,
    LoadedArrays,
    ShardedTsunamiDataset,
    _canonical_solver_name,
)
from src.parent_surrogate.utils.hashing import sha256_file

DEFAULT_SOLVERS = ("hydrostatic", "muscl_hr", "boussinesq")
ADAPTER_SCHEMA_ID = "reference-aware.pooled-shard-adapter.v1"
FAST_CACHE_SCHEMA_ID = "reference-aware.pooled-shard-mmap-cache.v1"


@dataclass(frozen=True)
class PooledContract:
    root: Path
    split: str
    input_channels: int
    physical_input_channels: int
    target_shape: tuple[int, int, int]
    reference_names: tuple[str, ...]
    scenario_count: int
    source_manifest_sha256: str
    input_order: tuple[str, ...]
    input_mode: str
    row_indices: tuple[tuple[int, ...], ...] = ()


def _json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def _validate_processed_manifest(
    root: Path, *, verify_shards: bool = True
) -> dict[str, Any]:
    manifest_path = root / "shards_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = _json_object(manifest_path)
    if manifest.get("schema_id") != PROCESSED_MANIFEST_SCHEMA_ID:
        raise ValueError(
            f"Unsupported parent processed schema in {manifest_path}: "
            f"{manifest.get('schema_id')!r}"
        )
    if not bool(manifest.get("sharded")):
        raise ValueError(f"Expected a sharded parent dataset: {root}")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"Processed manifest has no shards: {manifest_path}")
    for shard in shards:
        if (
            not isinstance(shard, dict)
            or not shard.get("file")
            or not shard.get("sha256")
        ):
            raise ValueError(
                f"Every shard must provide file and sha256: {manifest_path}"
            )
        shard_path = root / str(shard["file"])
        if not shard_path.is_file():
            raise FileNotFoundError(shard_path)
        if verify_shards and sha256_file(shard_path) != str(shard["sha256"]):
            raise RuntimeError(f"Parent shard hash mismatch: {shard_path}")
    provenance = manifest.get("provenance")
    normalization = (
        provenance.get("normalization") if isinstance(provenance, dict) else None
    )
    if not isinstance(normalization, dict):
        raise TypeError(
            f"Processed manifest lacks normalization provenance: {manifest_path}"
        )
    normalization_path = root / str(
        normalization.get("path", "../normalization_stats.json")
    )
    expected_normalization_hash = str(normalization.get("sha256", ""))
    if not normalization_path.is_file() or not expected_normalization_hash:
        raise ValueError(f"Normalization artifact is incomplete: {normalization_path}")
    if sha256_file(normalization_path) != expected_normalization_hash:
        raise RuntimeError(f"Normalization hash mismatch: {normalization_path}")
    return manifest


def _write_npy_atomic(path: Path, values: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    os.replace(temporary, path)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _cache_manifest_matches(
    cache_manifest: dict[str, Any],
    source_root: Path,
    source_manifest: dict[str, Any],
    cache_root: Path,
) -> bool:
    if cache_manifest.get("schema_id") != FAST_CACHE_SCHEMA_ID:
        return False
    if cache_manifest.get("source_manifest_sha256") != sha256_file(
        source_root / "shards_manifest.json"
    ):
        return False
    cached_shards = cache_manifest.get("shards")
    source_shards = source_manifest.get("shards")
    if not isinstance(cached_shards, list) or not isinstance(source_shards, list):
        return False
    if len(cached_shards) != len(source_shards):
        return False
    for cached, source in zip(cached_shards, source_shards):
        if not isinstance(cached, dict) or cached.get("source_file") != source.get(
            "file"
        ):
            return False
        if cached.get("source_sha256") != source.get("sha256"):
            return False
        for key in ("x_file", "y_file", "metadata_file"):
            if (
                not isinstance(cached.get(key), str)
                or not (cache_root / cached[key]).is_file()
            ):
                return False
    return True


def _ensure_fast_cache(source_root: Path, cache_root: Path) -> None:
    source_manifest = _validate_processed_manifest(source_root, verify_shards=False)
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_root / "cache_manifest.json"
    if manifest_path.is_file():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if isinstance(cached, dict) and _cache_manifest_matches(
            cached, source_root, source_manifest, cache_root
        ):
            return

    source_manifest = _validate_processed_manifest(source_root, verify_shards=True)
    source_dataset = ShardedTsunamiDataset(source_root, cache_size=8)
    cached_shards: list[dict[str, Any]] = []
    for shard_index, source_shard in enumerate(source_manifest["shards"]):
        arrays = source_dataset._load_shard(shard_index)
        prefix = f"shard_{shard_index:06d}"
        x_file = f"{prefix}.x.npy"
        y_file = f"{prefix}.y.npy"
        metadata_file = f"{prefix}.metadata.json"
        _write_npy_atomic(cache_root / x_file, arrays.x)
        _write_npy_atomic(cache_root / y_file, arrays.y)
        metadata = {
            "sample_id": arrays.sample_id.tolist(),
            "source_id": arrays.source_id.tolist(),
            "source_type": arrays.source_type.tolist(),
            "bathymetry_type": arrays.bathymetry_type.tolist(),
            "source_strength": arrays.source_strength.tolist(),
            "scenario_id": arrays.scenario_id.tolist(),
            "solver_name": arrays.solver_name.tolist(),
        }
        _write_json_atomic(cache_root / metadata_file, metadata)
        cached_shards.append(
            {
                "source_file": source_shard["file"],
                "source_sha256": source_shard["sha256"],
                "x_file": x_file,
                "y_file": y_file,
                "metadata_file": metadata_file,
            }
        )
    _write_json_atomic(
        manifest_path,
        {
            "schema_id": FAST_CACHE_SCHEMA_ID,
            "source_manifest_sha256": sha256_file(source_root / "shards_manifest.json"),
            "shards": cached_shards,
        },
    )


class _FastShardedTsunamiDataset(ShardedTsunamiDataset):
    def __init__(self, source_root: Path, cache_root: Path, cache_size: int = 8):
        super().__init__(source_root, cache_size=cache_size)
        self._cache_root = cache_root
        self._fast_manifest = json.loads(
            (cache_root / "cache_manifest.json").read_text(encoding="utf-8")
        )

    def _load_shard(self, shard_idx: int) -> LoadedArrays:
        cached = self._cache.get(shard_idx)
        if cached is not None:
            self._cache.move_to_end(shard_idx)
            return cached
        shard = self._fast_manifest["shards"][shard_idx]
        x = np.load(
            self._cache_root / shard["x_file"], mmap_mode="r", allow_pickle=False
        )
        y = np.load(
            self._cache_root / shard["y_file"], mmap_mode="r", allow_pickle=False
        )
        metadata = json.loads(
            (self._cache_root / shard["metadata_file"]).read_text(encoding="utf-8")
        )
        arrays = LoadedArrays(
            x=x,
            y=y,
            sample_id=np.asarray(metadata["sample_id"], dtype=object),
            source_id=np.asarray(metadata["source_id"], dtype=object),
            source_type=np.asarray(metadata["source_type"], dtype=object),
            bathymetry_type=np.asarray(metadata["bathymetry_type"], dtype=object),
            source_strength=np.asarray(metadata["source_strength"], dtype=np.float32),
            scenario_id=np.asarray(metadata["scenario_id"], dtype=object),
            solver_name=np.asarray(metadata["solver_name"], dtype=object),
        )
        self._cache[shard_idx] = arrays
        self._cache.move_to_end(shard_idx)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return arrays

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if torch.is_tensor(idx):
            idx = int(idx.item())
        idx = int(idx)
        if idx < 0:
            idx += self.num_samples
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(idx)
        shard_idx = self.shard_index_for_sample(idx)
        shard_start = 0 if shard_idx == 0 else self.cumulative[shard_idx - 1]
        arrays = self._load_shard(shard_idx)
        local_idx = idx - shard_start
        return {
            "x": torch.from_numpy(np.array(arrays.x[local_idx], copy=True)),
            "y": torch.from_numpy(np.array(arrays.y[local_idx], copy=True)),
            "sample_id": str(arrays.sample_id[local_idx]),
            "source_id": str(arrays.source_id[local_idx]),
            "source_type": str(arrays.source_type[local_idx]),
            "bathymetry_type": str(arrays.bathymetry_type[local_idx]),
            "source_strength": float(arrays.source_strength[local_idx]),
            "scenario_id": str(arrays.scenario_id[local_idx]),
            "solver_name": str(arrays.solver_name[local_idx]),
        }


def validate_pooled_root(
    root: str | Path,
    *,
    expected_solvers: Iterable[str] = DEFAULT_SOLVERS,
    expected_input_channels: int | None = None,
    verify_input_identity: bool = False,
) -> PooledContract:
    root = Path(root)
    manifest = _validate_processed_manifest(root)
    solvers = tuple(_canonical_solver_name(value) for value in expected_solvers)
    if len(set(solvers)) != len(solvers) or not solvers:
        raise ValueError("expected_solvers must be non-empty and canonical-unique")
    shard_shape = manifest["shards"][0]
    inputs_shape = tuple(int(value) for value in shard_shape.get("inputs_shape", ()))
    targets_shape = tuple(int(value) for value in shard_shape.get("targets_shape", ()))
    if len(inputs_shape) != 4 or len(targets_shape) != 4:
        raise ValueError("Parent manifest must declare [N,C,H,W] and [N,T,H,W] shapes")
    if expected_input_channels is not None and inputs_shape[1] != int(
        expected_input_channels
    ):
        raise ValueError(
            f"Input channel mismatch: expected {expected_input_channels}, observed {inputs_shape[1]}"
        )
    input_order = tuple(str(value) for value in manifest.get("input_order", []))
    physical_order = ("bathymetry", "source", "initial_depth")
    accepted_orders = (physical_order, (*physical_order, "solver_id"))
    if input_order not in accepted_orders:
        raise ValueError(
            "Unsupported parent input_order: "
            f"expected one of {accepted_orders}, observed {input_order}"
        )
    if inputs_shape[1] != len(input_order):
        raise ValueError(
            f"Input-order/channel mismatch: order={input_order}, channels={inputs_shape[1]}"
        )
    input_mode = "conditioned" if "solver_id" in input_order else "anonymous"
    dataset = ShardedTsunamiDataset(root)
    observed_solvers: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    ids_by_solver: dict[str, set[str]] = defaultdict(set)
    row_indices_by_solver: dict[str, dict[str, int]] = defaultdict(dict)
    input_digests: dict[str, str] = {}
    provisional_contract = PooledContract(
        root=root,
        split=str(manifest.get("split", "")),
        input_channels=inputs_shape[1],
        physical_input_channels=len(physical_order),
        target_shape=targets_shape[1:],
        reference_names=solvers,
        scenario_count=0,
        source_manifest_sha256="",
        input_order=input_order,
        input_mode=input_mode,
    )
    for index in range(len(dataset)):
        item = dataset[index]
        scenario_id = str(item["scenario_id"]).strip()
        solver = _canonical_solver_name(item["solver_name"])
        if not scenario_id:
            raise ValueError(f"Empty scenario_id at pooled row {index}")
        if solver not in solvers:
            raise ValueError(f"Unexpected solver {solver!r} at pooled row {index}")
        if scenario_id in ids_by_solver[solver]:
            raise ValueError(
                f"Duplicate scenario/reference row: {scenario_id!r}/{solver!r}"
            )
        observed_solvers.add(solver)
        ids_by_solver[solver].add(scenario_id)
        row_indices_by_solver[solver][scenario_id] = index
        if verify_input_identity:
            physical = _physical_input(item["x"].numpy(), solver, provisional_contract)
            digest = hashlib.sha256(
                np.ascontiguousarray(physical).tobytes()
            ).hexdigest()
            previous = input_digests.setdefault(scenario_id, digest)
            if digest != previous:
                raise ValueError(f"Input identity mismatch for scenario={scenario_id}")
        counts[solver] += 1
    if observed_solvers != set(solvers):
        raise ValueError(
            f"Solver roster mismatch: expected {solvers}, observed {sorted(observed_solvers)}"
        )
    if len(set(counts.values())) != 1:
        raise ValueError(f"Pooled solver counts are not equal: {dict(counts)}")
    reference_ids = ids_by_solver[solvers[0]]
    for solver in solvers[1:]:
        if ids_by_solver[solver] != reference_ids:
            raise ValueError(
                f"Scenario roster mismatch for {solver}: "
                f"missing={sorted(reference_ids - ids_by_solver[solver])} "
                f"extra={sorted(ids_by_solver[solver] - reference_ids)}"
            )
    provenance = manifest.get("provenance", {})
    lineage = (
        provenance.get("source_lineage", {}) if isinstance(provenance, dict) else {}
    )
    contract_hash = (
        str(lineage.get("contract_hash", "")) if isinstance(lineage, dict) else ""
    )
    return PooledContract(
        root=root,
        split=str(manifest.get("split", "")),
        input_channels=inputs_shape[1],
        physical_input_channels=len(physical_order),
        target_shape=targets_shape[1:],
        reference_names=solvers,
        scenario_count=counts[solvers[0]],
        source_manifest_sha256=contract_hash,
        input_order=input_order,
        input_mode=input_mode,
        row_indices=tuple(
            tuple(row_indices_by_solver[solver][scenario_id] for solver in solvers)
            for scenario_id in sorted(reference_ids)
        ),
    )


class PooledReferenceDataset(Dataset):
    """Read matched references directly from an external pooled shard root."""

    def __init__(
        self,
        root: str | Path,
        *,
        expected_solvers: Iterable[str] = DEFAULT_SOLVERS,
        expected_input_channels: int | None = None,
        cache_size: int = 8,
        fast_cache_dir: str | Path | None = None,
    ):
        root = Path(root)
        manifest = _validate_processed_manifest(root, verify_shards=False)
        solvers = tuple(_canonical_solver_name(value) for value in expected_solvers)
        if len(set(solvers)) != len(solvers) or not solvers:
            raise ValueError("expected_solvers must be non-empty and canonical-unique")
        split = str(manifest.get("split", ""))
        if split not in {"train", "val", "test"}:
            raise ValueError(
                f"PooledReferenceDataset only permits train/val/test, got {split!r}"
            )
        if not bool(manifest.get("sharded")):
            raise ValueError(f"Expected a sharded parent dataset: {root}")
        shards = manifest.get("shards")
        if not isinstance(shards, list) or not shards:
            raise ValueError(f"Processed manifest has no shards: {root}")
        input_order = tuple(str(value) for value in manifest.get("input_order", ()))
        physical_order = ("bathymetry", "source", "initial_depth")
        accepted_orders = (physical_order, (*physical_order, "solver_id"))
        if input_order not in accepted_orders:
            raise ValueError(f"Unsupported parent input_order: {input_order}")
        input_channels = len(input_order)
        if expected_input_channels is not None and input_channels != int(
            expected_input_channels
        ):
            raise ValueError(
                f"Input channel mismatch: expected {expected_input_channels}, "
                f"observed {input_channels}"
            )
        for shard in shards:
            if (
                not isinstance(shard, dict)
                or not shard.get("file")
                or not shard.get("sha256")
            ):
                raise ValueError(f"Every shard must provide file and sha256: {root}")
        provenance = manifest["provenance"]

        self.contract = PooledContract(
            root=root,
            split=split,
            input_channels=input_channels,
            physical_input_channels=len(physical_order),
            target_shape=tuple(int(value) for value in shards[0]["targets_shape"][1:]),
            reference_names=solvers,
            scenario_count=0,
            source_manifest_sha256=str(
                provenance.get("source_lineage", {}).get("contract_hash", "")
                if isinstance(provenance.get("source_lineage", {}), dict)
                else ""
            ),
            input_order=input_order,
            input_mode="conditioned" if "solver_id" in input_order else "anonymous",
        )
        if fast_cache_dir is None:
            self._dataset = ShardedTsunamiDataset(root, cache_size=cache_size)
        else:
            cache_root = Path(fast_cache_dir)
            _ensure_fast_cache(root, cache_root)
            self._dataset = _FastShardedTsunamiDataset(
                root, cache_root, cache_size=cache_size
            )
        self._index_rows(manifest)
        self.contract = replace(
            self.contract,
            scenario_count=len(self._scenario_ids),
            row_indices=tuple(
                tuple(indices[scenario_id] for indices in self._rows_by_solver)
                for scenario_id in self._scenario_ids
            ),
        )
        self._row_indices = self.contract.row_indices
        self.reference_names = self.contract.reference_names
        self.scenario_ids = self._scenario_ids
        self.metadata = {
            "kind": ADAPTER_SCHEMA_ID,
            "source_root": str(self.contract.root),
            "source_split": self.contract.split,
            "source_input_mode": self.contract.input_mode,
        }

    @property
    def num_references(self) -> int:
        return len(self.reference_names)

    @property
    def input_channels(self) -> int:
        return self.contract.physical_input_channels

    @property
    def output_channels(self) -> int:
        return self.contract.target_shape[0]

    def __len__(self) -> int:
        return len(self._row_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        rows = tuple(self._dataset[row_index] for row_index in self._row_indices[index])
        physical_inputs = [
            _physical_input(row["x"].numpy(), solver, self.contract)
            for row, solver in zip(rows, self.reference_names)
        ]
        inputs = physical_inputs[0]
        if any(
            not np.allclose(candidate, inputs, atol=1e-6, rtol=0.0)
            for candidate in physical_inputs[1:]
        ):
            raise ValueError(
                f"Input identity mismatch for scenario={self.scenario_ids[index]}"
            )
        targets = torch.stack(tuple(row["y"] for row in rows), dim=0)
        return {
            "x": torch.from_numpy(inputs),
            "y": targets,
            "scenario_id": self.scenario_ids[index],
        }

    def _index_rows(self, manifest: dict[str, Any]) -> tuple[tuple[int, ...], ...]:
        row_indices: dict[str, dict[str, int]] = {
            solver: {} for solver in self.contract.reference_names
        }
        offset = 0
        for shard in manifest["shards"]:
            shard_path = self.contract.root / str(shard["file"])
            with np.load(shard_path, allow_pickle=True) as payload:
                if "scenario_id" not in payload or "solver_name" not in payload:
                    raise KeyError(f"Shard metadata is incomplete: {shard_path}")
                scenario_ids = np.asarray(payload["scenario_id"]).reshape(-1)
                solver_names = np.asarray(payload["solver_name"]).reshape(-1)
            expected_count = int(shard.get("num_samples", -1))
            if (
                len(scenario_ids) != expected_count
                or len(solver_names) != expected_count
            ):
                raise ValueError(f"Shard metadata row count mismatch: {shard_path}")
            for row_offset, (scenario_value, solver_value) in enumerate(
                zip(scenario_ids, solver_names)
            ):
                scenario_id = str(scenario_value).strip()
                solver = _canonical_solver_name(str(solver_value))
                if not scenario_id:
                    raise ValueError(f"Empty scenario_id in {shard_path}")
                if solver not in row_indices:
                    raise ValueError(f"Unexpected solver {solver!r} in {shard_path}")
                if scenario_id in row_indices[solver]:
                    raise ValueError(
                        f"Duplicate scenario/reference row: {scenario_id!r}/{solver!r}"
                    )
                row_indices[solver][scenario_id] = offset + row_offset
            offset += expected_count

        solver_counts = {solver: len(values) for solver, values in row_indices.items()}
        if len(set(solver_counts.values())) != 1:
            raise ValueError(f"Pooled solver counts are not equal: {solver_counts}")
        first_solver = self.contract.reference_names[0]
        reference_ids = set(row_indices[first_solver])
        for solver, indices in row_indices.items():
            if set(indices) != reference_ids:
                raise ValueError(f"Scenario roster mismatch for solver {solver}")
        self._rows_by_solver = tuple(
            row_indices[solver] for solver in self.contract.reference_names
        )
        self._scenario_ids = tuple(sorted(reference_ids))
        return tuple(
            tuple(indices[scenario_id] for indices in self._rows_by_solver)
            for scenario_id in self._scenario_ids
        )


class PooledReferenceRowDataset(Dataset):
    """Expose pooled solver rows for parent-compatible independent batching."""

    def __init__(
        self,
        root: str | Path,
        *,
        expected_solvers: Iterable[str] = DEFAULT_SOLVERS,
        fast_cache_dir: str | Path | None = None,
    ):
        matched = PooledReferenceDataset(
            root,
            expected_solvers=expected_solvers,
            fast_cache_dir=fast_cache_dir,
        )
        self._dataset = matched._dataset
        self._contract = matched.contract
        self.reference_names = matched.reference_names
        self.scenario_ids = matched.scenario_ids
        self.metadata = dict(matched.metadata)
        self._reference_by_solver = {
            solver: index for index, solver in enumerate(self.reference_names)
        }
        self._solver_by_index = self._load_solver_index()
        self._reference_by_index = tuple(
            self._reference_by_solver[solver] for solver in self._solver_by_index
        )

    @property
    def num_references(self) -> int:
        return len(self.reference_names)

    @property
    def input_channels(self) -> int:
        return self._contract.physical_input_channels

    @property
    def output_channels(self) -> int:
        return self._contract.target_shape[0]

    def __len__(self) -> int:
        return len(self._dataset)

    def _load_solver_index(self) -> tuple[str, ...]:
        """Read row labels without materializing every input and target tensor."""
        labels: list[str] = []
        if isinstance(self._dataset, _FastShardedTsunamiDataset):
            for shard in self._dataset._fast_manifest["shards"]:
                metadata = json.loads(
                    (self._dataset._cache_root / shard["metadata_file"]).read_text(
                        encoding="utf-8"
                    )
                )
                labels.extend(
                    _canonical_solver_name(str(value))
                    for value in metadata["solver_name"]
                )
        else:
            for shard in self._dataset.shards:
                shard_path = self._dataset.root / str(shard["file"])
                with np.load(shard_path, allow_pickle=True) as payload:
                    if "solver_name" not in payload:
                        raise KeyError(f"Shard metadata is incomplete: {shard_path}")
                    labels.extend(
                        _canonical_solver_name(str(value))
                        for value in np.asarray(payload["solver_name"]).reshape(-1)
                    )
        if len(labels) != len(self._dataset):
            raise ValueError(
                "Solver metadata row count mismatch: "
                f"labels={len(labels)}, dataset={len(self._dataset)}"
            )
        unexpected = sorted(set(labels) - set(self.reference_names))
        if unexpected:
            raise ValueError(f"Unexpected solver labels: {unexpected}")
        return tuple(labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._dataset[index]
        solver = self._solver_by_index[int(index)]
        return {
            "x": torch.from_numpy(
                _physical_input(row["x"].numpy(), solver, self._contract)
            ),
            "y": row["y"],
            "reference_index": self._reference_by_solver[solver],
            "scenario_id": row["scenario_id"],
            "solver_name": solver,
        }


class PooledReferenceRowSubsetDataset(Dataset):
    """Expose a strict reference subset with locally remapped reference IDs.

    The parent pooled shards retain all three solver rows.  This view removes
    unrequested references without rewriting those shards and remaps the
    retained solver IDs to a contiguous ``0..R-1`` range for a conditioned
    model.  The default three-reference path is unchanged.
    """

    def __init__(
        self,
        root: str | Path,
        reference_names: Iterable[str],
        *,
        fast_cache_dir: str | Path | None = None,
    ):
        requested = tuple(_canonical_solver_name(value) for value in reference_names)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("reference_names must contain at least one unique reference")
        base = PooledReferenceRowDataset(root, fast_cache_dir=fast_cache_dir)
        available = set(base.reference_names)
        unknown = sorted(set(requested) - available)
        if unknown:
            raise ValueError(f"Unknown reference subset entries: {unknown}")
        self._base = base
        self.reference_names = requested
        self._reference_by_solver = {
            solver: index for index, solver in enumerate(self.reference_names)
        }
        self._indices = tuple(
            index
            for index, solver in enumerate(base._solver_by_index)
            if solver in self._reference_by_solver
        )
        self._reference_by_index = tuple(
            self._reference_by_solver[base._solver_by_index[index]]
            for index in self._indices
        )
        counts = {
            reference: self._reference_by_index.count(reference)
            for reference in range(len(self.reference_names))
        }
        if len(set(counts.values())) != 1:
            raise ValueError(f"Reference subset row counts differ: {counts}")
        self.scenario_ids = base.scenario_ids
        self.metadata = {
            **base.metadata,
            "reference_subset": list(self.reference_names),
            "base_reference_names": list(base.reference_names),
        }

    @property
    def num_references(self) -> int:
        return len(self.reference_names)

    @property
    def input_channels(self) -> int:
        return self._base.input_channels

    @property
    def output_channels(self) -> int:
        return self._base.output_channels

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        row = self._base[self._indices[index]]
        row["reference_index"] = self._reference_by_index[index]
        return row


class ParentCompatibleBatchSampler(Sampler[list[int]]):
    """Balanced independent solver rows like the parent training matrix."""

    def __init__(self, dataset: PooledReferenceRowDataset, batch_size: int, seed: int):
        if batch_size <= 0 or batch_size % dataset.num_references:
            raise ValueError("batch_size must divide evenly across references")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.per_reference = self.batch_size // dataset.num_references
        self.groups = {reference: [] for reference in range(dataset.num_references)}
        for index, reference in enumerate(dataset._reference_by_index):
            self.groups[int(reference)].append(index)
        counts = {key: len(value) for key, value in self.groups.items()}
        if len(set(counts.values())) != 1:
            raise ValueError(f"solver row counts differ: {counts}")

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        streams = {
            reference: list(np.asarray(indices)[rng.permutation(len(indices))])
            for reference, indices in self.groups.items()
        }
        for start in range(0, len(next(iter(streams.values()))), self.per_reference):
            batch = [
                int(index)
                for reference in sorted(streams)
                for index in streams[reference][start : start + self.per_reference]
            ]
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return len(next(iter(self.groups.values()))) // self.per_reference

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class PooledReferenceBatchSampler(Sampler[list[int]]):
    def __init__(self, dataset: PooledReferenceDataset, batch_size: int, seed: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for scenario_index, rows in enumerate(dataset.contract.row_indices):
            shard_ids = tuple(
                dataset._dataset.shard_index_for_sample(row_index) for row_index in rows
            )
            self.groups[shard_ids].append(scenario_index)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        group_keys = list(self.groups)
        rng.shuffle(group_keys)
        ordered_indices: list[int] = []
        for group_key in group_keys:
            scenario_indices = list(self.groups[group_key])
            rng.shuffle(scenario_indices)
            ordered_indices.extend(scenario_indices)
        for start in range(0, len(ordered_indices), self.batch_size):
            yield ordered_indices[start : start + self.batch_size]

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("sampler epoch must be non-negative")
        self.epoch = int(epoch)


def _physical_input(
    values: np.ndarray,
    solver: str,
    contract: PooledContract,
) -> np.ndarray:
    physical_indices = [
        contract.input_order.index(channel)
        for channel in ("bathymetry", "source", "initial_depth")
    ]
    if contract.input_mode == "conditioned":
        solver_index = contract.input_order.index("solver_id")
        expected_value = float(contract.reference_names.index(solver))
        if not np.allclose(values[solver_index], expected_value, atol=1e-6, rtol=0.0):
            raise ValueError(
                f"Solver-ID channel mismatch for solver={solver!r}: "
                f"expected {expected_value}"
            )
    return values[physical_indices].astype(np.float32, copy=False)


def _load_rows(root: Path, contract: PooledContract) -> list[dict[str, Any]]:
    dataset = ShardedTsunamiDataset(root)
    rows: list[dict[str, Any]] = []
    for index in range(len(dataset)):
        item = dataset[index]
        rows.append(
            {
                "x": _physical_input(
                    item["x"].numpy(),
                    _canonical_solver_name(item["solver_name"]),
                    contract,
                ),
                "y": item["y"].numpy().astype(np.float32, copy=False),
                "scenario_id": str(item["scenario_id"]),
                "solver_name": _canonical_solver_name(item["solver_name"]),
            }
        )
    return rows


def convert_pooled_root(
    root: str | Path,
    output_path: str | Path,
    *,
    expected_solvers: Iterable[str] = DEFAULT_SOLVERS,
    expected_input_channels: int | None = None,
) -> Path:
    contract = validate_pooled_root(
        root,
        expected_solvers=expected_solvers,
        expected_input_channels=expected_input_channels,
    )
    rows = _load_rows(contract.root, contract)
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        scenario_id = row["scenario_id"]
        solver = row["solver_name"]
        if scenario_id in grouped[solver]:
            raise ValueError(
                f"Duplicate scenario/reference row: {scenario_id!r}/{solver!r}"
            )
        grouped[solver][scenario_id] = row
    scenario_sets = {
        solver: set(grouped[solver]) for solver in contract.reference_names
    }
    reference_ids = scenario_sets[contract.reference_names[0]]
    for solver, ids in scenario_sets.items():
        missing = reference_ids - ids
        extra = ids - reference_ids
        if missing or extra:
            raise ValueError(
                f"Scenario roster mismatch for {solver}: missing={sorted(missing)} extra={sorted(extra)}"
            )
    ordered_ids = sorted(reference_ids)
    inputs = np.stack(
        [grouped[contract.reference_names[0]][sid]["x"] for sid in ordered_ids]
    )
    targets = np.stack(
        [
            np.stack(
                [grouped[solver][sid]["y"] for solver in contract.reference_names],
                axis=0,
            )
            for sid in ordered_ids
        ],
        axis=0,
    )
    if targets.shape[2:] != contract.target_shape:
        raise ValueError(f"Unexpected converted target shape: {targets.shape}")
    for solver in contract.reference_names[1:]:
        for scenario_id in ordered_ids:
            candidate = grouped[solver][scenario_id]["x"]
            reference = grouped[contract.reference_names[0]][scenario_id]["x"]
            if not np.allclose(candidate, reference, atol=1e-6, rtol=0.0):
                raise ValueError(
                    f"Input identity mismatch for scenario={scenario_id} solver={solver}"
                )
    metadata = {
        "kind": ADAPTER_SCHEMA_ID,
        "source_root": str(contract.root),
        "source_schema_id": PROCESSED_MANIFEST_SCHEMA_ID,
        "source_split": contract.split,
        "source_contract_hash": contract.source_manifest_sha256,
        "input_order": list(contract.input_order),
        "source_input_mode": contract.input_mode,
        "reference_names": list(contract.reference_names),
    }
    return save_reference_dataset(
        output_path,
        inputs,
        targets,
        contract.reference_names,
        ordered_ids,
        metadata=metadata,
    )
