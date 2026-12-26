from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from src.parent_surrogate.data.dataset import BalancedSolverBatchSampler

from src.data.pooled_adapter import (
    ParentCompatibleBatchSampler,
    PooledReferenceBatchSampler,
    PooledReferenceDataset,
    PooledReferenceRowDataset,
    PooledReferenceRowSubsetDataset,
    convert_pooled_root,
    validate_pooled_root,
)

SOLVERS = ("hydrostatic", "muscl_hr", "boussinesq")


def _write_pooled_root(
    root: Path,
    *,
    scenario_ids: tuple[str, ...] = ("a", "b"),
    duplicate: bool = False,
    mismatch: bool = False,
    channels: int = 3,
) -> None:
    root.mkdir(parents=True)
    shard_dir = root / "shards"
    shard_dir.mkdir()
    normalization = root.parent / "normalization_stats.json"
    normalization.write_text('{"target": 1}\n', encoding="utf-8")
    rows = []
    for solver_index, solver in enumerate(
        ("swe_hydrostatic", "swe_muscl_hr", "boussinesq")
    ):
        for scenario_index, scenario_id in enumerate(scenario_ids):
            actual_id = scenario_id
            if mismatch and solver == "boussinesq" and scenario_index == 1:
                actual_id = "missing"
            rows.append((solver, actual_id, solver_index, scenario_index))
    if duplicate:
        rows.append(("boussinesq", scenario_ids[0], 2, 0))
    inputs = np.zeros((len(rows), channels, 2, 2), dtype=np.float32)
    targets = np.zeros((len(rows), 3, 2, 2), dtype=np.float32)
    scenario = []
    solver_names = []
    for index, (solver, scenario_id, solver_index, scenario_index) in enumerate(rows):
        inputs[index, :3] = float(scenario_index)
        if channels == 4:
            inputs[index, 3] = float(solver_index)
        targets[index] = float(solver_index + scenario_index)
        scenario.append(scenario_id)
        solver_names.append(solver)
    shard_name = "shard_00000.npz"
    np.savez(
        shard_dir / shard_name,
        inputs=inputs,
        targets=targets,
        scenario_id=np.asarray(scenario),
        solver_name=np.asarray(solver_names),
    )
    digest = hashlib.sha256((shard_dir / shard_name).read_bytes()).hexdigest()
    manifest = {
        "schema_id": "tsunami-surrogate.processed-dataset.v2",
        "split": "train",
        "sharded": True,
        "num_samples": len(rows),
        "shards": [
            {
                "file": f"shards/{shard_name}",
                "sha256": digest,
                "num_samples": len(rows),
                "inputs_shape": list(inputs.shape),
                "targets_shape": list(targets.shape),
            }
        ],
        "input_order": ["bathymetry", "source", "initial_depth"]
        + (["solver_id"] if channels == 4 else []),
        "provenance": {
            "normalization": {
                "path": "../normalization_stats.json",
                "sha256": hashlib.sha256(normalization.read_bytes()).hexdigest(),
            },
            "source_lineage": {"contract_hash": "contract-test"},
        },
    }
    (root / "shards_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_validate_and_convert_pooled_rows(tmp_path: Path):
    root = tmp_path / "train"
    _write_pooled_root(root)
    contract = validate_pooled_root(root, expected_input_channels=3)
    assert contract.reference_names == SOLVERS
    assert contract.scenario_count == 2
    assert contract.input_mode == "anonymous"
    output = convert_pooled_root(root, tmp_path / "matched.npz")
    with np.load(output, allow_pickle=True) as payload:
        assert payload["inputs"].shape == (2, 3, 2, 2)
        assert payload["targets"].shape == (2, 3, 3, 2, 2)
        assert payload["reference_names"].tolist() == list(SOLVERS)
        assert payload["scenario_id"].tolist() == ["a", "b"]


def test_lazy_matched_dataset_reads_external_shards(tmp_path: Path):
    root = tmp_path / "train"
    _write_pooled_root(root)
    dataset = PooledReferenceDataset(root)
    assert len(dataset) == 2
    assert dataset.reference_names == SOLVERS
    first = dataset[0]
    assert first["x"].shape == (3, 2, 2)
    assert first["y"].shape == (3, 3, 2, 2)
    assert first["scenario_id"] == "a"
    assert dataset[-1]["scenario_id"] == "b"
    sampler = PooledReferenceBatchSampler(dataset, batch_size=1, seed=4)
    assert sorted(sampler) == [[0], [1]]


def test_fast_cache_preserves_lazy_dataset_values(tmp_path: Path):
    root = tmp_path / "train"
    _write_pooled_root(root)
    cached = PooledReferenceDataset(root, fast_cache_dir=tmp_path / "cache")
    plain = PooledReferenceDataset(root)

    assert (tmp_path / "cache" / "cache_manifest.json").is_file()
    for index in range(len(plain)):
        expected = plain[index]
        observed = cached[index]
        assert observed["scenario_id"] == expected["scenario_id"]
        np.testing.assert_array_equal(observed["x"].numpy(), expected["x"].numpy())
        np.testing.assert_array_equal(observed["y"].numpy(), expected["y"].numpy())


def test_parent_row_dataset_and_sampler_match_parent_batch_contract(tmp_path: Path):
    root = tmp_path / "train"
    _write_pooled_root(root, scenario_ids=tuple(str(index) for index in range(4)))
    dataset = PooledReferenceRowDataset(root)
    sampler = ParentCompatibleBatchSampler(dataset, batch_size=6, seed=11)

    assert len(dataset) == 12
    assert len(sampler) == 2
    for batch in sampler:
        counts = [
            sum(dataset._reference_by_index[index] == ref for index in batch)
            for ref in range(3)
        ]
        assert counts == [2, 2, 2]
    row = dataset[0]
    assert row["x"].shape == (3, 2, 2)
    assert row["y"].shape == (3, 2, 2)
    assert row["reference_index"] in {0, 1, 2}


def test_reference_row_subset_remaps_ids_and_balances_pair(tmp_path: Path):
    root = tmp_path / "train"
    _write_pooled_root(root, scenario_ids=tuple(str(index) for index in range(4)))
    dataset = PooledReferenceRowSubsetDataset(
        root, ("muscl_hr", "boussinesq")
    )
    sampler = ParentCompatibleBatchSampler(dataset, batch_size=4, seed=11)

    assert dataset.reference_names == ("muscl_hr", "boussinesq")
    assert len(dataset) == 8
    assert len(sampler) == 2
    for batch in sampler:
        assert [
            sum(dataset._reference_by_index[index] == ref for index in batch)
            for ref in range(2)
        ] == [2, 2]
    assert {dataset[index]["reference_index"] for index in range(len(dataset))} == {
        0,
        1,
    }


def test_reference_row_subset_supports_one_reference(tmp_path: Path):
    root = tmp_path / "train"
    _write_pooled_root(root, scenario_ids=tuple(str(index) for index in range(4)))
    dataset = PooledReferenceRowSubsetDataset(root, ("boussinesq",))

    assert dataset.reference_names == ("boussinesq",)
    assert len(dataset) == 4
    assert {dataset[index]["reference_index"] for index in range(len(dataset))} == {0}


def test_conditioned_channel_contract_is_explicit(tmp_path: Path):
    root = tmp_path / "conditioned"
    _write_pooled_root(root, channels=4)
    contract = validate_pooled_root(root, expected_input_channels=4)
    assert contract.input_channels == 4
    assert contract.physical_input_channels == 3
    assert contract.input_mode == "conditioned"
    output = convert_pooled_root(root, tmp_path / "conditioned.npz")
    with np.load(output, allow_pickle=True) as payload:
        assert payload["inputs"].shape == (2, 3, 2, 2)
        metadata = payload["metadata"].reshape(-1)[0]
        assert metadata["source_input_mode"] == "conditioned"
    with pytest.raises(ValueError, match="Input channel mismatch"):
        validate_pooled_root(root, expected_input_channels=3)


def test_duplicate_and_missing_pairings_are_rejected(tmp_path: Path):
    duplicate_root = tmp_path / "duplicate"
    _write_pooled_root(duplicate_root, duplicate=True)
    with pytest.raises(ValueError, match="Duplicate"):
        convert_pooled_root(duplicate_root, tmp_path / "duplicate.npz")

    mismatch_root = tmp_path / "mismatch"
    _write_pooled_root(mismatch_root, mismatch=True)
    with pytest.raises(ValueError, match="roster mismatch"):
        convert_pooled_root(mismatch_root, tmp_path / "mismatch.npz")


def test_shard_hash_mismatch_is_rejected(tmp_path: Path):
    root = tmp_path / "tampered"
    _write_pooled_root(root)
    manifest_path = root / "shards_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shards"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="shard hash mismatch"):
        validate_pooled_root(root)


class _Rows:
    def __init__(self):
        self.rows = [
            {"solver_name": solver, "scenario_id": str(index)}
            for solver in SOLVERS
            for index in range(4)
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def test_balanced_sampler_preserves_solver_roster_and_is_deterministic():
    dataset = _Rows()
    sampler = BalancedSolverBatchSampler(
        dataset, batch_size=6, seed=17, solvers=list(SOLVERS), batches_per_epoch=2
    )
    first = list(sampler)
    sampler.set_epoch(0)
    assert first == list(sampler)
    assert len(first) == 2
    for batch in first:
        counts = {solver: 0 for solver in SOLVERS}
        for index in batch:
            counts[dataset[index]["solver_name"]] += 1
        assert counts == {solver: 2 for solver in SOLVERS}
