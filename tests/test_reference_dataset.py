from pathlib import Path

import numpy as np
import pytest

from src.data.reference_dataset import MatchedReferenceDataset, save_reference_dataset
from src.data.synthetic import make_synthetic_reference_arrays


def test_synthetic_dataset_preserves_matched_reference_axis(tmp_path: Path):
    inputs, targets, names, scenario_ids = make_synthetic_reference_arrays(
        samples=5, grid_size=8, references=3, seed=7
    )
    path = save_reference_dataset(
        tmp_path / "data.npz", inputs, targets, names, scenario_ids
    )
    dataset = MatchedReferenceDataset(path)
    assert dataset.inputs.shape == (5, 2, 8, 8)
    assert dataset.targets.shape == (5, 3, 1, 8, 8)
    assert dataset.reference_names == names
    assert dataset[0]["scenario_id"] == scenario_ids[0]


def test_dataset_rejects_duplicate_reference_names(tmp_path: Path):
    inputs = np.zeros((2, 1, 4, 4), dtype=np.float32)
    targets = np.zeros((2, 2, 1, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="reference_names"):
        save_reference_dataset(tmp_path / "bad.npz", inputs, targets, ["same", "same"])


def test_dataset_accepts_only_the_canonical_array_contract(tmp_path: Path):
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, x=np.zeros((1, 1, 4, 4)), y=np.zeros((1, 2, 4, 4)))
    with pytest.raises(KeyError, match="inputs and targets"):
        MatchedReferenceDataset(legacy)

    wrong_rank = tmp_path / "wrong-rank.npz"
    np.savez(
        wrong_rank,
        inputs=np.zeros((1, 1, 4, 4)),
        targets=np.zeros((1, 2, 4, 4)),
    )
    with pytest.raises(ValueError, match="Expected inputs"):
        MatchedReferenceDataset(wrong_rank)
