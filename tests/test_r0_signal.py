from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.evaluation.r0_signal import (
    _risk_bins,
    analyze_r0,
    analyze_signal_arrays,
    compute_signal_arrays,
    load_signal_bundle,
)


def _bundle(tmp_path: Path, split: str, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    scenarios, references, horizons, size = 64, 3, 3, 4
    inputs = rng.normal(size=(scenarios, 2, size, size))
    disagreement = rng.uniform(0.05, 1.0, size=(scenarios, horizons))
    base = rng.normal(size=(scenarios, horizons, size, size))
    target = np.empty((scenarios, references, horizons, size, size))
    for reference in range(references):
        target[:, reference] = base + reference * disagreement[:, :, None, None]
    error_scale = 0.03 + 0.8 * disagreement
    predictions = target + error_scale[:, None, :, None, None] * rng.normal(
        size=target.shape
    )
    output = tmp_path / f"{split}.npz"
    np.savez_compressed(
        output,
        inputs=inputs,
        targets=target,
        predictions=predictions,
        reference_names=np.asarray(
            ("hydrostatic", "muscl_hr", "boussinesq"), dtype=object
        ),
        scenario_id=np.asarray(
            [f"{split}_{index}" for index in range(scenarios)], dtype=object
        ),
        metadata=np.asarray([{"split": split}], dtype=object),
    )
    return output


def test_compute_signal_arrays_preserves_scenario_horizon_reference_axes():
    inputs = np.zeros((2, 1, 2, 2))
    targets = np.zeros((2, 3, 4, 2, 2))
    targets[:, 1] = 1.0
    predictions = targets.copy()
    arrays = compute_signal_arrays(inputs, targets, predictions)
    assert arrays.absolute_disagreement.shape == (2, 4)
    assert arrays.relative_disagreement.shape == (2, 4)
    assert arrays.baseline_rmse.shape == (2, 3, 4)
    assert np.allclose(arrays.baseline_rmse, 0.0)


def test_r0_detects_signal_and_beats_stratified_shuffle(tmp_path: Path):
    train = load_signal_bundle(_bundle(tmp_path, "train", 1), expected_split="train")
    validation = load_signal_bundle(_bundle(tmp_path, "val", 2), expected_split="val")
    report = analyze_r0(train, validation, bootstrap_samples=40, seed=7)
    assert report["schema_version"] == "dcrp.r0-signal.v1"
    assert report["true"]["supports_out_of_sample_prediction"]
    assert report["true_beats_shuffled"]


def test_r0_rejects_test_split(tmp_path: Path):
    path = _bundle(tmp_path, "test", 3)
    with pytest.raises(ValueError, match="test"):
        load_signal_bundle(path, expected_split="val")


def test_signal_bundle_requires_explicit_split(tmp_path: Path):
    path = _bundle(tmp_path, "train", 4)
    with pytest.raises(ValueError, match="declares split"):
        load_signal_bundle(path, expected_split="val")


def test_risk_bins_use_train_quantiles_for_validation_rows():
    train = {"disagreement": np.arange(4, dtype=float), "error": np.zeros(4)}
    validation = {
        "disagreement": np.arange(100, 104, dtype=float),
        "error": np.ones(4),
    }
    result = _risk_bins(train, validation, bins=2)
    assert result["bins"][0]["count"] == 0
    assert result["bins"][1]["count"] == 4


def test_compact_r0_checks_declared_scenario_counts(tmp_path: Path):
    train = load_signal_bundle(_bundle(tmp_path, "train", 5), expected_split="train")
    validation = load_signal_bundle(_bundle(tmp_path, "val", 6), expected_split="val")
    train_arrays = compute_signal_arrays(train.inputs, train.targets, train.predictions)
    validation_arrays = compute_signal_arrays(
        validation.inputs, validation.targets, validation.predictions
    )
    with pytest.raises(ValueError, match="scenario count"):
        analyze_signal_arrays(
            train_arrays,
            validation_arrays,
            reference_names=train.reference_names,
            train_scenarios=len(train.scenario_ids) - 1,
            validation_scenarios=len(validation.scenario_ids),
            bootstrap_samples=20,
        )
