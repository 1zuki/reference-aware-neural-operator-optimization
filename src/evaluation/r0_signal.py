from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

R0_SIGNAL_SCHEMA_ID = "dcrp.r0-signal.v1"


@dataclass(frozen=True)
class SignalBundle:
    inputs: np.ndarray
    targets: np.ndarray
    predictions: np.ndarray
    reference_names: tuple[str, ...]
    scenario_ids: tuple[str, ...]
    split: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SignalArrays:
    absolute_disagreement: np.ndarray
    relative_disagreement: np.ndarray
    baseline_rmse: np.ndarray
    target_energy: np.ndarray
    source_amplitude: np.ndarray
    source_spatial_variance: np.ndarray
    single_reference_difficulty: np.ndarray


def _metadata_value(value: Any) -> Any:
    if isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finite_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def load_signal_bundle(path: str | Path, *, expected_split: str) -> SignalBundle:
    """Load the strict R0 bundle contract.

    The bundle is deliberately separate from the training checkpoint. It contains
    predictions from the fixed baseline and only train or validation rows.
    """

    if expected_split not in {"train", "val"}:
        raise ValueError("expected_split must be 'train' or 'val'")
    resolved = Path(path)
    if any(part.casefold() == "test" for part in resolved.parts):
        raise ValueError("R0 signal analysis cannot read a test path")
    with np.load(resolved, allow_pickle=True) as payload:
        required = {
            "inputs",
            "targets",
            "predictions",
            "reference_names",
            "scenario_id",
            "metadata",
        }
        missing = sorted(required - set(payload.files))
        if missing:
            raise KeyError(f"{resolved} is missing required R0 fields: {missing}")
        metadata = _metadata_value(payload["metadata"])
        if not isinstance(metadata, dict):
            raise TypeError("metadata must contain one mapping")
        split = str(metadata.get("split", ""))
        if split != expected_split:
            raise ValueError(
                f"{resolved} declares split {split!r}; expected {expected_split!r}"
            )
        inputs = _finite_array(payload["inputs"], "inputs")
        targets = _finite_array(payload["targets"], "targets")
        predictions = _finite_array(payload["predictions"], "predictions")
        if inputs.ndim != 4 or targets.ndim != 5 or predictions.ndim != 5:
            raise ValueError(
                "R0 arrays must be inputs [N,C,H,W], targets/predictions [N,R,T,H,W]"
            )
        if targets.shape != predictions.shape:
            raise ValueError(
                f"targets and predictions must have the same shape: {targets.shape} vs {predictions.shape}"
            )
        if (
            targets.shape[0] != inputs.shape[0]
            or targets.shape[-2:] != inputs.shape[-2:]
        ):
            raise ValueError(
                "inputs and targets must share sample count and spatial shape"
            )
        reference_names = tuple(
            str(value) for value in np.asarray(payload["reference_names"]).reshape(-1)
        )
        scenario_ids = tuple(
            str(value) for value in np.asarray(payload["scenario_id"]).reshape(-1)
        )
        if len(reference_names) != targets.shape[1] or len(set(reference_names)) != len(
            reference_names
        ):
            raise ValueError(
                "reference_names must be unique and match the reference axis"
            )
        if len(scenario_ids) != inputs.shape[0] or len(set(scenario_ids)) != len(
            scenario_ids
        ):
            raise ValueError("scenario_id must be unique and match the sample axis")
    return SignalBundle(
        inputs=inputs,
        targets=targets,
        predictions=predictions,
        reference_names=reference_names,
        scenario_ids=scenario_ids,
        split=split,
        metadata=dict(metadata),
    )


def compute_signal_arrays(
    inputs: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    *,
    eps: float = 1e-12,
) -> SignalArrays:
    """Compute target disagreement, controls, and baseline errors."""

    inputs = _finite_array(inputs, "inputs")
    targets = _finite_array(targets, "targets")
    predictions = _finite_array(predictions, "predictions")
    if inputs.ndim != 4 or targets.ndim != 5 or predictions.shape != targets.shape:
        raise ValueError(
            "expected inputs [N,C,H,W] and matching targets/predictions [N,R,T,H,W]"
        )
    if targets.shape[0] != inputs.shape[0] or targets.shape[-2:] != inputs.shape[-2:]:
        raise ValueError(
            "inputs and targets have incompatible sample or spatial shapes"
        )
    references = targets.shape[1]
    if references < 2:
        raise ValueError("R0 requires at least two numerical references")

    absolute_pairs: list[np.ndarray] = []
    relative_pairs: list[np.ndarray] = []
    for left in range(references):
        for right in range(left + 1, references):
            difference = targets[:, left] - targets[:, right]
            absolute = np.sqrt(np.mean(difference**2, axis=(2, 3)))
            left_energy = np.mean(targets[:, left] ** 2, axis=(2, 3))
            right_energy = np.mean(targets[:, right] ** 2, axis=(2, 3))
            denominator = np.sqrt((left_energy + right_energy) / 2.0)
            absolute_pairs.append(absolute)
            relative_pairs.append(absolute / np.maximum(denominator, eps))

    reference_difficulty = np.sqrt(np.mean(targets**2, axis=(3, 4)))
    return SignalArrays(
        absolute_disagreement=np.mean(np.stack(absolute_pairs, axis=0), axis=0),
        relative_disagreement=np.mean(np.stack(relative_pairs, axis=0), axis=0),
        baseline_rmse=np.sqrt(np.mean((predictions - targets) ** 2, axis=(3, 4))),
        target_energy=np.sqrt(np.mean(targets**2, axis=(1, 3, 4))),
        source_amplitude=np.max(np.abs(inputs), axis=(1, 2, 3)),
        source_spatial_variance=np.mean(np.var(inputs, axis=(2, 3)), axis=1),
        single_reference_difficulty=reference_difficulty,
    )


def _flatten_rows(
    arrays: SignalArrays,
    disagreement: np.ndarray,
    *,
    references: int,
) -> dict[str, np.ndarray]:
    scenarios, horizons = disagreement.shape
    if arrays.baseline_rmse.shape != (scenarios, references, horizons):
        raise ValueError("baseline_rmse and disagreement dimensions do not match")
    scenario_index = np.repeat(np.arange(scenarios), horizons * references)
    horizon_index = np.tile(np.repeat(np.arange(horizons), references), scenarios)
    reference_index = np.tile(np.arange(references), scenarios * horizons)
    return {
        "scenario_index": scenario_index,
        "horizon_index": horizon_index,
        "reference_index": reference_index,
        "disagreement": np.repeat(disagreement, references, axis=1).reshape(-1),
        "target_energy": np.repeat(arrays.target_energy, references, axis=1).reshape(
            -1
        ),
        "source_amplitude": np.repeat(arrays.source_amplitude, horizons * references),
        "source_spatial_variance": np.repeat(
            arrays.source_spatial_variance, horizons * references
        ),
        "single_reference_difficulty": arrays.single_reference_difficulty.transpose(
            0, 2, 1
        ).reshape(-1),
        "error": arrays.baseline_rmse.transpose(0, 2, 1).reshape(-1),
    }


def _standardize(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (values - mean) / scale


def _design_matrix(
    rows: dict[str, np.ndarray],
    *,
    references: int,
    controls: dict[str, np.ndarray] | None = None,
    include_signal: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    names = (
        "target_energy",
        "source_amplitude",
        "source_spatial_variance",
        "single_reference_difficulty",
        "horizon_index",
    )
    if controls is None:
        controls = {}
        for name in names:
            values = rows[name]
            mean = float(np.mean(values))
            scale = float(np.std(values))
            controls[name] = np.asarray((mean, max(scale, 1e-12)), dtype=np.float64)
    continuous = np.column_stack(
        [
            _standardize(rows[name], controls[name][0], controls[name][1])
            for name in names
        ]
    )
    reference = np.eye(references, dtype=np.float64)[rows["reference_index"]]
    columns = ["intercept", *names]
    features = [np.ones(len(rows["error"])), continuous]
    if references > 1:
        features.append(reference[:, 1:])
        columns.extend(f"reference_{index}" for index in range(1, references))
    if include_signal:
        signal = _standardize(
            rows["disagreement"],
            controls["disagreement"][0],
            controls["disagreement"][1],
        )
        features.append(signal[:, None])
        columns.append("disagreement")
    return np.column_stack(features), {"controls": controls, "columns": columns}


def _fit_predict(
    train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray
) -> np.ndarray:
    coefficients, _, _, _ = np.linalg.lstsq(train_x, train_y, rcond=None)
    return eval_x @ coefficients


def _rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - target) ** 2)))


def _bootstrap_delta(
    rows: dict[str, np.ndarray],
    prediction_base: np.ndarray,
    prediction_augmented: np.ndarray,
    *,
    seed: int,
    samples: int,
) -> dict[str, Any]:
    scenarios = int(rows["scenario_index"].max()) + 1
    by_scenario = [
        np.flatnonzero(rows["scenario_index"] == index) for index in range(scenarios)
    ]
    rng = np.random.default_rng(seed)
    deltas = np.empty(samples, dtype=np.float64)
    for iteration in range(samples):
        selected = np.concatenate(
            [by_scenario[index] for index in rng.integers(0, scenarios, size=scenarios)]
        )
        deltas[iteration] = _rmse(
            prediction_augmented[selected], rows["error"][selected]
        ) - _rmse(prediction_base[selected], rows["error"][selected])
    return {
        "samples": int(samples),
        "seed": int(seed),
        "ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
    }


def _risk_bins(
    train_rows: dict[str, np.ndarray],
    validation_rows: dict[str, np.ndarray],
    *,
    bins: int,
) -> dict[str, Any]:
    edges = np.quantile(train_rows["disagreement"], np.linspace(0.0, 1.0, bins + 1))
    edges = np.maximum.accumulate(edges)
    labels = np.minimum(
        np.searchsorted(edges[1:-1], validation_rows["disagreement"], side="right"),
        bins - 1,
    )
    entries = []
    for index in range(bins):
        selected = labels == index
        entries.append(
            {
                "bin": index,
                "count": int(np.sum(selected)),
                "disagreement_mean": (
                    float(np.mean(validation_rows["disagreement"][selected]))
                    if np.any(selected)
                    else None
                ),
                "error_mean": (
                    float(np.mean(validation_rows["error"][selected]))
                    if np.any(selected)
                    else None
                ),
            }
        )
    valid = [entry for entry in entries if entry["error_mean"] is not None]
    slope = None
    if len(valid) >= 2:
        x = np.asarray(
            [entry["disagreement_mean"] for entry in valid], dtype=np.float64
        )
        y = np.asarray([entry["error_mean"] for entry in valid], dtype=np.float64)
        slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else 0.0
    monotonic = all(
        left["error_mean"] <= right["error_mean"] + 1e-12
        for left, right in pairwise(valid)
    )
    return {
        "bins": entries,
        "slope": slope,
        "monotonic_non_decreasing": bool(monotonic),
    }


def _evaluate_signal(
    train: SignalArrays,
    validation: SignalArrays,
    *,
    signal_name: str,
    references: int,
    bins: int,
    bootstrap_samples: int,
    seed: int,
    shuffled: bool,
) -> dict[str, Any]:
    train_signal = getattr(train, signal_name)
    validation_signal = getattr(validation, signal_name)
    if shuffled:
        train_signal = _shuffle_by_horizon(train_signal, seed=seed)
        validation_signal = _shuffle_by_horizon(validation_signal, seed=seed + 1)
    train_rows = _flatten_rows(train, train_signal, references=references)
    validation_rows = _flatten_rows(
        validation, validation_signal, references=references
    )
    control_names = (
        "target_energy",
        "source_amplitude",
        "source_spatial_variance",
        "single_reference_difficulty",
        "horizon_index",
    )
    controls = {
        name: np.asarray(
            (np.mean(train_rows[name]), max(np.std(train_rows[name]), 1e-12)),
            dtype=np.float64,
        )
        for name in control_names
    }
    controls["disagreement"] = np.asarray(
        (
            np.mean(train_rows["disagreement"]),
            max(np.std(train_rows["disagreement"]), 1e-12),
        ),
        dtype=np.float64,
    )
    base_x, metadata = _design_matrix(
        train_rows, references=references, controls=controls, include_signal=False
    )
    augmented_train_x, augmented_metadata = _design_matrix(
        train_rows, references=references, controls=controls, include_signal=True
    )
    base_val_x, _ = _design_matrix(
        validation_rows, references=references, controls=controls, include_signal=False
    )
    augmented_val_x, _ = _design_matrix(
        validation_rows, references=references, controls=controls, include_signal=True
    )
    base_prediction = _fit_predict(base_x, train_rows["error"], base_val_x)
    augmented_prediction = _fit_predict(
        augmented_train_x, train_rows["error"], augmented_val_x
    )
    base_rmse = _rmse(base_prediction, validation_rows["error"])
    augmented_rmse = _rmse(augmented_prediction, validation_rows["error"])
    delta = augmented_rmse - base_rmse
    bootstrap = _bootstrap_delta(
        validation_rows,
        base_prediction,
        augmented_prediction,
        seed=seed + 2,
        samples=bootstrap_samples,
    )
    risk = _risk_bins(train_rows, validation_rows, bins=bins)
    supports_prediction = delta < 0.0 and bootstrap["ci95"][1] < 0.0
    supports_stratification = bool(
        risk["monotonic_non_decreasing"] and (risk["slope"] or 0.0) > 0.0
    )
    return {
        "signal": signal_name,
        "shuffled": bool(shuffled),
        "train_rows": len(train_rows["error"]),
        "validation_rows": len(validation_rows["error"]),
        "base_rmse": base_rmse,
        "augmented_rmse": augmented_rmse,
        "delta_rmse_augmented_minus_base": float(delta),
        "bootstrap_delta": bootstrap,
        "risk_stratification": risk,
        "supports_out_of_sample_prediction": bool(supports_prediction),
        "supports_stable_stratification": supports_stratification,
        "supports_r0_signal": bool(supports_prediction or supports_stratification),
        "control_columns": metadata["columns"],
        "augmented_columns": augmented_metadata["columns"],
    }


def _shuffle_by_horizon(values: np.ndarray, *, seed: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("disagreement must be [N,T]")
    shuffled = values.copy()
    rng = np.random.default_rng(seed)
    for horizon in range(values.shape[1]):
        shuffled[:, horizon] = values[rng.permutation(values.shape[0]), horizon]
    return shuffled


def analyze_r0(
    train_bundle: SignalBundle,
    validation_bundle: SignalBundle,
    *,
    disagreement: str = "relative_disagreement",
    bins: int = 5,
    bootstrap_samples: int = 500,
    seed: int = 1729,
) -> dict[str, Any]:
    """Run the train/validation-only R0 gate and return JSON-ready results."""

    if train_bundle.split != "train" or validation_bundle.split != "val":
        raise ValueError("R0 requires train and val bundles")
    if train_bundle.reference_names != validation_bundle.reference_names:
        raise ValueError("train and validation reference rosters differ")
    train_arrays = compute_signal_arrays(
        train_bundle.inputs, train_bundle.targets, train_bundle.predictions
    )
    validation_arrays = compute_signal_arrays(
        validation_bundle.inputs,
        validation_bundle.targets,
        validation_bundle.predictions,
    )
    return analyze_signal_arrays(
        train_arrays,
        validation_arrays,
        reference_names=train_bundle.reference_names,
        train_scenarios=len(train_bundle.scenario_ids),
        validation_scenarios=len(validation_bundle.scenario_ids),
        disagreement=disagreement,
        bins=bins,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )


def analyze_signal_arrays(
    train_arrays: SignalArrays,
    validation_arrays: SignalArrays,
    *,
    reference_names: tuple[str, ...],
    train_scenarios: int,
    validation_scenarios: int,
    disagreement: str = "relative_disagreement",
    bins: int = 5,
    bootstrap_samples: int = 500,
    seed: int = 1729,
) -> dict[str, Any]:
    """Run R0 from compact per-scenario summaries produced by a stream."""

    if bins < 2 or bootstrap_samples < 20:
        raise ValueError("bins must be >= 2 and bootstrap_samples must be >= 20")
    if not reference_names or train_scenarios <= 0 or validation_scenarios <= 0:
        raise ValueError("R0 requires non-empty train/validation scenario sets")
    references = len(reference_names)
    if train_arrays.baseline_rmse.shape[0] != train_scenarios:
        raise ValueError("train scenario count does not match compact arrays")
    if validation_arrays.baseline_rmse.shape[0] != validation_scenarios:
        raise ValueError("validation scenario count does not match compact arrays")
    if train_arrays.baseline_rmse.shape[1] != references:
        raise ValueError(
            "train baseline reference count does not match reference_names"
        )
    if validation_arrays.baseline_rmse.shape[1] != references:
        raise ValueError(
            "validation baseline reference count does not match reference_names"
        )
    if disagreement not in {"absolute_disagreement", "relative_disagreement"}:
        raise ValueError(
            "disagreement must be absolute_disagreement or relative_disagreement"
        )
    true_result = _evaluate_signal(
        train_arrays,
        validation_arrays,
        signal_name=disagreement,
        references=references,
        bins=bins,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        shuffled=False,
    )
    shuffled_result = _evaluate_signal(
        train_arrays,
        validation_arrays,
        signal_name=disagreement,
        references=references,
        bins=bins,
        bootstrap_samples=bootstrap_samples,
        seed=seed + 10,
        shuffled=True,
    )
    true_beats_shuffled = (
        true_result["delta_rmse_augmented_minus_base"]
        < shuffled_result["delta_rmse_augmented_minus_base"]
    )
    supports = bool(true_result["supports_r0_signal"] and true_beats_shuffled)
    return {
        "schema_version": R0_SIGNAL_SCHEMA_ID,
        "split_contract": {
            "train": "train",
            "validation": "val",
            "test_access": "forbidden",
        },
        "references": list(reference_names),
        "scenarios": {"train": train_scenarios, "validation": validation_scenarios},
        "disagreement": disagreement,
        "true": true_result,
        "shuffled": shuffled_result,
        "true_beats_shuffled": bool(true_beats_shuffled),
        "decision": "pass" if supports else "fail",
        "interpretation": (
            "Disagreement adds supported out-of-sample signal beyond declared controls and beats the stratified shuffle."
            if supports
            else "The current train/validation evidence does not support an actionable disagreement signal."
        ),
    }


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
