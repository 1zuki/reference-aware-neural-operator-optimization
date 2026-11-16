from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


def _resolve_npz(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.is_file():
        return resolved
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    for name in ("reference_dataset.npz", "dataset.npz", "data.npz"):
        candidate = resolved / name
        if candidate.is_file():
            return candidate
    candidates = sorted(resolved.glob("*.npz"))
    if not candidates:
        raise FileNotFoundError(f"No .npz dataset found in {resolved}")
    return candidates[0]


def _as_float32(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"Dataset field {name!r} contains non-finite values")
    return array


def _metadata_value(value: Any) -> Any:
    if isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


@dataclass(frozen=True)
class ReferenceDatasetArrays:
    inputs: np.ndarray
    targets: np.ndarray
    reference_names: tuple[str, ...]
    scenario_ids: tuple[str, ...]
    metadata: dict[str, Any]


def load_reference_arrays(path: str | Path) -> ReferenceDatasetArrays:
    resolved = _resolve_npz(path)
    with np.load(resolved, allow_pickle=True) as payload:
        if "inputs" not in payload or "targets" not in payload:
            raise KeyError(f"{resolved} must contain inputs and targets arrays")

        inputs = _as_float32(payload["inputs"], "inputs")
        targets = _as_float32(payload["targets"], "targets")
        if inputs.ndim != 4 or targets.ndim != 5:
            raise ValueError(
                "Expected inputs [N,C,H,W] and targets [N,R,O,H,W], "
                f"got inputs={inputs.shape}, targets={targets.shape}"
            )
        if (
            inputs.shape[0] != targets.shape[0]
            or inputs.shape[-2:] != targets.shape[-2:]
        ):
            raise ValueError(
                "Input/target sample or grid mismatch: "
                f"inputs={inputs.shape}, targets={targets.shape}"
            )

        reference_raw = payload.get("reference_names", None)
        if reference_raw is None:
            reference_names = tuple(
                f"reference_{idx}" for idx in range(targets.shape[1])
            )
        else:
            reference_names = tuple(
                str(value) for value in np.asarray(reference_raw).reshape(-1)
            )
        if len(reference_names) != targets.shape[1] or len(set(reference_names)) != len(
            reference_names
        ):
            raise ValueError(
                "reference_names must contain one unique name per target reference: "
                f"names={reference_names}, count={targets.shape[1]}"
            )

        scenario_raw = payload.get("scenario_id", None)
        if scenario_raw is None:
            scenario_ids = tuple(
                f"scenario_{idx:06d}" for idx in range(inputs.shape[0])
            )
        else:
            scenario_ids = tuple(
                str(value) for value in np.asarray(scenario_raw).reshape(-1)
            )
        if len(scenario_ids) != inputs.shape[0] or len(set(scenario_ids)) != len(
            scenario_ids
        ):
            raise ValueError("scenario_id must contain one unique id per sample")

        metadata: dict[str, Any] = {"path": str(resolved)}
        if "metadata" in payload:
            raw_metadata = _metadata_value(payload["metadata"])
            if isinstance(raw_metadata, str):
                try:
                    raw_metadata = json.loads(raw_metadata)
                except json.JSONDecodeError:
                    pass
            if isinstance(raw_metadata, dict):
                metadata.update(raw_metadata)

    return ReferenceDatasetArrays(
        inputs=inputs,
        targets=targets,
        reference_names=reference_names,
        scenario_ids=scenario_ids,
        metadata=metadata,
    )


class MatchedReferenceDataset(Dataset):
    """One item per scenario with all matched reference targets retained."""

    def __init__(self, path: str | Path, arrays: ReferenceDatasetArrays | None = None):
        loaded = arrays or load_reference_arrays(path)
        self.inputs = torch.from_numpy(loaded.inputs)
        self.targets = torch.from_numpy(loaded.targets)
        self.reference_names = loaded.reference_names
        self.scenario_ids = loaded.scenario_ids
        self.metadata = dict(loaded.metadata)

    @property
    def num_references(self) -> int:
        return int(self.targets.shape[1])

    @property
    def input_channels(self) -> int:
        return int(self.inputs.shape[1])

    @property
    def output_channels(self) -> int:
        return int(self.targets.shape[2])

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "x": self.inputs[index],
            "y": self.targets[index],
            "scenario_id": self.scenario_ids[index],
        }


class ReferenceViewDataset(Dataset):
    """Flattened scenario/reference view for evaluation or per-reference loaders."""

    def __init__(self, matched: MatchedReferenceDataset):
        self.matched = matched
        self.num_references = matched.num_references

    def __len__(self) -> int:
        return len(self.matched) * self.num_references

    def __getitem__(self, index: int) -> dict[str, Any]:
        scenario_index, reference_index = divmod(int(index), self.num_references)
        item = self.matched[scenario_index]
        return {
            "x": item["x"],
            "y": item["y"][reference_index],
            "reference_index": reference_index,
            "reference_name": self.matched.reference_names[reference_index],
            "scenario_id": item["scenario_id"],
        }


def save_reference_dataset(
    path: str | Path,
    inputs: np.ndarray,
    targets: np.ndarray,
    reference_names: list[str] | tuple[str, ...],
    scenario_ids: list[str] | tuple[str, ...] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write the portable matched-reference ``.npz`` contract."""
    inputs = _as_float32(inputs, "inputs")
    targets = _as_float32(targets, "targets")
    if inputs.ndim != 4 or targets.ndim != 5:
        raise ValueError("inputs must be [N,C,H,W] and targets must be [N,R,O,H,W]")
    if inputs.shape[0] != targets.shape[0] or inputs.shape[-2:] != targets.shape[-2:]:
        raise ValueError("inputs and targets must share sample count and spatial shape")
    names = tuple(str(value) for value in reference_names)
    if len(names) != targets.shape[1] or len(set(names)) != len(names):
        raise ValueError(
            "reference_names must match the target reference axis and be unique"
        )
    ids = tuple(
        scenario_ids
        if scenario_ids is not None
        else (f"scenario_{idx:06d}" for idx in range(inputs.shape[0]))
    )
    if len(ids) != inputs.shape[0] or len(set(ids)) != len(ids):
        raise ValueError("scenario_ids must contain one unique id per sample")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        inputs=inputs,
        targets=targets,
        reference_names=np.asarray(names, dtype=object),
        scenario_id=np.asarray(ids, dtype=object),
        metadata=np.asarray([metadata or {}], dtype=object),
    )
    return destination


def create_reference_loader(
    dataset: MatchedReferenceDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
    persistent_workers: bool = False,
):
    from torch.utils.data import DataLoader

    batch_sampler = None
    from .pooled_adapter import PooledReferenceBatchSampler, PooledReferenceDataset

    if shuffle and isinstance(dataset, PooledReferenceDataset):
        batch_sampler = PooledReferenceBatchSampler(dataset, batch_size, seed)

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    if batch_sampler is not None:
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=int(num_workers),
            generator=generator,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=bool(persistent_workers and num_workers > 0),
        )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        generator=generator,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(persistent_workers and num_workers > 0),
    )


def create_parent_row_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
    persistent_workers: bool = False,
):
    from torch.utils.data import DataLoader

    if shuffle:
        from .pooled_adapter import ParentCompatibleBatchSampler

        return DataLoader(
            dataset,
            batch_sampler=ParentCompatibleBatchSampler(dataset, batch_size, seed),
            num_workers=int(num_workers),
            pin_memory=torch.cuda.is_available(),
            persistent_workers=bool(persistent_workers and num_workers > 0),
        )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(persistent_workers and num_workers > 0),
    )


def load_reference_dataset(
    path: str | Path,
    fast_cache_dir: str | Path | None = None,
) -> MatchedReferenceDataset:
    candidate = Path(path)
    if candidate.is_dir() and (candidate / "shards_manifest.json").is_file():
        from .pooled_adapter import PooledReferenceDataset

        return PooledReferenceDataset(candidate, fast_cache_dir=fast_cache_dir)
    return MatchedReferenceDataset(path)
