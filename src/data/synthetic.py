from __future__ import annotations

from pathlib import Path

import numpy as np

from .reference_dataset import save_reference_dataset


def _gaussian_grid(
    size: int, center_x: float, center_y: float, width: float
) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
    return np.exp(
        -((grid_x - center_x) ** 2 + (grid_y - center_y) ** 2) / (2.0 * width**2)
    ).astype(np.float32)


def make_synthetic_reference_arrays(
    samples: int = 48,
    grid_size: int = 16,
    references: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Create a smoke-only matched-reference field dataset."""
    if samples <= 0 or grid_size < 4 or references <= 0:
        raise ValueError("samples, grid_size, and references must be positive")
    rng = np.random.default_rng(int(seed))
    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
    inputs = np.empty((samples, 2, grid_size, grid_size), dtype=np.float32)
    targets = np.empty((samples, references, 1, grid_size, grid_size), dtype=np.float32)
    for sample in range(samples):
        center_x, center_y = rng.uniform(-0.65, 0.65, size=2)
        width = float(rng.uniform(0.18, 0.42))
        source = _gaussian_grid(grid_size, float(center_x), float(center_y), width)
        bathymetry = (
            0.25 * np.sin(2.5 * grid_x + center_x) * np.cos(1.5 * grid_y - center_y)
        )
        inputs[sample] = np.stack((source, bathymetry), axis=0)
        base = source * (1.0 + 0.15 * bathymetry) + 0.1 * np.sin(
            3.0 * grid_x + center_y
        )
        for reference in range(references):
            phase = 0.12 * reference
            smoothing = 0.04 * reference * (grid_x**2 + grid_y**2)
            targets[sample, reference, 0] = (
                (1.0 - 0.05 * reference) * base
                + phase * np.cos(2.0 * grid_y)
                + smoothing
            ).astype(np.float32)
    names = tuple(f"reference_{idx}" for idx in range(references))
    scenario_ids = tuple(f"synthetic_{idx:06d}" for idx in range(samples))
    return inputs, targets, names, scenario_ids


def write_synthetic_splits(
    output_dir: str | Path,
    samples: int = 96,
    validation_fraction: float = 0.2,
    grid_size: int = 16,
    references: int = 3,
    seed: int = 42,
) -> dict[str, Path]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    inputs, targets, names, scenario_ids = make_synthetic_reference_arrays(
        samples=samples, grid_size=grid_size, references=references, seed=seed
    )
    order = np.random.default_rng(seed).permutation(samples)
    split_at = round(samples * (1.0 - validation_fraction))
    output = Path(output_dir)
    paths: dict[str, Path] = {}
    for split, indices in {"train": order[:split_at], "val": order[split_at:]}.items():
        paths[split] = save_reference_dataset(
            output / f"{split}.npz",
            inputs[indices],
            targets[indices],
            names,
            [scenario_ids[index] for index in indices],
            metadata={"kind": "synthetic-smoke", "seed": int(seed), "split": split},
        )
    return paths
