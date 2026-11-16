from __future__ import annotations

from typing import Any

import numpy as np


def spectral_band_report(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    bins: int = 8,
) -> dict[str, Any]:
    """Summarize residual and target energy by normalized radial frequency."""

    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("spectral report expects matching [N,T,H,W] arrays")
    if bins < 2:
        raise ValueError("spectral bins must be at least two")
    _, _, height, width = prediction.shape
    fy = np.fft.fftfreq(height)
    fx = np.fft.fftfreq(width)
    fy_grid, fx_grid = np.meshgrid(fy, fx, indexing="ij")
    radius = np.sqrt(fy_grid**2 + fx_grid**2)
    radius /= max(float(radius.max()), np.finfo(np.float64).eps)
    edges = np.linspace(0.0, 1.0, bins + 1)
    labels = np.minimum(np.searchsorted(edges[1:-1], radius, side="right"), bins - 1)
    residual_power = np.abs(np.fft.fft2(prediction - target, norm="ortho")) ** 2
    target_power = np.abs(np.fft.fft2(target, norm="ortho")) ** 2
    residual_energy = np.asarray(
        [residual_power[..., labels == index].mean() for index in range(bins)]
    )
    target_energy = np.asarray(
        [target_power[..., labels == index].mean() for index in range(bins)]
    )
    residual_fraction = residual_energy / max(residual_energy.sum(), 1e-12)
    target_fraction = target_energy / max(target_energy.sum(), 1e-12)
    return {
        "bins": [
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "residual_energy": float(residual_energy[index]),
                "target_energy": float(target_energy[index]),
                "residual_fraction": float(residual_fraction[index]),
                "target_fraction": float(target_fraction[index]),
            }
            for index in range(bins)
        ],
        "high_frequency_residual_fraction": float(residual_fraction[-1]),
        "high_frequency_target_fraction": float(target_fraction[-1]),
    }
