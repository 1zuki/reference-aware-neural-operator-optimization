from __future__ import annotations

import torch


def normalized_radial_frequency_weights(
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    power: float = 2.0,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """Return mean-one radial weights for a full 2D Fourier grid."""

    if height <= 0 or width <= 0:
        raise ValueError("frequency grid dimensions must be positive")
    if power <= 0.0:
        raise ValueError("frequency power must be positive")
    if max_weight < 1.0:
        raise ValueError("maximum frequency weight must be at least one")
    fy = torch.fft.fftfreq(height, device=device, dtype=dtype)
    fx = torch.fft.fftfreq(width, device=device, dtype=dtype)
    fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing="ij")
    radius = torch.sqrt(fy_grid.square() + fx_grid.square())
    radius = radius / radius.max().clamp_min(torch.finfo(dtype).eps)
    weights = 1.0 + (float(max_weight) - 1.0) * radius.pow(float(power))
    return weights / weights.mean().clamp_min(torch.finfo(dtype).eps)
