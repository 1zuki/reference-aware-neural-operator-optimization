from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from src.utils.spectral import normalized_radial_frequency_weights


def horizon_weighted_mse(
    prediction,
    target,
    *,
    min_weight: float = 0.8,
    max_weight: float = 2.0,
    power: float = 1.7,
):
    if prediction.ndim < 4 or prediction.shape[1] <= 1:
        return F.mse_loss(prediction, target)
    horizon = prediction.shape[1]
    weights = torch.linspace(
        0.0, 1.0, horizon, device=prediction.device, dtype=prediction.dtype
    )
    weights = min_weight + (max_weight - min_weight) * weights.pow(power)
    squared_error = (prediction - target).square()
    per_horizon = squared_error.mean(dim=(0, 2, 3))
    return (per_horizon * weights).sum() / weights.sum().clamp_min(1e-8)


def _per_reference_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    reference_index: torch.Tensor,
    base_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    if reference_index.ndim != 1 or reference_index.shape[0] != prediction.shape[0]:
        raise ValueError(
            "reference_index must be one-dimensional and match prediction batch"
        )
    references = torch.unique(reference_index, sorted=True)
    per_reference = []
    for reference in references:
        mask = reference_index == reference
        if not bool(mask.any()):
            raise ValueError(
                "reference-aware loss requires samples for every reference"
            )
        per_reference.append(base_loss(prediction[mask], target[mask]))
    return torch.stack(per_reference)


def spectral_weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    min_weight: float = 0.8,
    max_weight: float = 2.0,
    horizon_power: float = 1.7,
    spectral_power: float = 2.0,
    spectral_max_weight: float = 4.0,
) -> torch.Tensor:
    """Weight Fourier-domain residual energy toward higher spatial frequencies."""

    if prediction.ndim != 4 or prediction.shape != target.shape:
        raise ValueError("spectral loss expects matching [B,T,H,W] tensors")
    _, horizons, height, width = prediction.shape
    error_fft = torch.fft.fft2(prediction - target, norm="ortho")
    weights = normalized_radial_frequency_weights(
        height,
        width,
        device=prediction.device,
        dtype=prediction.dtype,
        power=spectral_power,
        max_weight=spectral_max_weight,
    )
    per_horizon = (error_fft.abs().square() * weights).mean(dim=(0, 2, 3))
    if horizons <= 1:
        return per_horizon.mean()
    horizon = torch.linspace(
        0.0, 1.0, horizons, device=prediction.device, dtype=prediction.dtype
    )
    horizon_weights = min_weight + (max_weight - min_weight) * horizon.pow(
        horizon_power
    )
    return (per_horizon * horizon_weights).sum() / horizon_weights.sum().clamp_min(1e-8)


def pareto_scalarized_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    reference_index: torch.Tensor,
    base_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    alpha: float = 0.5,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Blend mean-reference loss with a smooth worst-reference loss."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("pareto alpha must be between 0 and 1")
    if temperature <= 0.0:
        raise ValueError("pareto temperature must be positive")
    losses = _per_reference_losses(prediction, target, reference_index, base_loss)
    mean_loss = losses.mean()
    smooth_worst = temperature * torch.logsumexp(losses / temperature, dim=0)
    return float(alpha) * mean_loss + (1.0 - float(alpha)) * smooth_worst


def worst_reference_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    reference_index: torch.Tensor,
    base_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Smooth loss-only robust control over numerical-reference groups."""

    if temperature <= 0.0:
        raise ValueError("worst-reference temperature must be positive")
    losses = _per_reference_losses(prediction, target, reference_index, base_loss)
    return temperature * torch.logsumexp(losses / temperature, dim=0)


def build_loss(name: str = "mse", train_cfg: dict | None = None):
    train_cfg = train_cfg or {}
    if name == "mse":
        return lambda prediction, target, reference_index=None: F.mse_loss(
            prediction, target
        )
    if name == "mae":
        return lambda prediction, target, reference_index=None: F.l1_loss(
            prediction, target
        )
    if name == "horizon_weighted_mse":
        min_weight = float(train_cfg.get("horizon_min_weight", 0.8))
        max_weight = float(train_cfg.get("horizon_max_weight", 2.0))
        power = float(train_cfg.get("horizon_power", 1.7))
        return lambda prediction, target, reference_index=None: horizon_weighted_mse(
            prediction,
            target,
            min_weight=min_weight,
            max_weight=max_weight,
            power=power,
        )
    if name == "spectral_weighted_mse":
        min_weight = float(train_cfg.get("horizon_min_weight", 0.8))
        max_weight = float(train_cfg.get("horizon_max_weight", 2.0))
        horizon_power = float(train_cfg.get("horizon_power", 1.7))
        spectral_power = float(train_cfg.get("spectral_power", 2.0))
        spectral_max_weight = float(train_cfg.get("spectral_max_weight", 4.0))
        return lambda prediction, target, reference_index=None: spectral_weighted_mse(
            prediction,
            target,
            min_weight=min_weight,
            max_weight=max_weight,
            horizon_power=horizon_power,
            spectral_power=spectral_power,
            spectral_max_weight=spectral_max_weight,
        )
    if name == "pareto_scalarized":
        base_name = str(train_cfg.get("pareto_base_loss", "horizon_weighted_mse"))
        if base_name == "pareto_scalarized":
            raise ValueError("pareto_base_loss cannot be pareto_scalarized")
        base_loss = build_loss(base_name, train_cfg)
        alpha = float(train_cfg.get("pareto_alpha", 0.5))
        temperature = float(train_cfg.get("pareto_temperature", 0.05))

        def loss(prediction, target, reference_index=None):
            if reference_index is None:
                raise ValueError("pareto_scalarized loss requires reference_index")
            return pareto_scalarized_loss(
                prediction,
                target,
                reference_index,
                base_loss,
                alpha=alpha,
                temperature=temperature,
            )

        return loss
    if name == "worst_reference":
        base_name = str(train_cfg.get("worst_reference_base_loss", "horizon_weighted_mse"))
        if base_name in {"pareto_scalarized", "worst_reference"}:
            raise ValueError("worst_reference_base_loss must be a per-reference base loss")
        base_loss = build_loss(base_name, train_cfg)
        temperature = float(train_cfg.get("worst_reference_temperature", 0.05))

        def loss(prediction, target, reference_index=None):
            if reference_index is None:
                raise ValueError("worst_reference loss requires reference_index")
            return worst_reference_loss(
                prediction,
                target,
                reference_index,
                base_loss,
                temperature=temperature,
            )

        return loss
    raise ValueError(
        "Unknown loss "
        f"{name!r}; use mse, mae, horizon_weighted_mse, spectral_weighted_mse, "
        "pareto_scalarized, or worst_reference"
    )
