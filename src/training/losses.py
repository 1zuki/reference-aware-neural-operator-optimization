from __future__ import annotations

import torch
import torch.nn.functional as F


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


def build_loss(name: str = "mse", train_cfg: dict | None = None):
    train_cfg = train_cfg or {}
    if name == "mse":
        return lambda prediction, target: F.mse_loss(prediction, target)
    if name == "mae":
        return lambda prediction, target: F.l1_loss(prediction, target)
    if name == "horizon_weighted_mse":
        min_weight = float(train_cfg.get("horizon_min_weight", 0.8))
        max_weight = float(train_cfg.get("horizon_max_weight", 2.0))
        power = float(train_cfg.get("horizon_power", 1.7))
        return lambda prediction, target: horizon_weighted_mse(
            prediction,
            target,
            min_weight=min_weight,
            max_weight=max_weight,
            power=power,
        )
    raise ValueError(f"Unknown loss {name!r}; use mse, mae, or horizon_weighted_mse")
