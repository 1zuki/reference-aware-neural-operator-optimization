from __future__ import annotations

import torch


def compute_metrics(
    prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8
) -> dict[str, float]:
    error = prediction - target
    return {
        "mse": float(torch.mean(error.square()).detach().cpu()),
        "mae": float(error.abs().mean().detach().cpu()),
        "rmse": float(torch.sqrt(error.square().mean()).detach().cpu()),
        "rel_l2": float(
            (torch.linalg.vector_norm(error) / (torch.linalg.vector_norm(target) + eps))
            .detach()
            .cpu()
        ),
    }
