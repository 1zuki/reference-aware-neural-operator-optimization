from __future__ import annotations

import torch


class MetricAccumulator:
    def __init__(self, eps: float = 1e-8):
        self.eps = float(eps)
        self.absolute_error = 0.0
        self.squared_error = 0.0
        self.target_squared = 0.0
        self.elements = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        difference = (prediction - target).detach()
        target = target.detach()
        self.absolute_error += float(difference.abs().sum().cpu())
        self.squared_error += float(difference.square().sum().cpu())
        self.target_squared += float(target.square().sum().cpu())
        self.elements += int(difference.numel())

    def compute(self) -> dict[str, float]:
        count = max(1, self.elements)
        mse = self.squared_error / count
        return {
            "mse": mse,
            "mae": self.absolute_error / count,
            "rmse": mse**0.5,
            "rel_l2": self.squared_error**0.5 / (self.target_squared**0.5 + self.eps),
        }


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
