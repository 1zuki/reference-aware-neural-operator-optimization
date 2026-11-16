from __future__ import annotations

import platform
from typing import Any

import torch
from torch import nn

try:
    import resource
except ImportError:
    resource = None


def parameter_count(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad or not trainable_only
    )


def parameter_memory_bytes(model: nn.Module) -> int:
    return sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )


def optimizer_state_memory_bytes(optimizer: torch.optim.Optimizer) -> int:
    return sum(
        value.numel() * value.element_size()
        for state in optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    )


def reset_peak_memory_stats(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def memory_metrics(device: torch.device) -> dict[str, int | None]:
    peak_rss_bytes = None
    if resource is not None:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_bytes = (
            int(peak_rss) if platform.system() == "Darwin" else int(peak_rss) * 1024
        )
    metrics: dict[str, int | None] = {
        "process_peak_rss_bytes": peak_rss_bytes,
        "cuda_peak_memory_allocated_bytes": None,
        "cuda_peak_memory_reserved_bytes": None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        metrics.update(
            {
                "cuda_peak_memory_allocated_bytes": int(
                    torch.cuda.max_memory_allocated(device)
                ),
                "cuda_peak_memory_reserved_bytes": int(
                    torch.cuda.max_memory_reserved(device)
                ),
            }
        )
    return metrics


def disagreement_metrics(
    targets: torch.Tensor, eps: float = 1e-8
) -> dict[str, torch.Tensor]:
    """Compute pairwise absolute and normalized disagreement for [B,R,T,H,W]."""

    if targets.ndim != 5:
        raise ValueError(f"targets must be [B,R,T,H,W], got {tuple(targets.shape)}")
    pairwise_abs: list[torch.Tensor] = []
    pairwise_relative: list[torch.Tensor] = []
    for left in range(targets.shape[1]):
        for right in range(left + 1, targets.shape[1]):
            difference = targets[:, left] - targets[:, right]
            absolute = torch.sqrt(difference.square().mean(dim=(2, 3)))
            denominator = torch.sqrt(
                (
                    targets[:, left].square().mean(dim=(2, 3))
                    + targets[:, right].square().mean(dim=(2, 3))
                )
                / 2.0
            )
            pairwise_abs.append(absolute)
            pairwise_relative.append(absolute / denominator.clamp_min(eps))
    if not pairwise_abs:
        empty = targets.new_empty((targets.shape[0], 0, targets.shape[2]))
        return {"absolute": empty, "relative": empty}
    return {
        "absolute": torch.stack(pairwise_abs, dim=1).mean(dim=1),
        "relative": torch.stack(pairwise_relative, dim=1).mean(dim=1),
    }


def jsonable_metrics(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): jsonable_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable_metrics(item) for item in value]
    return value
