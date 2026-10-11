from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn


def parameter_count(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if (parameter.requires_grad or not trainable_only)
    )


def disagreement_metrics(
    targets: torch.Tensor, eps: float = 1e-8
) -> dict[str, torch.Tensor]:
    """Compute pairwise absolute and normalized disagreement for [B,R,O,H,W]."""
    if targets.ndim != 5:
        raise ValueError(f"targets must be [B,R,O,H,W], got {tuple(targets.shape)}")
    pairwise_abs: list[torch.Tensor] = []
    pairwise_relative: list[torch.Tensor] = []
    for left in range(targets.shape[1]):
        for right in range(left + 1, targets.shape[1]):
            difference = targets[:, left] - targets[:, right]
            pairwise_abs.append(torch.sqrt(difference.square().mean(dim=(1, 2, 3))))
            denominator = torch.sqrt(
                (
                    targets[:, left].square().mean(dim=(1, 2, 3))
                    + targets[:, right].square().mean(dim=(1, 2, 3))
                )
                / 2.0
            )
            pairwise_relative.append(pairwise_abs[-1] / denominator.clamp_min(eps))
    if not pairwise_abs:
        empty = targets.new_empty((targets.shape[0], 0))
        return {"absolute": empty, "relative": empty}
    return {
        "absolute": torch.stack(pairwise_abs, dim=1),
        "relative": torch.stack(pairwise_relative, dim=1),
    }


def _named_shared_parameters(
    model: nn.Module, shared_parameter_names: Iterable[str] | None = None
):
    allowed = None if shared_parameter_names is None else set(shared_parameter_names)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (allowed is None or name in allowed):
            yield name, parameter


def _gradient_vector(
    model: nn.Module, shared_parameter_names: Iterable[str] | None = None
) -> torch.Tensor:
    values = []
    for _, parameter in _named_shared_parameters(model, shared_parameter_names):
        if parameter.grad is None:
            gradient = torch.zeros_like(parameter)
        else:
            gradient = parameter.grad.detach()
        if torch.is_complex(gradient):
            gradient = torch.view_as_real(gradient).reshape(-1)
        else:
            gradient = gradient.reshape(-1)
        values.append(gradient)
    if not values:
        return torch.empty(0)
    return torch.cat(values)


def collect_gradient_diagnostics(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    loss_fn,
    num_references: int,
    shared_parameter_names: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Measure per-reference gradient norms and cosine similarities on one batch."""
    if targets.ndim != 5 or targets.shape[1] != num_references:
        raise ValueError("targets must have one slice per configured reference")
    if shared_parameter_names is None and hasattr(model, "shared_parameter_names"):
        shared_parameter_names = model.shared_parameter_names()
    gradients: list[torch.Tensor] = []
    parameter_gradients: list[dict[str, torch.Tensor]] = []
    losses: list[float] = []
    for reference in range(num_references):
        model.zero_grad(set_to_none=True)
        reference_index = torch.full(
            (inputs.shape[0],), reference, device=inputs.device, dtype=torch.long
        )
        prediction = model(inputs, reference_index)
        loss = loss_fn(prediction, targets[:, reference])
        loss.backward()
        gradients.append(_gradient_vector(model, shared_parameter_names))
        parameter_gradients.append(
            {
                name: parameter.grad.detach().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
        )
        losses.append(float(loss.detach().cpu()))
    if any(gradient.numel() == 0 for gradient in gradients):
        raise ValueError(
            "Model has no genuinely shared parameters for gradient geometry"
        )
    matrix = torch.stack(gradients)
    norms = torch.linalg.vector_norm(matrix, dim=1)
    cosine = matrix @ matrix.T
    cosine = cosine / (norms[:, None] * norms[None, :]).clamp_min(1e-8)
    return {
        "losses": losses,
        "gradient_norms": norms.detach().cpu().tolist(),
        "pairwise_cosine": cosine.detach().cpu().tolist(),
        "per_reference_parameter_norms": [
            float(
                torch.sqrt(
                    sum(
                        value.abs().square().sum()
                        for value in gradients_for_reference.values()
                    )
                )
                .detach()
                .cpu()
            )
            for gradients_for_reference in parameter_gradients
        ],
    }


def directed_update_effects(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    loss_fn,
    step_size: float = 1e-3,
    parameter_names: Iterable[str] | None = None,
) -> dict[str, list[list[float]]]:
    """Evaluate finite-step directed effects on a declared parameter block."""
    if targets.ndim != 5:
        raise ValueError("targets must be [B,R,O,H,W]")
    references = targets.shape[1]
    if parameter_names is None and hasattr(model, "shared_parameter_names"):
        parameter_names = model.shared_parameter_names()
    selected_names = set(parameter_names or ())
    if not selected_names:
        return {"status": "not_applicable_no_shared_parameters"}
    originals = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    gradients: list[dict[str, torch.Tensor]] = []
    for source in range(references):
        model.zero_grad(set_to_none=True)
        indices = torch.full(
            (inputs.shape[0],), source, device=inputs.device, dtype=torch.long
        )
        loss = loss_fn(model(inputs, indices), targets[:, source])
        loss.backward()
        gradients.append(
            {
                name: parameter.grad.detach().clone()
                for name, parameter in model.named_parameters()
                if name in selected_names and parameter.grad is not None
            }
        )

    baseline = [0.0 for _ in range(references)]
    for target_index in range(references):
        with torch.no_grad():
            indices = torch.full(
                (inputs.shape[0],), target_index, device=inputs.device, dtype=torch.long
            )
            baseline[target_index] = float(
                loss_fn(model(inputs, indices), targets[:, target_index]).detach().cpu()
            )

    effects = [[0.0 for _ in range(references)] for _ in range(references)]
    for source in range(references):
        norm = torch.sqrt(
            sum(value.abs().square().sum() for value in gradients[source].values())
        ).clamp_min(1e-8)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in gradients[source]:
                    parameter.copy_(
                        originals[name] - step_size * gradients[source][name] / norm
                    )
        for target_index in range(references):
            with torch.no_grad():
                indices = torch.full(
                    (inputs.shape[0],),
                    target_index,
                    device=inputs.device,
                    dtype=torch.long,
                )
                before = loss_fn(model(inputs, indices), targets[:, target_index])
            effects[source][target_index] = (
                float(before.detach().cpu()) - baseline[target_index]
            )
        with torch.no_grad():
            for name in selected_names:
                model.get_parameter(name).copy_(originals[name])
    return {
        "baseline_losses": baseline,
        "loss_change_after_source_update": effects,
        "step_size": float(step_size),
    }
