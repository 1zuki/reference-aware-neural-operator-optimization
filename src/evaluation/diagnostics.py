from __future__ import annotations

import platform
from collections.abc import Iterable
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
        if (parameter.requires_grad or not trainable_only)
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
        "forward_passes": num_references,
        "backward_passes": num_references,
    }


def _real_vector(value: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(value):
        return torch.view_as_real(value).reshape(-1)
    return value.reshape(-1)


def _adamw_candidate_deltas(
    model: nn.Module, optimizer: torch.optim.AdamW
) -> dict[str, torch.Tensor]:
    candidates: dict[str, torch.Tensor] = {}
    parameter_names = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    for group in optimizer.param_groups:
        beta1, beta2 = group["betas"]
        lr = float(group["lr"])
        eps = float(group["eps"])
        weight_decay = float(group["weight_decay"])
        maximize = bool(group.get("maximize", False))
        amsgrad = bool(group.get("amsgrad", False))
        for parameter in group["params"]:
            if parameter.grad is None:
                continue
            if parameter.grad.is_sparse:
                raise ValueError(
                    "AdamW update diagnostics do not support sparse gradients"
                )
            state = optimizer.state.get(parameter, {})
            step_value = state.get("step", 0)
            step = (
                int(step_value.item()) + 1
                if torch.is_tensor(step_value)
                else int(step_value) + 1
            )
            gradient = parameter.grad.detach()
            if maximize:
                gradient = -gradient
            exp_avg = state.get("exp_avg", torch.zeros_like(parameter))
            exp_avg_sq = state.get("exp_avg_sq", torch.zeros_like(parameter))
            if torch.is_complex(parameter):
                gradient_view = torch.view_as_real(gradient)
                exp_avg_view = torch.view_as_real(exp_avg)
                exp_avg_sq_view = torch.view_as_real(exp_avg_sq)
                next_exp_avg = exp_avg_view.lerp(gradient_view, 1.0 - beta1)
                next_exp_avg_sq = exp_avg_sq_view * beta2 + gradient_view.square() * (
                    1.0 - beta2
                )
                if amsgrad:
                    maximum = state.get("max_exp_avg_sq", torch.zeros_like(parameter))
                    maximum_view = torch.view_as_real(maximum)
                    next_exp_avg_sq = torch.maximum(maximum_view, next_exp_avg_sq)
                denominator = next_exp_avg_sq.sqrt() / (1.0 - beta2**step) ** 0.5
                denominator = denominator.add(eps)
                adaptive = torch.view_as_complex(
                    (
                        -lr / (1.0 - beta1**step) * next_exp_avg / denominator
                    ).contiguous()
                )
            else:
                next_exp_avg = exp_avg.lerp(gradient, 1.0 - beta1)
                next_exp_avg_sq = exp_avg_sq * beta2 + gradient.square() * (1.0 - beta2)
                if amsgrad:
                    maximum = state.get("max_exp_avg_sq", torch.zeros_like(parameter))
                    next_exp_avg_sq = torch.maximum(maximum, next_exp_avg_sq)
                denominator = next_exp_avg_sq.sqrt() / (1.0 - beta2**step) ** 0.5
                denominator = denominator.add(eps)
                adaptive = -lr / (1.0 - beta1**step) * next_exp_avg / denominator
            updated = parameter.detach() * (1.0 - lr * weight_decay) + adaptive
            candidates[parameter_names[id(parameter)]] = updated - parameter.detach()
    return candidates


def adamw_step_with_diagnostics(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, float | int | str]:
    """Apply AdamW and compare its predicted update with the realized update."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("AdamW update diagnostics require torch.optim.AdamW")
    candidate_deltas = _adamw_candidate_deltas(model, optimizer)
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name in candidate_deltas
    }
    optimizer.step()
    first_parameter = next(iter(candidate_deltas))
    device = candidate_deltas[first_parameter].device
    candidate_squared = torch.zeros((), device=device)
    applied_squared = torch.zeros((), device=device)
    difference_squared = torch.zeros((), device=device)
    dot = torch.zeros((), device=device)
    for name, candidate in candidate_deltas.items():
        applied = model.get_parameter(name).detach() - before[name]
        candidate_values = _real_vector(candidate)
        applied_values = _real_vector(applied)
        candidate_squared += candidate_values.square().sum()
        applied_squared += applied_values.square().sum()
        difference_squared += (candidate_values - applied_values).square().sum()
        dot += candidate_values @ applied_values
    candidate_norm = candidate_squared.sqrt()
    applied_norm = applied_squared.sqrt()
    difference_norm = difference_squared.sqrt()
    cosine = dot / (candidate_norm * applied_norm).clamp_min(1e-12)
    return {
        "optimizer": "AdamW",
        "parameter_count": sum(
            model.get_parameter(name).numel() for name in candidate_deltas
        ),
        "parameter_tensors": len(candidate_deltas),
        "candidate_update_norm": float(candidate_norm.detach().cpu()),
        "applied_update_norm": float(applied_norm.detach().cpu()),
        "candidate_applied_cosine": float(cosine.detach().cpu()),
        "candidate_applied_l2_error": float(difference_norm.detach().cpu()),
        "candidate_applied_relative_l2_error": float(
            (difference_norm / candidate_norm.clamp_min(1e-12)).detach().cpu()
        ),
    }


def directed_update_effects(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    loss_fn,
    step_size: float = 1e-3,
    parameter_names: Iterable[str] | None = None,
) -> dict[str, Any]:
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
        "forward_passes": references * (references + 2),
        "backward_passes": references,
    }
