from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from .metrics import MetricAccumulator
from .reference_gradient import ReferenceGradientBalancer


def _forward(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    return model(batch["x"], batch["reference_index"])


def _flatten_references(batch: dict[str, Any]) -> dict[str, Any]:
    x = batch["x"]
    y = batch["y"]
    if y.ndim != 5:
        raise ValueError(f"Matched targets must be [B,R,O,H,W], got {tuple(y.shape)}")
    batch_size, references = y.shape[:2]
    return {
        "x": x[:, None]
        .expand(-1, references, -1, -1, -1)
        .reshape(batch_size * references, *x.shape[1:]),
        "y": y.reshape(batch_size * references, *y.shape[2:]),
        "reference_index": torch.arange(references, device=x.device)
        .view(1, references)
        .expand(batch_size, -1)
        .reshape(-1),
    }


def _reference_gradient_step(
    model: nn.Module,
    batch: dict[str, Any],
    loss_fn: Callable[..., torch.Tensor],
    balancer: ReferenceGradientBalancer,
) -> tuple[torch.Tensor, dict[str, float], int]:
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    references = torch.unique(batch["reference_index"], sorted=True)
    if references.numel() == 0:
        raise ValueError("Reference-gradient balancing requires at least one reference")
    reference_losses: list[torch.Tensor] = []
    reference_gradients = []
    for position, reference in enumerate(references):
        mask = batch["reference_index"] == reference
        reference_loss = loss_fn(
            batch["prediction"][mask],
            batch["y"][mask],
            batch["reference_index"][mask],
        )
        if not bool(torch.isfinite(reference_loss).item()):
            raise FloatingPointError("Non-finite reference training loss")
        reference_losses.append(reference_loss)
        reference_gradients.append(
            torch.autograd.grad(
                reference_loss,
                parameters,
                retain_graph=position < references.numel() - 1,
                allow_unused=True,
            )
        )
    combined, gradient_stats = balancer.combine(
        reference_gradients, reference_losses
    )
    for parameter, gradient in zip(parameters, combined):
        parameter.grad = gradient
    return torch.stack(reference_losses).mean(), gradient_stats, int(references.numel())


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[..., torch.Tensor],
    device: torch.device,
    grad_clip: float | None = None,
    max_batches: int | None = None,
    reference_gradient_balancer: ReferenceGradientBalancer | None = None,
) -> dict[str, Any]:
    model.train()
    started = time.perf_counter()
    total_loss = 0.0
    examples = 0
    steps = 0
    backward_passes_total = 0
    gradient_stats_total: dict[str, float] = {}
    for batch_index, raw_batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        moved_batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in raw_batch.items()
        }
        batch = (
            moved_batch
            if moved_batch["y"].ndim == 4
            else _flatten_references(moved_batch)
        )
        optimizer.zero_grad(set_to_none=True)
        prediction = _forward(model, batch)
        if prediction.shape != batch["y"].shape:
            raise ValueError(
                f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(batch['y'].shape)}"
            )
        if reference_gradient_balancer is None:
            loss = loss_fn(prediction, batch["y"], batch["reference_index"])
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            backward_passes = 1
            gradient_stats = {}
        else:
            batch["prediction"] = prediction
            loss, gradient_stats, backward_passes = _reference_gradient_step(
                model,
                batch,
                loss_fn,
                reference_gradient_balancer,
            )
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite balanced training loss")
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * batch["x"].shape[0]
        examples += int(batch["x"].shape[0])
        steps += 1
        backward_passes_total += backward_passes
        for name, value in gradient_stats.items():
            gradient_stats_total[name] = gradient_stats_total.get(name, 0.0) + value
    result: dict[str, Any] = {
        "loss": total_loss / max(1, examples),
        "examples": float(examples),
        "optimizer_steps": float(steps),
        "forward_passes": float(steps),
        "backward_passes": float(backward_passes_total),
        "wall_time_s": float(time.perf_counter() - started),
    }
    if reference_gradient_balancer is not None:
        for name, value in gradient_stats_total.items():
            result[name] = value / max(1, steps)
    return result


@torch.no_grad()
def evaluate(model: nn.Module, loader, loss_fn, device: torch.device) -> dict[str, Any]:
    started = time.perf_counter()
    model.eval()
    total_loss = 0.0
    examples = 0
    global_metrics = MetricAccumulator()
    metrics_by_reference: list[MetricAccumulator] | None = None
    references = 0
    forward_passes = 0
    expected_references = int(getattr(loader.dataset, "num_references", 0))
    for raw_batch in loader:
        x = raw_batch["x"].to(device)
        y = raw_batch["y"].to(device)
        if y.ndim == 4:
            references_batch = raw_batch["reference_index"].to(device)
            prediction = model(x, references_batch)
            loss = loss_fn(prediction, y, references_batch)
            total_loss += float(loss.detach().cpu()) * x.shape[0]
            global_metrics.update(prediction, y)
            if metrics_by_reference is None:
                references = max(
                    expected_references,
                    int(references_batch.max().item()) + 1,
                )
                metrics_by_reference = [MetricAccumulator() for _ in range(references)]
            elif references_batch.numel() and int(references_batch.max().item()) >= len(
                metrics_by_reference
            ):
                metrics_by_reference.extend(
                    MetricAccumulator()
                    for _ in range(
                        int(references_batch.max().item())
                        + 1
                        - len(metrics_by_reference)
                    )
                )
                references = len(metrics_by_reference)
            for reference in range(len(metrics_by_reference)):
                mask = references_batch == reference
                if bool(mask.any()):
                    metrics_by_reference[reference].update(
                        prediction[mask], y[mask]
                    )
            examples += int(x.shape[0])
            forward_passes += 1
            continue
        if y.ndim != 5:
            raise ValueError(
                f"Matched targets must be [B,R,O,H,W], got {tuple(y.shape)}"
            )
        if metrics_by_reference is None:
            references = int(y.shape[1])
            metrics_by_reference = [MetricAccumulator() for _ in range(references)]
        if y.shape[1] != references:
            raise ValueError("Reference count changed between evaluation batches")
        for reference in range(references):
            indices = torch.full(
                (x.shape[0],), reference, device=device, dtype=torch.long
            )
            prediction = model(x, indices)
            forward_passes += 1
            target = y[:, reference]
            if prediction.shape != target.shape:
                raise ValueError(
                    f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}"
                )
            loss = loss_fn(prediction, target, indices)
            total_loss += float(loss.detach().cpu()) * x.shape[0]
            global_metrics.update(prediction, target)
            metrics_by_reference[reference].update(prediction, target)
        examples += int(x.shape[0]) * references
    if metrics_by_reference is None:
        return {"loss": float("nan")}
    metrics = global_metrics.compute()
    reference_results = []
    for reference, accumulator in enumerate(metrics_by_reference):
        reference_metrics = accumulator.compute()
        reference_results.append(reference_metrics)
        for name, value in reference_metrics.items():
            metrics[f"reference_{reference}_{name}"] = value
    for name in ("mse", "mae", "rmse", "rel_l2"):
        values = [result[name] for result in reference_results]
        metrics[f"mean_reference_{name}"] = sum(values) / len(values)
        metrics[f"worst_reference_{name}"] = max(values)
    metrics["loss"] = total_loss / max(1, examples)
    metrics["forward_passes"] = float(forward_passes)
    metrics["backward_passes"] = 0.0
    metrics["wall_time_s"] = float(time.perf_counter() - started)
    return metrics
