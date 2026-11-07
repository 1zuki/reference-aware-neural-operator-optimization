from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from .metrics import MetricAccumulator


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


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    grad_clip: float | None = None,
    max_batches: int | None = None,
    optimizer_step: Callable[[nn.Module, torch.optim.Optimizer], dict[str, Any] | None]
    | None = None,
    optimizer_diagnostic_every: int = 25,
) -> dict[str, Any]:
    if optimizer_diagnostic_every <= 0:
        raise ValueError("optimizer_diagnostic_every must be positive")
    model.train()
    started = time.perf_counter()
    total_loss = 0.0
    examples = 0
    steps = 0
    update_diagnostics: list[dict[str, Any]] = []
    optimizer_diagnostic_wall_time_s = 0.0
    for batch_index, raw_batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = _flatten_references(
            {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in raw_batch.items()
            }
        )
        optimizer.zero_grad(set_to_none=True)
        prediction = _forward(model, batch)
        if prediction.shape != batch["y"].shape:
            raise ValueError(
                f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(batch['y'].shape)}"
            )
        loss = loss_fn(prediction, batch["y"])
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if optimizer_step is not None and (steps + 1) % optimizer_diagnostic_every == 0:
            diagnostic_started = time.perf_counter()
            update = optimizer_step(model, optimizer)
            optimizer_diagnostic_wall_time_s += time.perf_counter() - diagnostic_started
        else:
            optimizer.step()
            update = None
        if update is not None:
            update_diagnostics.append(update)
        total_loss += float(loss.detach().cpu()) * batch["x"].shape[0]
        examples += int(batch["x"].shape[0])
        steps += 1
    result: dict[str, Any] = {
        "loss": total_loss / max(1, examples),
        "examples": float(examples),
        "optimizer_steps": float(steps),
        "forward_passes": float(steps),
        "backward_passes": float(steps),
        "wall_time_s": float(time.perf_counter() - started),
        "optimizer_diagnostic_count": float(len(update_diagnostics)),
        "optimizer_diagnostic_wall_time_s": optimizer_diagnostic_wall_time_s,
    }
    if update_diagnostics:
        numeric_keys = tuple(
            key
            for key, value in update_diagnostics[0].items()
            if isinstance(value, (int, float))
            and key not in {"parameter_count", "parameter_tensors"}
        )
        result["update_diagnostics"] = {
            "count": len(update_diagnostics),
            "parameter_count": update_diagnostics[-1]["parameter_count"],
            "parameter_tensors": update_diagnostics[-1]["parameter_tensors"],
            **{
                f"{key}_mean": sum(float(item[key]) for item in update_diagnostics)
                / len(update_diagnostics)
                for key in numeric_keys
            },
            **{
                f"{key}_max": max(float(item[key]) for item in update_diagnostics)
                for key in numeric_keys
            },
        }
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
    for raw_batch in loader:
        x = raw_batch["x"].to(device)
        y = raw_batch["y"].to(device)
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
            loss = loss_fn(prediction, target)
            total_loss += float(loss.detach().cpu()) * x.shape[0]
            global_metrics.update(prediction, target)
            metrics_by_reference[reference].update(prediction, target)
        examples += int(x.shape[0]) * references
    if metrics_by_reference is None:
        return {"loss": float("nan")}
    metrics = global_metrics.compute()
    for reference, accumulator in enumerate(metrics_by_reference):
        for name, value in accumulator.compute().items():
            metrics[f"reference_{reference}_{name}"] = value
    metrics["loss"] = total_loss / max(1, examples)
    metrics["forward_passes"] = float(forward_passes)
    metrics["backward_passes"] = 0.0
    metrics["wall_time_s"] = float(time.perf_counter() - started)
    return metrics
