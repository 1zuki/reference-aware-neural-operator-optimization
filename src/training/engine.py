from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from .metrics import compute_metrics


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
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    examples = 0
    steps = 0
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
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * batch["x"].shape[0]
        examples += int(batch["x"].shape[0])
        steps += 1
    return {
        "loss": total_loss / max(1, examples),
        "examples": float(examples),
        "optimizer_steps": float(steps),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, loss_fn, device: torch.device
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    examples = 0
    predictions_by_reference: list[list[torch.Tensor]] | None = None
    targets_by_reference: list[list[torch.Tensor]] | None = None
    references = 0
    for raw_batch in loader:
        x = raw_batch["x"].to(device)
        y = raw_batch["y"].to(device)
        if y.ndim != 5:
            raise ValueError(
                f"Matched targets must be [B,R,O,H,W], got {tuple(y.shape)}"
            )
        if predictions_by_reference is None:
            references = int(y.shape[1])
            predictions_by_reference = [[] for _ in range(references)]
            targets_by_reference = [[] for _ in range(references)]
        if y.shape[1] != references:
            raise ValueError("Reference count changed between evaluation batches")
        for reference in range(references):
            indices = torch.full(
                (x.shape[0],), reference, device=device, dtype=torch.long
            )
            prediction = model(x, indices)
            target = y[:, reference]
            if prediction.shape != target.shape:
                raise ValueError(
                    f"Prediction/target mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}"
                )
            loss = loss_fn(prediction, target)
            total_loss += float(loss.detach().cpu()) * x.shape[0]
            predictions_by_reference[reference].append(prediction.detach().cpu())
            targets_by_reference[reference].append(target.detach().cpu())
        examples += int(x.shape[0]) * references
    if not predictions_by_reference or not targets_by_reference:
        return {"loss": float("nan")}
    all_predictions = torch.cat(
        [value for group in predictions_by_reference for value in group]
    )
    all_targets = torch.cat(
        [value for group in targets_by_reference for value in group]
    )
    metrics = compute_metrics(all_predictions, all_targets)
    for reference, (predictions, target_values) in enumerate(
        zip(predictions_by_reference, targets_by_reference)
    ):
        reference_metrics = compute_metrics(
            torch.cat(predictions), torch.cat(target_values)
        )
        for name, value in reference_metrics.items():
            metrics[f"reference_{reference}_{name}"] = value
    metrics["loss"] = total_loss / max(1, examples)
    return metrics
