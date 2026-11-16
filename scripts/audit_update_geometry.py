#!/usr/bin/env python
"""Audit raw reference gradients against the next AdamW update geometry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import create_reference_loader, load_reference_dataset
from src.data.pooled_adapter import PooledReferenceRowDataset
from src.data.reference_dataset import create_parent_row_loader
from src.models import build_model
from src.training.losses import build_loss
from src.training.update_geometry import (
    adamw_update_proposals,
    pairwise_cosines,
    tensor_cosine,
    tensor_dot,
    tensor_norm,
)
from src.utils.config import load_config
from src.utils.device import resolve_device


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _checkpoint_state(payload: dict[str, Any]) -> dict[str, Any]:
    state = payload.get("model")
    if not isinstance(state, dict):
        raise TypeError("checkpoint must contain a model state mapping")
    return state


def _load_dataset_and_loader(config: dict[str, Any], batch_size: int):
    data_cfg = config["data"]
    fast_cache_dir = data_cfg.get("fast_cache_dir")
    train_cache_dir = (
        Path(fast_cache_dir) / "train" if fast_cache_dir is not None else None
    )
    if bool(data_cfg.get("parent_row_sampling", False)):
        dataset = PooledReferenceRowDataset(
            data_cfg["train_path"], fast_cache_dir=train_cache_dir
        )
        loader = create_parent_row_loader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=int(config.get("seed", 42)),
            num_workers=0,
        )
        return dataset, loader
    dataset = load_reference_dataset(
        data_cfg["train_path"], fast_cache_dir=train_cache_dir
    )
    loader = create_reference_loader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=int(config.get("seed", 42)),
        num_workers=0,
    )
    return dataset, loader


def _batch_geometry(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    batch: dict[str, Any],
    device: torch.device,
    reference_names: tuple[str, ...],
) -> dict[str, Any]:
    moved = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    if moved["y"].ndim != 4 or "reference_index" not in moved:
        raise ValueError("update audit requires independent solver-row batches")
    prediction = model(moved["x"], moved["reference_index"])
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    references = torch.unique(moved["reference_index"], sorted=True)
    if references.numel() != len(reference_names):
        raise ValueError(
            "audit batch does not contain every reference: "
            f"found={references.tolist()} expected={len(reference_names)}"
        )
    reference_losses = []
    reference_gradients = []
    for position, reference in enumerate(references):
        mask = moved["reference_index"] == reference
        loss = loss_fn(
            prediction[mask], moved["y"][mask], moved["reference_index"][mask]
        )
        reference_losses.append(float(loss.detach().cpu()))
        reference_gradients.append(
            list(
                torch.autograd.grad(
                    loss,
                    parameters,
                    retain_graph=position < references.numel() - 1,
                    allow_unused=True,
                )
            )
        )
    baseline_delta, reference_deltas = adamw_update_proposals(
        optimizer, parameters, reference_gradients
    )
    raw_norms = [tensor_norm(values) for values in reference_gradients]
    update_norms = [tensor_norm(values) for values in reference_deltas]
    base_update_norm = tensor_norm(baseline_delta)
    predicted_changes = [
        tensor_dot(values, baseline_delta) for values in reference_gradients
    ]
    before_parameters = [parameter.detach().clone() for parameter in parameters]
    with torch.no_grad():
        for parameter, delta in zip(parameters, baseline_delta):
            if delta is not None:
                parameter.add_(delta)
        updated_prediction = model(moved["x"], moved["reference_index"])
        actual_changes = []
        for reference in references:
            mask = moved["reference_index"] == reference
            updated_loss = loss_fn(
                updated_prediction[mask],
                moved["y"][mask],
                moved["reference_index"][mask],
            )
            actual_changes.append(float(updated_loss.detach().cpu()))
        actual_changes = [
            change - loss for change, loss in zip(actual_changes, reference_losses)
        ]
        for parameter, before in zip(parameters, before_parameters):
            parameter.copy_(before)
    return {
        "reference_losses": reference_losses,
        "reference_gradient_norms": raw_norms,
        "raw_pairwise_cosine": pairwise_cosines(reference_gradients),
        "reference_adam_update_norms": update_norms,
        "adam_pairwise_cosine": pairwise_cosines(reference_deltas),
        "baseline_adam_update_norm": base_update_norm,
        "baseline_update_vs_reference_gradient_cosine": [
            tensor_cosine(baseline_delta, values) for values in reference_gradients
        ],
        "baseline_predicted_reference_loss_change": predicted_changes,
        "baseline_actual_reference_loss_change": actual_changes,
        "baseline_finite_step_prediction_error": [
            actual - predicted
            for actual, predicted in zip(actual_changes, predicted_changes)
        ],
        "baseline_predicted_reference_loss_change_normalized": [
            change / max(raw_norm * base_update_norm, 1e-12)
            for change, raw_norm in zip(predicted_changes, raw_norms)
        ],
        "baseline_update_vs_reference_adam_update_cosine": [
            tensor_cosine(baseline_delta, values) for values in reference_deltas
        ],
        "reference_names": list(reference_names),
        "batch_rows": int(moved["x"].shape[0]),
    }


def _mean_vectors(rows: list[dict[str, Any]], key: str) -> list[float]:
    values = [row[key] for row in rows]
    width = len(values[0])
    return [sum(row[index] for row in values) / len(values) for index in range(width)]


def _mean_matrices(rows: list[dict[str, Any]], key: str) -> list[list[float]]:
    values = [row[key] for row in rows]
    height = len(values[0])
    width = len(values[0][0])
    return [
        [
            sum(row[row_index][column_index] for row in values) / len(values)
            for column_index in range(width)
        ]
        for row_index in range(height)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=2)
    args = parser.parse_args()
    if args.max_batches <= 0:
        raise ValueError("--max-batches must be positive")

    config = load_config(args.config)
    device = resolve_device(args.device)
    dataset, loader = _load_dataset_and_loader(
        config,
        int(args.batch_size or config["data"].get("batch_size", 8)),
    )
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint must be a mapping")
    model = build_model(
        config,
        input_channels=dataset.input_channels,
        output_channels=dataset.output_channels,
        num_references=dataset.num_references,
    ).to(device)
    model.load_state_dict(_checkpoint_state(payload))
    model.eval()
    train_cfg = config.get("train", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        betas=tuple(train_cfg.get("betas", (0.9, 0.999))),
        eps=float(train_cfg.get("eps", 1e-8)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    optimizer.load_state_dict(payload["optimizer"])
    loss_fn = build_loss(str(train_cfg.get("loss", "mse")), train_cfg)

    rows = []
    for batch_index, batch in enumerate(loader):
        if batch_index >= args.max_batches:
            break
        rows.append(
            _batch_geometry(
                model,
                optimizer,
                loss_fn,
                batch,
                device,
                tuple(dataset.reference_names),
            )
        )
    if not rows:
        raise RuntimeError("no audit batches were available")
    summary = {
        "schema_version": "update-geometry-audit.v1",
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "optimizer_steps": int(
            next(iter(optimizer.state.values()))["step"].detach().cpu().item()
        ),
        "device": str(device),
        "batches": len(rows),
        "mean": {
            "reference_gradient_norms": _mean_vectors(rows, "reference_gradient_norms"),
            "raw_pairwise_cosine": _mean_matrices(rows, "raw_pairwise_cosine"),
            "reference_adam_update_norms": _mean_vectors(
                rows, "reference_adam_update_norms"
            ),
            "adam_pairwise_cosine": _mean_matrices(rows, "adam_pairwise_cosine"),
            "baseline_adam_update_norm": sum(
                row["baseline_adam_update_norm"] for row in rows
            )
            / len(rows),
            "baseline_update_vs_reference_gradient_cosine": _mean_vectors(
                rows, "baseline_update_vs_reference_gradient_cosine"
            ),
            "baseline_predicted_reference_loss_change": _mean_vectors(
                rows, "baseline_predicted_reference_loss_change"
            ),
            "baseline_actual_reference_loss_change": _mean_vectors(
                rows, "baseline_actual_reference_loss_change"
            ),
            "baseline_finite_step_prediction_error": _mean_vectors(
                rows, "baseline_finite_step_prediction_error"
            ),
            "baseline_predicted_reference_loss_change_normalized": _mean_vectors(
                rows, "baseline_predicted_reference_loss_change_normalized"
            ),
            "baseline_update_vs_reference_adam_update_cosine": _mean_vectors(
                rows, "baseline_update_vs_reference_adam_update_cosine"
            ),
        },
        "per_batch": rows,
        "reference_names": list(dataset.reference_names),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["mean"], indent=2))
    print(f"[update-geometry-audit] wrote {args.output}")


if __name__ == "__main__":
    main()
