from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.data import create_reference_loader, load_reference_dataset
from src.evaluation.diagnostics import (
    collect_gradient_diagnostics,
    directed_update_effects,
    disagreement_metrics,
    parameter_count,
)
from src.models import build_model
from src.training.engine import evaluate, train_one_epoch
from src.training.losses import build_loss
from src.utils.config import save_config
from src.utils.device import hardware_info


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def run_training(cfg: dict[str, Any], device: torch.device) -> Path:
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    output_dir = Path(cfg.get("output_dir", "experiments/default"))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty run directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config.yaml")

    train_dataset = load_reference_dataset(data_cfg["train_path"])
    val_dataset = load_reference_dataset(data_cfg["val_path"])
    if train_dataset.reference_names != val_dataset.reference_names:
        raise ValueError("Train and validation reference rosters differ")
    train_loader = create_reference_loader(
        train_dataset,
        int(data_cfg.get("batch_size", 8)),
        shuffle=True,
        seed=int(cfg.get("seed", 42)),
        num_workers=int(data_cfg.get("num_workers", 0)),
    )
    val_loader = create_reference_loader(
        val_dataset,
        int(data_cfg.get("batch_size", 8)),
        shuffle=False,
        seed=int(cfg.get("seed", 42)),
        num_workers=int(data_cfg.get("num_workers", 0)),
    )
    probe_loader = create_reference_loader(
        train_dataset,
        int(data_cfg.get("diagnostic_batch_size", data_cfg.get("batch_size", 8))),
        shuffle=False,
        seed=int(cfg.get("seed", 42)),
        num_workers=0,
    )
    model = build_model(
        cfg,
        input_channels=train_dataset.input_channels,
        output_channels=train_dataset.output_channels,
        num_references=train_dataset.num_references,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-6)),
    )
    scheduler = None
    if str(train_cfg.get("scheduler", "none")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(train_cfg.get("epochs", 5))),
            eta_min=float(train_cfg.get("min_lr", 1e-5)),
        )
    loss_fn = build_loss(str(train_cfg.get("loss", "mse")), train_cfg)
    history: list[dict[str, Any]] = []
    checkpoint_metric = str(train_cfg.get("checkpoint_metric", "val_rel_l2"))
    early_cfg = train_cfg.get("early_stopping", {})
    patience = int(early_cfg.get("patience", 10))
    min_delta = float(early_cfg.get("min_delta", 0.0))
    best_value = float("inf")
    stale_epochs = 0
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    diagnostics_path = output_dir / "diagnostics.jsonl"
    with diagnostics_path.open("w", encoding="utf-8") as diagnostics:
        diagnostics.write(
            json.dumps(
                _jsonable(
                    {
                        "kind": "run_metadata",
                        "device": hardware_info(device),
                        "reference_names": list(train_dataset.reference_names),
                        "parameter_count": parameter_count(model),
                        "train_samples": len(train_dataset),
                        "val_samples": len(val_dataset),
                        "diagnostic_probe_split": "train",
                        "diagnostic_probe_scenarios": min(
                            int(
                                data_cfg.get(
                                    "diagnostic_batch_size",
                                    data_cfg.get("batch_size", 8),
                                )
                            ),
                            len(train_dataset),
                        ),
                    }
                ),
                sort_keys=True,
            )
            + "\n"
        )
        for epoch in range(1, int(train_cfg.get("epochs", 5)) + 1):
            train_metrics = train_one_epoch(
                model,
                train_loader,
                optimizer,
                loss_fn,
                device,
                grad_clip=train_cfg.get("grad_clip"),
                max_batches=train_cfg.get("max_train_batches"),
            )
            val_metrics = evaluate(model, val_loader, loss_fn, device)
            row = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            batch = next(iter(probe_loader))
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            shared_names = (
                model.shared_parameter_names()
                if hasattr(model, "shared_parameter_names")
                else ()
            )
            diag = {
                "epoch": epoch,
                "disagreement": disagreement_metrics(y),
                "gradient": (
                    collect_gradient_diagnostics(
                        model,
                        x,
                        y,
                        loss_fn,
                        train_dataset.num_references,
                        shared_parameter_names=shared_names,
                    )
                    if shared_names
                    else {"status": "not_applicable_no_shared_parameters"}
                ),
                "directed_update_effects": directed_update_effects(
                    model,
                    x,
                    y,
                    loss_fn,
                    step_size=float(train_cfg.get("diagnostic_step_size", 1e-3)),
                ),
            }
            if isinstance(diag.get("gradient"), dict):
                diag["gradient"].pop("gradients", None)
            diagnostics.write(json.dumps(_jsonable(diag), sort_keys=True) + "\n")
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "metrics": row,
                "config": cfg,
            }
            torch.save(checkpoint, checkpoint_dir / "last.pt")
            metric_value = float(val_metrics[checkpoint_metric.removeprefix("val_")])
            if metric_value < best_value - min_delta:
                best_value = metric_value
                stale_epochs = 0
                torch.save(checkpoint, output_dir / "best.pt")
            else:
                stale_epochs += 1
            if scheduler is not None:
                scheduler.step()
            if stale_epochs >= patience:
                break

    (output_dir / "history.json").write_text(
        json.dumps(_jsonable(history), indent=2) + "\n", encoding="utf-8"
    )
    return output_dir
