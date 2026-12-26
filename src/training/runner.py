from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.data import create_reference_loader, load_reference_dataset
from src.data.pooled_adapter import (
    PooledReferenceRowDataset,
    PooledReferenceRowSubsetDataset,
)
from src.data.reference_dataset import create_parent_row_loader
from src.evaluation.diagnostics import (
    disagreement_metrics,
    memory_metrics,
    optimizer_state_memory_bytes,
    parameter_count,
    parameter_memory_bytes,
    reset_peak_memory_stats,
)
from src.models import build_model
from src.training.cagrad import CAGrad
from src.training.engine import evaluate, train_one_epoch
from src.training.losses import build_loss
from src.training.published_gradients import MAdam, build_gradient_policy
from src.training.reference_gradient import ReferenceGradientBalancer
from src.training.update_geometry import (
    FiniteStepWorstReferenceProposalBlend,
    HorizonAwareFiniteStepWorstReferenceProposalBlend,
    ReferenceAwareAdamW,
    SoftReferenceUpdateAlignment,
    WorstReferenceProposalBlend,
)
from src.utils.config import save_config
from src.utils.device import hardware_info
from src.utils.io import atomic_write, atomic_write_text


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _load_json_history(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"Training history must be a list of mappings: {path}")
    return value


def _checkpoint_metric_value(row: Mapping[str, Any], metric: str) -> float:
    metric_name = metric.removeprefix("val_")
    value = row.get("val", {}).get(metric_name)
    if value is None:
        raise KeyError(f"Checkpoint metric {metric!r} is missing from training row")
    return float(value)


def _recover_history_from_diagnostics(
    diagnostics_path: Path,
    checkpoint: Mapping[str, Any],
    best_checkpoint: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not diagnostics_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    last_metrics = checkpoint.get("metrics")
    best_metrics = best_checkpoint.get("metrics") if best_checkpoint else None
    last_epoch = int(checkpoint.get("epoch", -1))
    best_epoch = int(best_checkpoint.get("epoch", -1)) if best_checkpoint else -1
    for line in diagnostics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if value.get("kind") == "run_metadata" or "epoch" not in value:
            continue
        epoch = int(value["epoch"])
        metrics = best_metrics if epoch == best_epoch else None
        if epoch == last_epoch:
            metrics = last_metrics
        if not isinstance(metrics, Mapping):
            metrics = {}
        rows.append(
            {
                "epoch": epoch,
                "train": value.get("train", {}),
                "val": value.get("val", {}),
                "resources": value.get("resources", {}),
                "lr": float(metrics.get("lr", 0.0)),
            }
        )
    rows.sort(key=lambda row: int(row["epoch"]))
    return rows


def _resume_config(cfg: dict[str, Any], saved: Any) -> None:
    if not isinstance(saved, Mapping):
        return
    current = deepcopy(cfg)
    previous = deepcopy(dict(saved))
    for value in (current, previous):
        value.pop("device", None)
        value.pop("output_dir", None)
        value.pop("init_checkpoint", None)
        value.get("train", {}).pop("epochs", None)
        value.get("data", {}).pop("num_workers", None)
        value.get("data", {}).pop("persistent_workers", None)
        value.get("data", {}).pop("fast_cache_dir", None)
    if current != previous:
        raise ValueError(
            "Resume configuration differs from the checkpoint scientific contract"
        )


def _checkpoint_model_state(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("model", "model_state"):
        state = payload.get(key)
        if isinstance(state, Mapping):
            return state
    raise ValueError("Initialization checkpoint does not contain model weights")


def _parent_fno_state(state: Mapping[str, Any]) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for key, value in state.items():
        if key.startswith(("lift.", "blocks.")):
            mapped[f"backbone.{key}"] = value
        elif key.startswith("proj1."):
            mapped[f"projection.0.{key.removeprefix('proj1.')}"] = value
        elif key.startswith("proj2."):
            mapped[f"projection.2.{key.removeprefix('proj2.')}"] = value
        else:
            mapped[key] = value
    return mapped


def _load_initial_checkpoint(model: torch.nn.Module, path: str | Path) -> None:
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Invalid initialization checkpoint: {checkpoint_path}")
    state = _checkpoint_model_state(payload)
    try:
        model.load_state_dict(state)
    except RuntimeError as direct_error:
        try:
            model.load_state_dict(_parent_fno_state(state))
        except RuntimeError as mapped_error:
            raise ValueError(
                "Initialization checkpoint is incompatible with the configured model: "
                f"{checkpoint_path}\nDirect load: {direct_error}\nMapped load: {mapped_error}"
            ) from mapped_error


def _set_loader_epoch(loader: Any, epoch: int) -> None:
    for sampler in (
        getattr(loader, "batch_sampler", None),
        getattr(loader, "sampler", None),
    ):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(int(epoch))


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    atomic_write_text(path, json.dumps(_jsonable(history), indent=2) + "\n")


def _write_run_status(path: Path, status: str, **extra: Any) -> None:
    payload = {
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    atomic_write_text(path, json.dumps(_jsonable(payload), sort_keys=True) + "\n")


def run_training(
    cfg: dict[str, Any],
    device: torch.device,
    resume_path: str | Path | None = None,
) -> Path:
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    output_dir = Path(cfg.get("output_dir", "experiments/default"))
    resume = resume_path is not None
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(
            f"Refusing to overwrite non-empty run directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "run_status.json"
    checkpoint_path = output_dir / "checkpoints/last.pt"
    if resume:
        requested_checkpoint = Path(resume_path)
        if requested_checkpoint.resolve() != checkpoint_path.resolve():
            raise ValueError(
                f"Resume must use this run's checkpoints/last.pt: {checkpoint_path}"
            )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        if not isinstance(checkpoint, Mapping):
            raise TypeError(f"Invalid training checkpoint: {checkpoint_path}")
        _resume_config(cfg, checkpoint.get("config"))
    else:
        checkpoint = None
    _write_run_status(
        status_path,
        "running",
        resumed=resume,
        resume_checkpoint=str(checkpoint_path) if resume else None,
    )
    save_config(cfg, output_dir / "config.yaml")

    fast_cache_dir = data_cfg.get("fast_cache_dir")
    train_cache_dir = (
        Path(fast_cache_dir) / "train" if fast_cache_dir is not None else None
    )
    val_cache_dir = Path(fast_cache_dir) / "val" if fast_cache_dir is not None else None
    parent_row_sampling = bool(data_cfg.get("parent_row_sampling", False))
    if parent_row_sampling:
        reference_subset = data_cfg.get("reference_subset")
        row_dataset = (
            PooledReferenceRowSubsetDataset
            if reference_subset is not None
            else PooledReferenceRowDataset
        )
        subset_kwargs = (
            {"reference_names": tuple(str(value) for value in reference_subset)}
            if reference_subset is not None
            else {}
        )
        train_dataset = row_dataset(
            data_cfg["train_path"],
            fast_cache_dir=train_cache_dir,
            **subset_kwargs,
        )
        val_dataset = row_dataset(
            data_cfg["val_path"],
            fast_cache_dir=val_cache_dir,
            **subset_kwargs,
        )
    else:
        train_dataset = load_reference_dataset(
            data_cfg["train_path"], fast_cache_dir=train_cache_dir
        )
        val_dataset = load_reference_dataset(
            data_cfg["val_path"], fast_cache_dir=val_cache_dir
        )
    persistent_workers = bool(data_cfg.get("persistent_workers", False))
    if train_dataset.reference_names != val_dataset.reference_names:
        raise ValueError("Train and validation reference rosters differ")
    loader_factory = (
        create_parent_row_loader if parent_row_sampling else create_reference_loader
    )
    train_loader = loader_factory(
        train_dataset,
        int(data_cfg.get("batch_size", 8)),
        shuffle=True,
        seed=int(cfg.get("seed", 42)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        persistent_workers=persistent_workers,
    )
    val_loader = loader_factory(
        val_dataset,
        int(data_cfg.get("batch_size", 8)),
        shuffle=False,
        seed=int(cfg.get("seed", 42)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        persistent_workers=persistent_workers,
    )
    probe_dataset = train_dataset
    probe_loader = create_reference_loader(
        probe_dataset,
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
    if checkpoint is None and cfg.get("init_checkpoint"):
        _load_initial_checkpoint(model, cfg["init_checkpoint"])
    initial_model_sha256 = (
        checkpoint.get("initial_model_sha256") if checkpoint else None
    )
    if checkpoint is None and train_cfg.get("record_initial_state", False):
        digest = hashlib.sha256()
        for name, value in model.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        initial_model_sha256 = digest.hexdigest()
    reference_update_cfg = train_cfg.get("reference_update_alignment", {})
    update_alignment_enabled = isinstance(reference_update_cfg, Mapping) and bool(
        reference_update_cfg.get("enabled", False)
    )
    optimizer_class = (
        ReferenceAwareAdamW if update_alignment_enabled else torch.optim.AdamW
    )
    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if optimizer_name not in {"adam", "adamw"}:
        raise ValueError(f"Unsupported base optimizer: {optimizer_name}")
    if optimizer_name == "adam":
        if update_alignment_enabled:
            raise ValueError("Historical update-alignment policies require AdamW")
        optimizer_class = torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        betas=tuple(train_cfg.get("betas", (0.9, 0.999))),
        eps=float(train_cfg.get("eps", 1e-8)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-6)),
    )
    scheduler = None
    if str(train_cfg.get("scheduler", "none")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(train_cfg.get("epochs", 5))),
            eta_min=float(train_cfg.get("min_lr", 1e-5)),
        )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        loader_state = checkpoint.get("train_loader_rng_state")
        if loader_state is not None and train_loader.generator is not None:
            train_loader.generator.set_state(loader_state.cpu())
    loss_fn = build_loss(str(train_cfg.get("loss", "mse")), train_cfg)
    reference_gradient_balancer = None
    reference_gradient_cfg = train_cfg.get("reference_gradient_balancing", {})
    if isinstance(reference_gradient_cfg, Mapping) and bool(
        reference_gradient_cfg.get("enabled", False)
    ):
        reference_gradient_balancer = ReferenceGradientBalancer.from_config(
            reference_gradient_cfg
        )
        if str(train_cfg.get("loss", "horizon_weighted_mse")) not in {
            "mse",
            "mae",
            "horizon_weighted_mse",
        }:
            raise ValueError(
                "reference_gradient_balancing requires a per-reference-compatible base loss"
            )
        if checkpoint is not None:
            reference_gradient_balancer.load_state_dict(
                checkpoint.get("reference_gradient_balancer")
            )
    if reference_gradient_balancer is not None and update_alignment_enabled:
        raise ValueError(
            "reference_gradient_balancing and reference_update_alignment are exclusive"
        )
    if update_alignment_enabled:
        update_policy = str(reference_update_cfg.get("policy", "soft"))
        if update_policy == "soft":
            reference_update_alignment = SoftReferenceUpdateAlignment.from_config(
                reference_update_cfg
            )
        elif update_policy == "worst_reference_proposal":
            reference_update_alignment = WorstReferenceProposalBlend.from_config(
                reference_update_cfg
            )
        elif update_policy == "finite_step_worst_reference":
            reference_update_alignment = (
                FiniteStepWorstReferenceProposalBlend.from_config(reference_update_cfg)
            )
        elif update_policy == "horizon_aware_finite_step_worst_reference":
            reference_update_alignment = (
                HorizonAwareFiniteStepWorstReferenceProposalBlend.from_config(
                    reference_update_cfg
                )
            )
        else:
            raise ValueError(
                "reference_update_alignment.policy must be soft or "
                "worst_reference_proposal, finite_step_worst_reference, or "
                "horizon_aware_finite_step_worst_reference"
            )
    else:
        reference_update_alignment = None
    cagrad_config = train_cfg.get("cagrad", {})
    cagrad = (
        CAGrad.from_config(cagrad_config)
        if isinstance(cagrad_config, Mapping) and cagrad_config.get("enabled", False)
        else None
    )
    gradient_policy = build_gradient_policy(
        train_cfg.get("multiobjective", {}), int(cfg.get("seed", 42))
    )
    if isinstance(gradient_policy, MAdam) and (
        optimizer_name != "adam" or float(train_cfg.get("weight_decay", 1e-6)) != 0
    ):
        raise ValueError("The MAdam comparison requires Adam with zero weight decay")
    if cagrad is not None or gradient_policy is not None:
        if (
            reference_gradient_balancer is not None
            or update_alignment_enabled
            or (cagrad is not None and gradient_policy is not None)
        ):
            raise ValueError(
                "CAGrad cannot be combined with other gradient/update policies"
            )
        if str(train_cfg.get("loss", "mse")) not in {
            "mse",
            "mae",
            "horizon_weighted_mse",
        }:
            raise ValueError("CAGrad requires a separable per-reference base loss")
    if gradient_policy is not None and checkpoint is not None:
        state = checkpoint.get("gradient_policy")
        if hasattr(gradient_policy, "load_state_dict"):
            if state is None:
                raise ValueError("Checkpoint is missing published-policy state")
            gradient_policy.load_state_dict(state)
    checkpoint_metric = str(train_cfg.get("checkpoint_metric", "val_rel_l2"))
    early_cfg = train_cfg.get("early_stopping", {})
    patience = int(early_cfg.get("patience", 10))
    min_delta = float(early_cfg.get("min_delta", 0.0))
    history_path = output_dir / "history.json"
    diagnostics_path = output_dir / "diagnostics.jsonl"
    best_checkpoint_path = output_dir / "best.pt"
    if checkpoint is None:
        history: list[dict[str, Any]] = []
        best_value = float("inf")
        stale_epochs = 0
        start_epoch = 1
    else:
        best_checkpoint = None
        if best_checkpoint_path.is_file():
            best_checkpoint = torch.load(
                best_checkpoint_path, map_location="cpu", weights_only=False
            )
        history = checkpoint.get("history", [])
        if not isinstance(history, list) or any(
            not isinstance(row, dict) for row in history
        ):
            history = []
        if not history:
            history = _load_json_history(history_path)
        if not history:
            history = _recover_history_from_diagnostics(
                diagnostics_path, checkpoint, best_checkpoint
            )
        if not history:
            raise ValueError(
                "Resume requires recoverable history alongside checkpoints/last.pt"
            )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        observed_epochs = [int(row.get("epoch", -1)) for row in history]
        if observed_epochs != list(range(1, start_epoch)):
            raise ValueError(
                "Resume history must contain contiguous epochs through the last checkpoint"
            )
        state = checkpoint.get("training_state", {})
        if isinstance(state, Mapping) and state.get("best_value") is not None:
            best_value = float(state["best_value"])
            stale_epochs = int(state.get("stale_epochs", 0))
        else:
            best_value = float("inf")
            stale_epochs = 0
            for row in history:
                value = _checkpoint_metric_value(row, checkpoint_metric)
                if value < best_value - min_delta:
                    best_value = value
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            if best_checkpoint is not None and isinstance(
                best_checkpoint.get("metrics"), Mapping
            ):
                best_value = _checkpoint_metric_value(
                    best_checkpoint["metrics"], checkpoint_metric
                )
        if "training_state" not in checkpoint and scheduler is not None:
            scheduler.step()
        if start_epoch > int(train_cfg.get("epochs", 5)):
            raise ValueError(
                "Refusing to resume a run that already reached its configured epoch horizon"
            )
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    diagnostics_mode = "a" if resume else "w"
    with diagnostics_path.open(diagnostics_mode, encoding="utf-8") as diagnostics:
        if not resume or diagnostics_path.stat().st_size == 0:
            diagnostics.write(
                json.dumps(
                    _jsonable(
                        {
                            "kind": "run_metadata",
                            "device": hardware_info(device),
                            "reference_names": list(train_dataset.reference_names),
                            "initial_model_sha256": initial_model_sha256,
                            "parameter_count": parameter_count(model),
                            "parameter_memory_bytes": parameter_memory_bytes(model),
                            "optimizer_state_memory_bytes": optimizer_state_memory_bytes(
                                optimizer
                            ),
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
        for epoch in range(start_epoch, int(train_cfg.get("epochs", 5)) + 1):
            _set_loader_epoch(train_loader, epoch - 1)
            reset_peak_memory_stats(device)
            train_metrics = train_one_epoch(
                model,
                train_loader,
                optimizer,
                loss_fn,
                device,
                grad_clip=train_cfg.get("grad_clip"),
                max_batches=train_cfg.get("max_train_batches"),
                reference_gradient_balancer=reference_gradient_balancer,
                reference_update_alignment=reference_update_alignment,
                cagrad=cagrad,
                gradient_policy=gradient_policy,
            )
            val_metrics = evaluate(model, val_loader, loss_fn, device)
            resources = {
                "optimizer_state_memory_bytes": optimizer_state_memory_bytes(optimizer),
                "process_peak_rss_scope": "process_lifetime_high_watermark",
                "cuda_peak_memory_scope": "since_epoch_start_including_validation",
                **memory_metrics(device),
            }
            row = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "resources": resources,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            batch = next(iter(probe_loader))
            y = batch["y"].to(device)
            diag = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "resources": resources,
                "disagreement": (
                    disagreement_metrics(y)
                    if y.ndim == 5 and y.shape[1] > 1
                    else {"reference_count": 1, "status": "not_applicable"}
                ),
            }
            diagnostics.write(json.dumps(_jsonable(diag), sort_keys=True) + "\n")
            diagnostics.flush()
            metric_value = _checkpoint_metric_value(row, checkpoint_metric)
            improved = metric_value < best_value - min_delta
            if improved:
                best_value = metric_value
                stale_epochs = 0
            else:
                stale_epochs += 1
            if scheduler is not None:
                scheduler.step()
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "initial_model_sha256": initial_model_sha256,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "reference_gradient_balancer": (
                    reference_gradient_balancer.state_dict()
                    if reference_gradient_balancer is not None
                    else None
                ),
                "gradient_policy": (
                    gradient_policy.state_dict()
                    if hasattr(gradient_policy, "state_dict")
                    else None
                ),
                "metrics": row,
                "config": cfg,
                "history": history,
                "train_loader_rng_state": (
                    train_loader.generator.get_state()
                    if train_loader.generator is not None
                    else None
                ),
                "training_state": {
                    "best_value": best_value,
                    "stale_epochs": stale_epochs,
                },
            }
            with atomic_write(checkpoint_path) as handle:
                torch.save(checkpoint, handle)
            if improved:
                with atomic_write(best_checkpoint_path) as handle:
                    torch.save(checkpoint, handle)
            _write_history(history_path, history)
            if train_cfg.get("log_epochs", False):
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "output_dir": str(output_dir),
                            "val_rel_l2": val_metrics["rel_l2"],
                            "worst_reference_rel_l2": val_metrics[
                                "worst_reference_rel_l2"
                            ],
                            "epoch_seconds": train_metrics["wall_time_s"]
                            + val_metrics["wall_time_s"],
                        }
                    ),
                    flush=True,
                )
            if stale_epochs >= patience:
                break

    _write_history(history_path, history)
    _write_run_status(
        status_path,
        "completed",
        epoch=int(history[-1]["epoch"]) if history else 0,
        stopped_early=(
            bool(history)
            and int(history[-1]["epoch"]) < int(train_cfg.get("epochs", 5))
        ),
    )
    return output_dir
