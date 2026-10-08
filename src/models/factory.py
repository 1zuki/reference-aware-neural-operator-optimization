from __future__ import annotations

from typing import Any

from .conditioned_fno import (
    ConditionedFNO2D,
    IndependentReferenceModels,
    SharedTrunkReferenceHeads,
)


def build_model(
    cfg: dict[str, Any],
    *,
    input_channels: int,
    output_channels: int,
    num_references: int,
):
    model_cfg = cfg.get("model", cfg)
    common = {
        "width": int(model_cfg.get("width", 32)),
        "modes1": int(model_cfg.get("modes1", 12)),
        "modes2": int(model_cfg.get("modes2", 12)),
        "depth": int(model_cfg.get("depth", 4)),
        "padding": int(model_cfg.get("padding", 6)),
        "use_grid": bool(model_cfg.get("use_grid", True)),
    }
    name = str(model_cfg.get("name", "conditioned_fno2d")).lower()
    if name in {"conditioned_fno2d", "conditioned_fno"}:
        return ConditionedFNO2D(
            input_channels,
            output_channels,
            num_references,
            reference_embedding_dim=int(model_cfg.get("reference_embedding_dim", 8)),
            **common,
        )
    if name in {"shared_trunk_heads", "shared_trunk_reference_heads"}:
        return SharedTrunkReferenceHeads(
            input_channels, output_channels, num_references, **common
        )
    if name in {"independent", "independent_references"}:
        return IndependentReferenceModels(
            input_channels, output_channels, num_references, **common
        )
    raise ValueError(f"Unknown model name {name!r}")
