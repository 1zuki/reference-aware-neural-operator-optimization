from __future__ import annotations

from typing import Any

from .conditioned_fno import (
    FNO2D,
    ConditionedFNO2D,
    IndependentReferenceModels,
    SharedTrunkReferenceHeads,
    SolverConditionedFNO2D,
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
    if name == "fno2d":
        return FNO2D(input_channels, output_channels, **common)
    if name == "solver_conditioned_fno2d":
        return SolverConditionedFNO2D(
            input_channels,
            output_channels,
            num_references=num_references,
            **common,
        )
    if name == "conditioned_fno2d":
        return ConditionedFNO2D(
            input_channels,
            output_channels,
            num_references,
            reference_embedding_dim=int(model_cfg.get("reference_embedding_dim", 8)),
            **common,
        )
    if name == "shared_trunk_heads":
        return SharedTrunkReferenceHeads(
            input_channels, output_channels, num_references, **common
        )
    if name == "independent":
        return IndependentReferenceModels(
            input_channels, output_channels, num_references, **common
        )
    raise ValueError(f"Unknown model name {name!r}")
