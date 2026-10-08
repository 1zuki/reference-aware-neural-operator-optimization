from __future__ import annotations

import torch.nn.functional as F


def build_loss(name: str = "mse"):
    if name == "mse":
        return lambda prediction, target: F.mse_loss(prediction, target)
    if name == "mae":
        return lambda prediction, target: F.l1_loss(prediction, target)
    raise ValueError(f"Unknown loss {name!r}; use mse or mae")
