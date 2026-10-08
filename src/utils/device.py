from __future__ import annotations

import platform
from typing import Any

import torch


def resolve_device(device: str = "auto") -> torch.device:
    requested = str(device).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device(requested)
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {device!r}; use auto, cpu, or cuda")


def hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "selected_device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        info["gpu_index"] = int(index)
        info["gpu_name"] = torch.cuda.get_device_name(index)
    return info
