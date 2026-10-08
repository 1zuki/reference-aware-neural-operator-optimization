from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge mapping values while preserving the base config."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and its relative ``defaults`` files."""
    path = Path(path)
    cfg = load_yaml(path)
    defaults = cfg.pop("defaults", []) or []
    if not isinstance(defaults, list):
        raise TypeError(f"defaults must be a list in {path}")

    merged: dict[str, Any] = {}
    for default in defaults:
        merged = deep_update(merged, load_config(path.parent / str(default)))
    return deep_update(merged, cfg)


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
