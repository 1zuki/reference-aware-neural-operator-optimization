#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.runner import run_training
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a matched-reference diagnostic model"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="resume this run from its checkpoints/last.pt",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed_everything(int(cfg.get("seed", 42)))
    device = resolve_device(str(cfg.get("device", "auto")))
    output_dir = run_training(deepcopy(cfg), device, resume_path=args.resume)
    print(f"[train] completed: {output_dir}")


if __name__ == "__main__":
    main()
