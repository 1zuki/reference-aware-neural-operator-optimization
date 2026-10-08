#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.synthetic import write_synthetic_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a smoke-only matched-reference dataset"
    )
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--references", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = write_synthetic_splits(
        args.output_dir,
        samples=args.samples,
        grid_size=args.grid_size,
        references=args.references,
        seed=args.seed,
    )
    for split, path in paths.items():
        print(f"[data] {split}: {path}")


if __name__ == "__main__":
    main()
