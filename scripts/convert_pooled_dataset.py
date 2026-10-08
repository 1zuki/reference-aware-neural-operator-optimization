#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pooled_adapter import DEFAULT_SOLVERS, convert_pooled_root


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a vendored-contract pooled parent dataset to matched-reference NPZ"
    )
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-input-channels", type=int, default=None)
    parser.add_argument("--solvers", nargs="+", default=list(DEFAULT_SOLVERS))
    args = parser.parse_args()
    output = convert_pooled_root(
        args.input_root,
        args.output,
        expected_solvers=args.solvers,
        expected_input_channels=args.expected_input_channels,
    )
    print(f"[convert] wrote {output}")


if __name__ == "__main__":
    main()
