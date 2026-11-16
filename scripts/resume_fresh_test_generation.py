#!/usr/bin/env python
"""Resume a frozen fresh-test generation with operational worker overrides.

The parent generator stores the scientific configuration snapshot in the raw
output directory.  This wrapper changes only worker concurrency after the
builder has loaded that snapshot, so a throughput adjustment cannot silently
change the scenario, solver, or output contract.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


def apply_operational_overrides(
    builder: Any,
    *,
    workers: int | None = None,
    max_in_flight: int | None = None,
) -> None:
    """Apply worker-only overrides to an initialized parent builder."""

    current_workers = int(builder.dataset.num_workers)
    requested_workers = current_workers if workers is None else int(workers)
    if requested_workers <= 0:
        raise ValueError("workers must be positive")

    current_in_flight = builder.operations.max_in_flight
    requested_in_flight = (
        current_in_flight if max_in_flight is None else int(max_in_flight)
    )
    if requested_in_flight is not None:
        if requested_in_flight <= 0:
            raise ValueError("max_in_flight must be positive")
        if requested_in_flight < requested_workers:
            raise ValueError("max_in_flight must be at least workers")

    builder.dataset.num_workers = requested_workers
    builder.operations = replace(
        builder.operations,
        max_in_flight=requested_in_flight,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Resume a frozen parent fresh-test generation while changing only "
            "operational worker concurrency."
        )
    )
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--max-in-flight", type=int, required=True)
    args = parser.parse_args()

    parent_root = args.parent_root.resolve()
    if not parent_root.is_dir():
        raise FileNotFoundError(parent_root)
    sys.path.insert(0, str(parent_root))

    from tsunami_surrogate.data_gen.simulate_dataset import (
        TsunamiDatasetBuilder,
    )

    config_path = args.config.resolve()
    builder = TsunamiDatasetBuilder(
        str(config_path), provenance_config_path=config_path
    )
    apply_operational_overrides(
        builder,
        workers=args.workers,
        max_in_flight=args.max_in_flight,
    )
    print(
        "[fresh-test] resuming with operational overrides "
        f"workers={builder.dataset.num_workers} "
        f"max_in_flight={builder.operations.max_in_flight}",
        flush=True,
    )
    builder.run(continue_from_last=True)
    print("[fresh-test] generation complete", flush=True)


if __name__ == "__main__":
    main()
