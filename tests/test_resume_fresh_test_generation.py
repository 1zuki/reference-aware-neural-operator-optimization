from dataclasses import dataclass

import pytest

from scripts.resume_fresh_test_generation import apply_operational_overrides


@dataclass
class _Dataset:
    num_workers: int = 8


@dataclass(frozen=True)
class _Operations:
    max_in_flight: int | None = 8


@dataclass
class _Builder:
    dataset: _Dataset
    operations: _Operations


def test_worker_override_preserves_only_operational_fields():
    builder = _Builder(_Dataset(), _Operations())

    apply_operational_overrides(builder, workers=12, max_in_flight=12)

    assert builder.dataset.num_workers == 12
    assert builder.operations.max_in_flight == 12


def test_worker_override_rejects_in_flight_below_workers():
    builder = _Builder(_Dataset(), _Operations())

    with pytest.raises(ValueError, match="at least workers"):
        apply_operational_overrides(builder, workers=12, max_in_flight=8)
