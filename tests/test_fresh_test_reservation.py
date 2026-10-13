from __future__ import annotations

from pathlib import Path

import pytest

from src.data.fresh_test_reservation import validate_fresh_test_reservation

ROOT = Path(__file__).resolve().parents[1]
RESERVATION = ROOT / "configs/benchmark/fresh_final_test_reservation.yaml"
PARENT = ROOT / "tsunami-surrogate"
PARENT_DATA = PARENT / "data/processed/pooled_reference_ablation"


@pytest.mark.skipif(
    not (PARENT / ".git").exists() or not PARENT_DATA.exists(),
    reason="live parent checkout/data is unavailable",
)
def test_reserved_fresh_test_pool_is_unopened() -> None:
    report = validate_fresh_test_reservation(RESERVATION, PARENT)
    assert report.status == "reserved_not_generated"
    assert report.candidate_seed == 1729
    assert report.scenario_count == 2500
    assert report.existing_test_roots_absent


@pytest.mark.skipif(
    not (PARENT / ".git").exists() or not PARENT_DATA.exists(),
    reason="live parent checkout/data is unavailable",
)
def test_template_seed_collision_is_rejected(tmp_path: Path) -> None:
    tampered = tmp_path / "reservation.yaml"
    tampered.write_text(
        RESERVATION.read_text(encoding="utf-8").replace(
            "candidate_seed: 1729", "candidate_seed: 911"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="candidate seed"):
        validate_fresh_test_reservation(tampered, PARENT)


@pytest.mark.skipif(
    not (PARENT / ".git").exists() or not PARENT_DATA.exists(),
    reason="live parent checkout/data is unavailable",
)
def test_existing_raw_test_root_is_rejected(tmp_path: Path) -> None:
    tampered = tmp_path / "reservation.yaml"
    tampered.write_text(
        RESERVATION.read_text(encoding="utf-8").replace(
            "data/reference_aware_final_test_1729", "data/test"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlaps the existing test root"):
        validate_fresh_test_reservation(tampered, PARENT)
