from __future__ import annotations

from pathlib import Path

import pytest

from src.data.benchmark_contract import (
    BENCHMARK_CONTRACT_SCHEMA_ID,
    load_benchmark_contract,
    validate_benchmark_contract,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/benchmark/pooled_reference_ablation_r6.yaml"
PARENT = ROOT / "tsunami-surrogate"
PARENT_DATA = PARENT / "data/processed/pooled_reference_ablation"


def test_frozen_contract_has_required_protocol_and_lineage() -> None:
    contract = load_benchmark_contract(CONTRACT)
    assert contract["schema_version"] == BENCHMARK_CONTRACT_SCHEMA_ID
    assert contract["references"]["canonical_names"] == [
        "hydrostatic",
        "muscl_hr",
        "boussinesq",
    ]
    assert contract["data"]["modes"]["anonymous"]["input_channels"] == 3
    assert contract["data"]["modes"]["conditioned"]["input_channels"] == 4
    assert contract["protocol"]["loss"]["name"] == "horizon_weighted_mse"
    assert contract["protocol"]["optimizer"]["name"] == "adamw"
    assert contract["protocol"]["checkpoint"]["metric"] == "val_rel_l2"


def test_invalid_contract_schema_is_rejected(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("schema_version: wrong\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported benchmark contract schema"):
        load_benchmark_contract(invalid)


@pytest.mark.skipif(
    not (PARENT / ".git").exists() or not PARENT_DATA.exists(),
    reason="live parent checkout/data is unavailable",
)
def test_live_parent_matches_frozen_contract() -> None:
    report = validate_benchmark_contract(CONTRACT, PARENT)
    assert report.checked_modes == ("anonymous", "conditioned")
    assert report.checked_splits == ("test", "train", "val")
    assert not report.row_validation


@pytest.mark.skipif(
    not (PARENT / ".git").exists() or not PARENT_DATA.exists(),
    reason="live parent checkout/data is unavailable",
)
def test_parent_commit_tamper_is_rejected(tmp_path: Path) -> None:
    tampered = tmp_path / "tampered.yaml"
    text = CONTRACT.read_text(encoding="utf-8")
    parent_commit = load_benchmark_contract(CONTRACT)["source"]["parent_commit"]
    tampered.write_text(
        text.replace(
            f"parent_commit: {parent_commit}",
            "parent_commit: " + "0" * 40,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Parent commit is not the frozen commit"):
        validate_benchmark_contract(tampered, PARENT)
