from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "tsunami-surrogate"


@pytest.mark.skipif(
    not (PARENT / ".git").exists(), reason="nested parent checkout is unavailable"
)
def test_parent_namespace_resolves_nested_source() -> None:
    from tsunami_surrogate.data.dataset import PROCESSED_MANIFEST_SCHEMA_ID
    from tsunami_surrogate.models import FNO2D
    from tsunami_surrogate.utils.hashing import sha256_file

    assert PROCESSED_MANIFEST_SCHEMA_ID == "tsunami-surrogate.processed-dataset.v2"
    assert FNO2D is not None
    assert callable(sha256_file)
