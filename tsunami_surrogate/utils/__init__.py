"""Utility namespace backed by the nested parent checkout."""

from pathlib import Path

_PARENT_UTILS = (
    Path(__file__).resolve().parents[2] / "tsunami-surrogate" / "src" / "utils"
)
__path__ = [str(_PARENT_UTILS)]
