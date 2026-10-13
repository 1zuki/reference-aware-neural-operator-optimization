"""Data namespace backed by the nested parent checkout."""

from pathlib import Path

_PARENT_DATA = (
    Path(__file__).resolve().parents[2] / "tsunami-surrogate" / "src" / "data"
)
__path__ = [str(_PARENT_DATA)]

from .dataset import *
