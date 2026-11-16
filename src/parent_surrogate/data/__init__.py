"""Data modules from the separately cloned parent tsunami-surrogate source."""

import sys
from pathlib import Path

_PARENT_DATA = (
    Path(__file__).resolve().parents[3] / "tsunami-surrogate" / "src" / "data"
)
__path__ = [str(_PARENT_DATA)]
sys.modules.setdefault("tsunami_surrogate.data", sys.modules[__name__])

from .dataset import *
