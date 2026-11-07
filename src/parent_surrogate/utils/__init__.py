"""Utility modules from the separately cloned parent tsunami-surrogate source."""

from pathlib import Path
import sys

_PARENT_UTILS = Path(__file__).resolve().parents[3] / "tsunami-surrogate" / "src" / "utils"
__path__ = [str(_PARENT_UTILS)]
sys.modules.setdefault("tsunami_surrogate.utils", sys.modules[__name__])
