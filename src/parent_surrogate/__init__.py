"""Import bridge for the separately cloned parent tsunami-surrogate source."""

import sys
from pathlib import Path

_CHECKOUT_ROOT = Path(__file__).resolve().parents[2] / "tsunami-surrogate"
_PARENT_SRC = _CHECKOUT_ROOT / "src"
if not _PARENT_SRC.is_dir():
    raise ModuleNotFoundError(
        f"Nested tsunami-surrogate checkout is missing: {_CHECKOUT_ROOT}"
    )

__path__ = [str(_PARENT_SRC)]
sys.modules.setdefault("tsunami_surrogate", sys.modules[__name__])
