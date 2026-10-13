"""Import namespace for the nested ``tsunami-surrogate`` checkout."""

from pathlib import Path

_CHECKOUT_ROOT = Path(__file__).resolve().parent.parent / "tsunami-surrogate"
_PARENT_SRC = _CHECKOUT_ROOT / "src"
if not _PARENT_SRC.is_dir():
    raise ModuleNotFoundError(
        f"Nested tsunami-surrogate checkout is missing: {_CHECKOUT_ROOT}"
    )

__path__ = [str(Path(__file__).resolve().parent), str(_PARENT_SRC)]
