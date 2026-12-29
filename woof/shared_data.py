"""Data sets that may sit in a package beside woof instead of inside it.

metal-woof's wheel leaves the sets of tools/metal_woof_data.py out once PyPI
has the same bytes in ``metal-woof-data``.  A source checkout, recast-woof's
wheel, and a set that changed since the last ``metal-woof-data`` keep theirs
in ``woof``, and those are read first.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

#: The import name of ``metal-woof-data``; it lays its files out as ``woof`` does.
PACKAGE = "metal_woof_data"
_WOOF = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _package() -> Path | None:
    spec = importlib.util.find_spec(PACKAGE)
    return None if spec is None or not spec.origin else Path(spec.origin).resolve().parent


def path(relative: str) -> Path:
    """Where the file or folder ``relative`` to ``woof`` is; its place in ``woof`` when it is nowhere."""
    own = _WOOF / relative
    if own.exists():
        return own
    package = _package()
    if package is not None and (package / relative).exists():
        return package / relative
    return own
