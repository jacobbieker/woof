"""WOOF-RDA: rapid data assimilation on GPUs for Recast WOOF (experimental, opt-in).

Storm-scale 4D-Var of Level II radar and surface observations into WOOF-HEX-A forecasts.  Installed as
recast-woof-rda (``pip install "recast-woof[rda]"``); reached as ``woof rda`` or ``woof-rda``.
"""
from __future__ import annotations

from pathlib import Path as _Path

__version__ = (_Path(__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip()

# `import cupy` must resolve to woof's CuPy facade (Metal, or the host backend) before any RDA module imports it:
# importing woof installs woof's backend (woof/__init__.py).  Only where that can matter -- a Mac, or an explicit
# WOOF_BACKEND -- so a CUDA host imports exactly what it did before.
import os as _os
import sys as _sys

if _sys.platform == "darwin" or _os.environ.get("WOOF_BACKEND", "").strip():
    try:
        import woof as _woof  # noqa: F401
    except ImportError:
        pass

from .errors import (
    EXIT_INSUFFICIENT_VRAM,
    EXIT_MISSING_DATA,
    EXIT_OK,
    EXIT_REFUSED_INPUT,
    CycleTerminated,
    InsufficientVramError,
    MissingDataError,
    RefusedInputError,
)

__all__ = [
    "__version__",
    "EXIT_OK",
    "EXIT_REFUSED_INPUT",
    "EXIT_MISSING_DATA",
    "EXIT_INSUFFICIENT_VRAM",
    "RefusedInputError",
    "MissingDataError",
    "InsufficientVramError",
    "CycleTerminated",
]
