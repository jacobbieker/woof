"""Count host<->device transfers by the woof function that asks for them."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import sys
import threading

import cupy as cp

import woof

_ROOT = Path(woof.__file__).resolve().parent.as_posix() + "/"

_READS = ("get", "item", "tolist", "__float__", "__int__", "__bool__", "__index__")


_BACKEND = _ROOT + "backend/facade/"
#: The facade files whose own array calls are raw memory copies or an array method, not a host fallback.
_COPIES = (_BACKEND + "cuda.py", _BACKEND + "_array.py")


def _path(frame) -> str:
    return Path(frame.f_code.co_filename).as_posix()


def _site() -> str:
    frame = sys._getframe(2)
    while frame is not None:
        name = _path(frame)
        if name.startswith(_ROOT) and not name.startswith(_BACKEND):
            return f"{name[len(_ROOT):]}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "outside woof"


@contextmanager
def count_transfers():
    """Yield a Counter of ``(direction, site)``: "read" waits for the device, "upload" copies host data to it,
    "fallback" is a facade operation with no device form: it reads its operands and runs in NumPy (Metal).

    Only the array calls patched below are seen: not event or stream waits, ``asanyarray`` or raw pointer copies.

    A streamed store's carrier copies are not counted: they are raw asynchronous copies, which a facade
    backend makes through its own array calls.
    """
    counts, inside, undo = Counter(), threading.local(), []

    def wrap(owner, name, direction, is_transfer):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            if getattr(inside, "on", False):
                return original(*args, **kwargs)
            kind, caller = direction, _path(sys._getframe(1))
            if caller.startswith(_BACKEND):
                if direction != "read" or caller in _COPIES:
                    return original(*args, **kwargs)
                kind = "fallback"
            if is_transfer(args):
                counts[kind, _site()] += 1
            inside.on = True
            try:
                return original(*args, **kwargs)
            finally:
                inside.on = False

        undo.append((owner, name, original))
        setattr(owner, name, counted)

    def from_host(args):
        return bool(args) and args[0] is not None and not isinstance(args[0], cp.ndarray)

    try:
        for name in _READS:
            if hasattr(cp.ndarray, name):
                wrap(cp.ndarray, name, "read", lambda args: True)
        if hasattr(cp.ndarray, "set"):
            wrap(cp.ndarray, "set", "upload", lambda args: True)
        wrap(cp, "asnumpy", "read", lambda args: bool(args) and isinstance(args[0], cp.ndarray))
        for name in ("asarray", "array", "ascontiguousarray"):
            wrap(cp, name, "upload", from_host)
        yield counts
    finally:
        for owner, name, original in reversed(undo):
            setattr(owner, name, original)
