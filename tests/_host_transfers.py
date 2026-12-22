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


def _site() -> str:
    frame = sys._getframe(2)
    while frame is not None:
        name = Path(frame.f_code.co_filename).as_posix()
        if name.startswith(_ROOT) and not name.startswith(_ROOT + "backend/facade/"):
            return f"{name[len(_ROOT):]}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "outside woof"


@contextmanager
def count_transfers():
    """Yield a Counter of ``(direction, site)``: "read" waits for the device, "upload" copies host data to it.

    Pinned carrier copies of a streamed store go through their own asynchronous path and are not counted.
    """
    counts, inside, undo = Counter(), threading.local(), []

    def wrap(owner, name, direction, is_transfer):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            if getattr(inside, "on", False):
                return original(*args, **kwargs)
            if is_transfer(args):
                counts[direction, _site()] += 1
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
