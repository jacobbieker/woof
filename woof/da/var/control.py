"""Control-vector inner products and updates with one summation order
(docs/dev/WRFDA-3DVAR-PLAN.md, section 4.7).

Two reduction modes, both accumulating in binary64:

``wrfda-serial``
    ``da_dot``'s order: one left-to-right sum of the products.  The device
    forms the products; the host sums them in index order (a dependent
    chain of adds is latency-bound, and a CPU core runs it far faster than
    one GPU thread).  ``WOOF_VAR_SERIAL_DOT=device`` sums them with one
    device thread instead (``var_dot_serial``); the words are the same.
    The oracle tier's mode.
``fixed-tree``
    chunks of 4,096 values, each summed by one block (16 consecutive values
    per thread in index order, then a fixed binary tree over 256 threads),
    and the chunk partials combined the same way by one block.  No atomics
    and no vendor reduction, so the order is a function of the length
    alone: CUDA and Metal give the same words under strict numerics.
"""

from __future__ import annotations

import threading

import numpy as np

from woof.da.var.transforms import PRECISIONS, blocks, kernel

__all__ = ["REDUCTIONS", "dot", "dot_device", "axpy", "axpy_neg_device"]

REDUCTIONS = ("wrfda-serial", "fixed-tree")
_CHUNK = 256 * 16


def _precision(x) -> str:
    if x.dtype == np.float64:
        return PRECISIONS[0]
    if x.dtype == np.float32:
        return PRECISIONS[1]
    raise TypeError(f"control vectors are float64 or float32, not {x.dtype}")


def _serial_on_host() -> bool:
    """``wrfda-serial``'s sum on the host (the default) or by the one device thread
    (``WOOF_VAR_SERIAL_DOT=device``).  Both give the same words."""
    import os

    mode = os.environ.get("WOOF_VAR_SERIAL_DOT", "host").strip().lower()
    if mode not in ("host", "device"):
        raise ValueError(f"WOOF_VAR_SERIAL_DOT must be 'host' or 'device', not {mode!r}")
    return mode == "host"


_PINNED: dict = {}
_PINNED_LOCK = threading.Lock()


def _host_buffer(n: int) -> np.ndarray:
    """A reusable page-locked float64 buffer of ``n`` values (a plain array off CUDA)."""
    buf = _PINNED.get("buf")
    if buf is None or buf.size < n:
        try:
            import cupy as cp

            mem = cp.cuda.alloc_pinned_memory(max(n, 1) * 8)
            buf = np.frombuffer(mem, np.float64, max(n, 1))
            _PINNED["mem"] = mem
        except Exception:   # no CUDA pinned memory (the Metal facade): pageable is as fast there
            buf = np.empty(max(n, 1), np.float64)
        _PINNED["buf"] = buf
    return buf[:n]


def _serial_host(x, y) -> float:
    """``da_dot``'s left-to-right sum with the products formed on the device.

    The products are ``var_dot_serial``'s (``(double)x * (double)y``, one
    rounding each); the sum of a dependent chain of binary64 adds runs some
    fifty times faster on a CPU core than on one GPU thread, so the products
    are copied to the host and summed there in index order
    (``np.add.accumulate`` is a sequential scan): the same words as the
    kernel."""
    import cupy as cp

    p = x.astype(cp.float64) * y.astype(cp.float64) if x.dtype != np.float64 else x * y
    n = int(p.size)
    if n == 0:
        return 0.0
    with _PINNED_LOCK:   # one shared buffer: one sum at a time
        buf = _host_buffer(n)
        p.get(out=buf)
        np.add.accumulate(buf, out=buf)
        # the kernel starts from +0.0: 0.0 + p[0] differs from p[0] only for -0.0, and the
        # chains end apart only when every product is -0.0, which adding +0.0 settles
        return float(buf[-1] + 0.0)


def _check(x, y, reduction: str) -> None:
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, not {reduction!r}")
    if x.dtype != y.dtype or x.size != y.size:
        raise ValueError(f"dot of {x.dtype}[{x.size}] and {y.dtype}[{y.size}]")
    _precision(x)


def dot(x, y, reduction: str = "fixed-tree") -> float:
    """``<x, y>`` in binary64 with ``reduction``'s fixed order."""
    if reduction == "wrfda-serial" and _serial_on_host():
        import cupy as cp

        _check(x, y, reduction)
        return _serial_host(cp.ascontiguousarray(x).ravel(), cp.ascontiguousarray(y).ravel())
    return float(dot_device(x, y, reduction).get()[0])


def dot_device(x, y, reduction: str = "fixed-tree"):
    """:func:`dot` left on the device: a one-value binary64 array (no host sync)."""
    import cupy as cp

    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, not {reduction!r}")
    if x.dtype != y.dtype or x.size != y.size:
        raise ValueError(f"dot of {x.dtype}[{x.size}] and {y.dtype}[{y.size}]")
    prec = _precision(x)
    x = cp.ascontiguousarray(x).ravel()
    y = cp.ascontiguousarray(y).ravel()
    n = np.int64(x.size)
    out = cp.zeros(1, dtype=cp.float64)
    if reduction == "wrfda-serial" and _serial_on_host():
        out[0] = _serial_host(x, y)   # the host's chain beats one device thread even with the sync
    elif reduction == "wrfda-serial":
        kernel(prec, "var_dot_serial")((1,), (256,), (x, y, n, out))
    else:
        count = max(1, (int(n) + _CHUNK - 1) // _CHUNK)
        partial = cp.zeros(count, dtype=cp.float64)
        kernel(prec, "var_dot_chunks")((count,), (256,), (x, y, n, partial))
        kernel(prec, "var_dot_combine")((1,), (256,), (partial, np.int64(count), out))
    return out


def axpy(a: float, x, y) -> None:
    """``y = y + a x`` in place, one rounding per operation."""
    if x.dtype != y.dtype or x.size != y.size:
        raise ValueError(f"axpy of {x.dtype}[{x.size}] into {y.dtype}[{y.size}]")
    if not (x.flags.c_contiguous and y.flags.c_contiguous):
        raise ValueError("axpy needs C-contiguous x and y (the kernel walks raw buffers)")
    prec = _precision(y)
    kernel(prec, "var_axpy")((blocks(y.size),), (256,), (y, x, y.dtype.type(a), np.int64(y.size)))


def axpy_neg_device(s, x, y) -> None:
    """``y = y + a x`` in place with ``a = -s[0]``, ``s`` a :func:`dot_device` result."""
    if x.dtype != y.dtype or x.size != y.size:
        raise ValueError(f"axpy of {x.dtype}[{x.size}] into {y.dtype}[{y.size}]")
    if not (x.flags.c_contiguous and y.flags.c_contiguous):
        raise ValueError("axpy needs C-contiguous x and y (the kernel walks raw buffers)")
    prec = _precision(y)
    kernel(prec, "var_axpy_neg_dev")((blocks(y.size),), (256,), (y, x, s, np.int64(y.size)))
