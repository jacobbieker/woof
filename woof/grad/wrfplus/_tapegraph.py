"""CUDA-graph replay of the simplified-physics composites (4D-Var L0).

The composites in :mod:`woof.grad.wrfplus.physics` record their base state
and coefficients on a :class:`~woof.grad.wrfplus._lintape.Tape` on every
call: thousands of small CuPy operations (DUCU's lift alone is about three
thousand), so the call is bound by Python and launch latency, not by the
card.  The operations a call issues are fixed by the shapes, the
:class:`~woof.grad.wrfplus.physics.PhysicsSpec` and (the Kessler
composite) the sedimentation substep count, which the caller puts in the
key.  :func:`run` records such a call once as a CUDA graph and replays it:

* the first call with a key runs eagerly on the caller's arrays;
* the second copies the arrays the call touches into static buffers, runs
  the call eagerly on them in the graphs' private memory pool (warming it)
  and copies the written ones back;
* the third captures the call on those buffers and launches the graph;
  every later call copies in, launches and copies back.

A replay runs the same CuPy kernels, with the same launch shapes, on the
same values as the eager call, so its words are the eager call's.

Memory: one private pool serves every tape graph.  Everything a captured
call allocates is a temporary it writes before it reads, the static
buffers live outside the pool, and every warm run, capture and replay is
ordered on one stream, so the graphs can share that scratch: the pool
holds the largest composite's working set, not the sum.

Not eligible (the call runs eagerly, the same arithmetic): another
backend than CUDA CuPy (the Metal facade cannot replay operations that
make new arrays), ``WOOF_WRFPLUS_TAPE_GRAPH=0``, a caller that is itself
capturing, or a written array overlapping another array the call touches
(a static copy would break the alias).  A capture that fails (an
operation with a host transfer or a host read) is reported once and its
key runs eagerly from then on.
"""

from __future__ import annotations

import os
import sys
import threading

ENV = "WOOF_WRFPLUS_TAPE_GRAPH"
_FALSY = frozenset(("0", "false", "no", "off"))
#: entries kept (each holds its static buffers and a graph)
MAX_ENTRIES = 32

_STATE = threading.local()
_ENTRIES: dict = {}
_SHARED: dict = {}
_LOCK = threading.Lock()


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() not in _FALSY


def capturing() -> bool:
    """True while :func:`run` captures a call on this thread (the tape's
    joins then avoid CuPy's host-uploaded pointer tables)."""
    return getattr(_STATE, "capturing", False)


def _real_cupy(cp) -> bool:
    return not getattr(cp, "__woof_facade__", False) and hasattr(cp.cuda, "Graph")


def active() -> bool:
    """True when :func:`run` may graph a call (CUDA CuPy, not turned off,
    not inside a capture already)."""
    if not enabled() or capturing():
        return False
    import cupy as cp
    return _real_cupy(cp)


def _span(a):
    """``[lo, hi)`` byte range ``a`` can touch."""
    lo = hi = int(a.data.ptr)
    for n, s in zip(a.shape, a.strides):
        if n > 1:
            if s < 0:
                lo += (n - 1) * s
            else:
                hi += (n - 1) * s
    return lo, hi + a.itemsize


def _aliased(io, written) -> bool:
    spans = [((g, n), _span(a)) for g, arrs in io.items() for n, a in arrs.items() if a.size]
    for g, names in written.items():
        for n in names:
            a = io[g][n]
            if not a.size:
                continue
            lo, hi = _span(a)
            for other, (lo2, hi2) in spans:
                if other != (g, n) and lo < hi2 and lo2 < hi:
                    return True
    return False


class _Entry:
    __slots__ = ("calls", "statics", "graph", "disabled")

    def __init__(self):
        self.calls = 0
        self.statics = None
        self.graph = None
        self.disabled = False


def _shared(cp):
    dev = int(cp.cuda.Device().id)
    s = _SHARED.get(dev)
    if s is None:
        s = _SHARED[dev] = (cp.cuda.MemoryPool(), cp.cuda.Stream(non_blocking=True))
    return s


def run(name, key, io, written, body) -> str:
    """Run ``body(io)`` for one composite call.

    ``io`` maps a group (``"x"``, ``"dx"``, ...) to ``{name: array}``: every
    array the call reads or writes; ``written`` maps a group to the names
    the call writes.  ``body`` must issue the same operations for the same
    ``key`` (a key holds everything that changes them besides the arrays'
    shapes and dtypes, which are added here).  Returns how the call ran:
    ``eager``, ``warm``, ``captured``, ``replayed`` or ``refused``.
    """
    import cupy as cp
    if not active():
        body(io)
        return "eager"
    caller = cp.cuda.get_current_stream()
    if caller.is_capturing() or threading.current_thread() is not threading.main_thread():
        body(io)
        return "eager"
    full = (name, key, tuple((g, n, tuple(a.shape), a.dtype.str)
                             for g, arrs in io.items() for n, a in arrs.items()))
    with _LOCK:
        entry = _ENTRIES.get(full)
        if entry is None:
            if len(_ENTRIES) >= MAX_ENTRIES:
                _ENTRIES.pop(next(iter(_ENTRIES)))
            entry = _ENTRIES[full] = _Entry()
    entry.calls += 1
    if entry.disabled or entry.calls == 1 or _aliased(io, written):
        body(io)
        return "eager"
    pool, stream = _shared(cp)
    if entry.statics is None:
        with caller:
            entry.statics = {g: {n: cp.empty(a.shape, dtype=a.dtype) for n, a in arrs.items()}
                             for g, arrs in io.items()}
    st = entry.statics
    with caller:
        for g, arrs in io.items():
            for n, a in arrs.items():
                st[g][n][...] = a
    stream.wait_event(caller.record())
    how = "replayed"
    with stream:
        if entry.graph is not None:
            entry.graph.launch(stream)
        else:
            with cp.cuda.using_allocator(pool.malloc):
                if entry.calls == 2:
                    body(st)
                    how = "warm"
                else:
                    how = _capture(name, entry, stream, body, st)
    caller.wait_event(stream.record())
    with caller:
        for g, names in written.items():
            for n in names:
                io[g][n][...] = st[g][n]
    return how


def _capture(name, entry, stream, body, st) -> str:
    import cupy as cp
    _STATE.capturing = True
    try:
        stream.begin_capture(mode=cp.cuda.runtime.streamCaptureModeRelaxed)
        try:
            body(st)
        finally:
            graph = stream.end_capture()
    except Exception as exc:  # noqa: BLE001 -- refused: report once, eager from now on
        _STATE.capturing = False
        entry.disabled = True
        print(f"woof: {name}: the tape's CUDA graph capture was refused ({exc!r}); "
              "this call runs eagerly", file=sys.stderr, flush=True)
        body(st)
        return "refused"
    _STATE.capturing = False
    entry.graph = graph
    graph.launch(stream)
    return "captured"


def clear() -> None:
    """Drop every graph and static buffer (tests)."""
    with _LOCK:
        _ENTRIES.clear()
