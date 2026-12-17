"""CUDA-graph replay of the simplified-physics composites (4D-Var L0).

The composites in :mod:`woof.grad.wrfplus.physics` record their base state
and coefficients on a :class:`~woof.grad.wrfplus._lintape.Tape` on every
call: thousands of small CuPy operations (DUCU's lift alone is about three
thousand), so the call is bound by Python and launch latency, not by the
card.  The operations a call issues are fixed by the shapes, the
:class:`~woof.grad.wrfplus.physics.PhysicsSpec` and (the Kessler
composite) the sedimentation substep count, which the caller puts in the
key.  :func:`run` records such a call once per key as a CUDA graph and
replays it:

* a composite's first call runs eagerly on the caller's arrays (it
  compiles the kernels every key of that composite uses);
* a key's first call after that copies the arrays the call touches into
  the composite's static buffers, captures the call on them and launches
  the graph; each later call with the key copies in, launches and copies
  the written arrays back.

A replay runs the same CuPy kernels, with the same launch shapes, on the
same values as the eager call, so its words are the eager call's.

Memory: one private pool serves every tape graph.  Everything a captured
call allocates is a temporary it writes before it reads, the static
buffers (one set per composite and shapes, shared by its keys) live outside
the pool, and every capture and replay is ordered on one stream, so the
graphs share that scratch: the pool holds the largest composite's working
set, not the sum.

Not eligible (the call runs eagerly, the same arithmetic): another
backend than CUDA CuPy (the Metal facade cannot replay operations that
make new arrays), ``WOOF_WRFPLUS_TAPE_GRAPH=0``, a caller that is itself
capturing or off the main thread, or a written array overlapping another
array the call touches (a static copy would break the alias).  A capture
that fails (an operation with a host transfer or a host read) is reported
and its key runs eagerly from then on.  ``WOOF_WRFPLUS_TAPE_GRAPH_REPORT=1``
prints each composite's keys and how its calls ran at exit.
"""

from __future__ import annotations

import os
import sys
import threading

ENV = "WOOF_WRFPLUS_TAPE_GRAPH"
_FALSY = frozenset(("0", "false", "no", "off"))
#: graphs kept per composite (least recently used dropped first)
MAX_GRAPHS = 64

_STATE = threading.local()
_GROUPS: dict = {}
_SHARED: dict = {}
#: how each composite's calls ran, and its distinct keys (the report)
COUNTS: dict = {}
KEYS: dict = {}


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


def _like(cp, a):
    """An array of ``a``'s shape, dtype and strides (the same layout, so
    every operation on it is laid out as on ``a``) in memory of its own."""
    lo, hi = _span(a)
    mem = cp.cuda.alloc(hi - lo)
    return cp.ndarray(a.shape, a.dtype, mem + (int(a.data.ptr) - lo), a.strides)


class _Group:
    """One composite with one set of shapes: its static buffers and graphs."""
    __slots__ = ("statics", "graphs", "refused")

    def __init__(self):
        self.statics = None
        self.graphs: dict = {}      # key -> graph (LRU order)
        self.refused: set = set()


def _shared(cp):
    dev = int(cp.cuda.Device().id)
    s = _SHARED.get(dev)
    if s is None:
        s = _SHARED[dev] = (cp.cuda.MemoryPool(), cp.cuda.Stream(non_blocking=True))
    return s


def _count(name, how, key=None):
    c = COUNTS.setdefault(name, {})
    c[how] = c.get(how, 0) + 1
    if key is not None:
        KEYS.setdefault(name, set()).add(key)


def run(name, key, io, written, body) -> str:
    """Run ``body(io)`` for one composite call.

    ``io`` maps a group (``"x"``, ``"dx"``, ...) to ``{name: array}``: every
    array the call reads or writes; ``written`` maps a group to the names
    the call writes.  ``body`` must issue the same operations for the same
    ``key`` (a key holds everything that changes them besides the arrays'
    shapes and dtypes).  Returns how the call ran: ``eager``, ``captured``,
    ``replayed`` or ``refused``.
    """
    import cupy as cp
    if not active():
        body(io)
        return "eager"
    caller = cp.cuda.get_current_stream()
    if caller.is_capturing() or threading.current_thread() is not threading.main_thread():
        body(io)
        return "eager"
    sig = (name, int(cp.cuda.Device().id),
           tuple((g, n, tuple(a.shape), tuple(a.strides), a.dtype.str)
                 for g, arrs in io.items() for n, a in arrs.items()))
    group = _GROUPS.get(sig)
    if group is None:
        # the composite's first call (with these shapes) compiles its kernels
        body(io)
        _GROUPS[sig] = _Group()
        _count(name, "eager", key)
        return "eager"
    if key in group.refused or _aliased(io, written):
        body(io)
        _count(name, "eager", key)
        return "eager"
    pool, stream = _shared(cp)
    with caller:
        if group.statics is None:
            group.statics = {g: {n: _like(cp, a) for n, a in arrs.items()}
                             for g, arrs in io.items()}
        st = group.statics
        for g, arrs in io.items():
            for n, a in arrs.items():
                st[g][n][...] = a
    stream.wait_event(caller.record())
    with stream:
        graph = group.graphs.pop(key, None)
        if graph is not None:
            group.graphs[key] = graph           # most recently used last
            graph.launch(stream)
            how = "replayed"
        else:
            with cp.cuda.using_allocator(pool.malloc):
                how = _capture(name, group, key, stream, body, st)
    caller.wait_event(stream.record())
    with caller:
        for g, names in written.items():
            for n in names:
                io[g][n][...] = st[g][n]
    _count(name, how, key)
    return how


def _capture(name, group, key, stream, body, st) -> str:
    import cupy as cp
    _STATE.capturing = True
    try:
        stream.begin_capture(mode=cp.cuda.runtime.streamCaptureModeRelaxed)
        try:
            body(st)
        finally:
            graph = stream.end_capture()
    except Exception as exc:  # noqa: BLE001 -- refused: report, this key eager from now on
        group.refused.add(key)
        print(f"woof: {name}: the tape's CUDA graph capture was refused ({exc!r}); "
              "this key runs eagerly", file=sys.stderr, flush=True)
        _STATE.capturing = False
        body(st)
        return "refused"
    finally:
        _STATE.capturing = False
    if len(group.graphs) >= MAX_GRAPHS:
        group.graphs.pop(next(iter(group.graphs)))
    group.graphs[key] = graph
    graph.launch(stream)
    return "captured"


def clear() -> None:
    """Drop every graph and static buffer (tests)."""
    _GROUPS.clear()
    COUNTS.clear()
    KEYS.clear()


def _report():
    for name in sorted(COUNTS):
        print(f"woof: tape graph {name}: {len(KEYS.get(name, ()))} keys, {COUNTS[name]}",
              file=sys.stderr, flush=True)


if os.environ.get("WOOF_WRFPLUS_TAPE_GRAPH_REPORT", "").strip() not in ("", "0"):
    import atexit
    atexit.register(_report)
