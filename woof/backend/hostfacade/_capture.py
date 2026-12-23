"""CUDA-graph capture on the host backend: record the work, replay it.

CuPy's ``Stream.begin_capture()`` ... ``end_capture()`` records the work
launched in between without running it, and ``Graph.launch()`` runs it, on the
same buffers, each time it is called.  This backend used to run the work at
capture and replay nothing, so a captured step ran once and every later step
did nothing, without an error (the Metal facade had the same fault once:
woof/backend/facade/_capture.py).  Now, while a capture is active on a thread:

* a kernel launch, an in-place write (``a[...] = b``, ``a += b``, ``out=``,
  ``fill``, ``copyto``), a host function and an event record are recorded and
  not run;
* an operation that returns a new array is run once for its shape, and each
  replay computes it again into that array, as CUDA's graph rewrites the
  buffer it allocated at capture;
* an operation that returns a view returns it: it holds no work;
* a new array's fill (``zeros``, an upload) is written again by each replay.

Arrays are held by reference, by-value arguments and host arrays by their
values at capture.  A read back to the host cannot be recorded (its value
would be frozen at capture): it raises, as CUDA does.
"""

from __future__ import annotations

import inspect
import threading

import numpy as np

_STATE = threading.local()


class GraphCaptureError(RuntimeError):
    """The captured work cannot be replayed."""


def recording():
    """The thread's active recording (a list of steps), or None."""
    return getattr(_STATE, "steps", None)


def begin():
    if recording() is not None:
        raise GraphCaptureError("a graph capture is already active on this thread")
    _STATE.steps = []


def end():
    steps, _STATE.steps = recording(), None
    if steps is None:
        raise GraphCaptureError("end_capture without begin_capture")
    return steps


class suspended:
    def __enter__(self):
        self._steps = recording()
        _STATE.steps = None

    def __exit__(self, *exc):
        _STATE.steps = self._steps
        return False


def _kept(x):
    """An argument as a captured node holds it: host arrays by value."""
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, (tuple, list)):
        return type(x)(_kept(y) for y in x) if type(x) in (tuple, list) else x
    if isinstance(x, dict):
        return {k: _kept(v) for k, v in x.items()}
    return x


def defer(fn, *args, **kwargs) -> bool:
    """Record ``fn(*args, **kwargs)``, which only writes arrays that exist, in
    place of running it; True when recorded."""
    steps = recording()
    if steps is None:
        return False
    steps.append((fn, _kept(args), _kept(kwargs)))
    return True


def run(work):
    """``work()`` now, or at each replay: a raw copy, which reads and writes
    the memory it is given when the graph launches, as CUDA's memcpy node."""
    steps = recording()
    if steps is None:
        work()
    else:
        steps.append((work, (), {}))


def out_of(fn, args, kwargs):
    """The arrays ``fn(*args, **kwargs)`` is told to write, by name or by position; None when it makes its own."""
    out = kwargs.get("out")
    if out is None and isinstance(fn, np.ufunc):
        out = args[fn.nin:] or None
    elif out is None and len(args) > 1:
        try:
            names = list(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            names = []
        if "out" in names[:len(args)]:
            out = args[names.index("out")]
    return out[0] if isinstance(out, tuple) and len(out) == 1 else out


def _arrays(x, found):
    from woof.backend.hostfacade import ndarray
    if isinstance(x, ndarray):
        found.append(x._a)
    elif isinstance(x, np.ndarray):
        found.append(x)
    elif isinstance(x, (tuple, list)):
        for y in x:
            _arrays(y, found)
    elif isinstance(x, dict):
        _arrays(list(x.values()), found)
    return found


def compute(fn, args, kwargs):
    """``fn(*args, **kwargs)``, which writes none of its arguments.  During a
    capture, the arrays it returns that are not views of its arguments are
    computed again, into the same buffers, by each replay."""
    if recording() is None:
        return fn(*args, **kwargs)
    args, kwargs = _kept(args), _kept(kwargs)
    with suspended(), np.errstate(all="ignore"):
        result = fn(*args, **kwargs)
    held = _arrays((args, kwargs), [])

    def made(result):
        return [a for a in _arrays(result, []) if not any(np.may_share_memory(a, h) for h in held)]

    fresh = made(result)
    if fresh:
        def again():
            for old, value in zip(fresh, made(fn(*args, **kwargs)), strict=True):
                if old.shape != value.shape:
                    raise GraphCaptureError(f"{getattr(fn, '__name__', fn)}: the result's shape depends on the "
                                            "data, which a captured graph cannot hold")
                np.copyto(old, value, casting="unsafe")
        recording().append((again, (), {}))
    return result


def read_back(what: str):
    if recording() is not None:
        raise GraphCaptureError(f"{what} during a graph capture: its value would be frozen at capture")


def replay(steps):
    if recording() is not None:
        raise GraphCaptureError("launching a graph inside a capture")
    for fn, args, kwargs in steps:
        fn(*args, **kwargs)
