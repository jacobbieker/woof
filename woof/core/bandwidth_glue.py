"""Bandwidth-oriented launches for unchanged FP32 elementwise operations."""
from __future__ import annotations

import os
from functools import lru_cache

import cupy as cp
import numpy as np

from woof.core.kernels import get_kernel

_TPB = 128
_WORDS_PER_THREAD = 4
#: prepare_add_arrays launches kept per state (oldest dropped first).
_ADD_LAUNCHES_KEPT = 8


def batched_glue_enabled() -> bool:
    """``WOOF_BATCHED_GLUE=0``: the open-strip zeroing of the Smagorinsky
    scalar rows and the per-step flux accumulators launch once per buffer
    (ring_frame.zero_frames, :func:`accumulate_scaled_rows`), for A/B runs."""
    return os.environ.get("WOOF_BATCHED_GLUE", "1") != "0"


def _supported(arrays):
    return all(isinstance(a, cp.ndarray) and a.dtype == np.dtype(np.float32)
               and a.flags.c_contiguous for a in arrays)


def _overlap(a, b):
    return (a.data.ptr < b.data.ptr + b.nbytes
            and b.data.ptr < a.data.ptr + a.nbytes)


def add_array(src, dst):
    """Add one contiguous row without changing partial-alias semantics."""
    if (not _supported((src, dst)) or src.shape != dst.shape
            or (_overlap(src, dst) and src.data.ptr != dst.data.ptr)):
        return False
    if dst.size:
        kernel = get_kernel('bandwidth_glue', 'glue_add')
        kernel(((dst.size + _TPB * _WORDS_PER_THREAD - 1)
                // (_TPB * _WORDS_PER_THREAD),), (_TPB,),
               (src, dst, np.uint64(dst.size)))
    return True


@lru_cache(maxsize=None)
def _accumulate_scaled_kernel():
    # The _rn intrinsics keep the product and the sum two rounded FP32
    # operations, as CuPy's multiply and add ufuncs were: no contraction.
    return cp.ElementwiseKernel("float32 src, float32 scale", "float32 dst",
                                "dst = __fadd_rn(dst, __fmul_rn(src, scale));",
                                "gpuwm_accumulate_scaled")


def accumulate_scaled(dst, src, scale) -> bool:
    """``dst += src * scale`` (``scale`` an FP32 scalar) in one launch, word
    for word: was a multiply into a temporary, then an add.  False, with
    nothing done, unless both are dense FP32 of one shape and ``src`` is
    ``dst`` or does not overlap it."""
    if (not _supported((src, dst)) or src.shape != dst.shape
            or (_overlap(src, dst) and src.data.ptr != dst.data.ptr)):
        return False
    if dst.size:
        _accumulate_scaled_kernel()(src, np.float32(scale), dst)
    return True


def accumulate_scaled_rows(pairs, scale) -> bool:
    """:func:`accumulate_scaled` for every ``(dst, src)`` row of ``pairs``
    in one launch (glue_accumulate_scaled_arrays), the same words.  False,
    with nothing done, unless every row is dense FP32 of one shape with
    ``src`` either ``dst`` or apart from it, no ``dst`` overlaps another
    row's arrays, and there are at most 64 rows."""
    if not pairs or len(pairs) > 64:
        return False
    from woof.core import ad_seams, launch_observer
    if ad_seams.HANDLER is not None or launch_observer.OBSERVER is not None:
        return False        # a recorded window (woof.ad) takes the reference per-row launches
    arrays = tuple(a for dst, src in pairs for a in (dst, src))
    if (not _supported(arrays)
            or any(src.shape != dst.shape for dst, src in pairs)):
        return False
    # Each address once: a facade array's address is not a free attribute.
    spans = [((int(dst.data.ptr), dst.nbytes), (int(src.data.ptr), src.nbytes))
             for dst, src in pairs]

    def apart(a, b):
        return a[0] + a[1] <= b[0] or b[0] + b[1] <= a[0]

    for row, (dst, src) in enumerate(spans):
        if not apart(src, dst) and src[0] != dst[0]:
            return False
        if not all(apart(dst, other) for j, pair in enumerate(spans) if j != row
                   for other in pair):
            return False
    rows = np.zeros((64, 3), dtype=np.uint64)
    rows[:len(pairs)] = [(src[0], dst[0], d.size)
                        for (dst, src), (d, _s) in zip(spans, pairs)]
    nmax = max(dst.size for dst, _src in pairs)
    if nmax:
        table = rows.reshape(-1).view(np.dtype(('V', rows.nbytes)))
        get_kernel('bandwidth_glue', 'glue_accumulate_scaled_arrays')(
            ((nmax + _TPB - 1) // _TPB, len(pairs)), (_TPB,),
            (table, np.float32(scale)))
    return True


def prepare_add_arrays(state, pairs):
    """Bind independent ``dst += src`` rows in one four-value launch.

    Unsupported layouts and overlapping rows keep ordered CuPy assignments.
    An exact source/destination alias within one row is safe: every element
    reads its old value before writing its sum.
    """
    if not pairs or len(pairs) > 64:
        return None
    arrays = tuple(a for src, dst in pairs for a in (src, dst))
    if (not _supported(arrays)
            or any(src.shape != dst.shape for src, dst in pairs)):
        return None
    key = tuple((a.data.ptr, a.size) for a in arrays)
    # One launch per row set, a few sets per state (the held physics, the
    # Smagorinsky and fixed-tendency rows alternate every stage).
    cached = getattr(state, '_glue_add_launch', None)
    if not isinstance(cached, dict):
        cached = {}
        setattr(state, '_glue_add_launch', cached)
    launch = cached.get(key)
    if launch is not None:
        return launch
    for row, (src, dst) in enumerate(pairs):
        if _overlap(src, dst) and src.data.ptr != dst.data.ptr:
            return None
        if any(_overlap(dst, other)
               for j, pair in enumerate(pairs) if j != row for other in pair):
            return None
    rows = np.zeros((64, 3), dtype=np.uint64)
    rows[:len(pairs)] = [(src.data.ptr, dst.data.ptr, dst.size)
                        for src, dst in pairs]
    table = rows.reshape(-1).view(np.dtype(('V', rows.nbytes)))
    nmax = max(dst.size for src, dst in pairs)
    grid = (max(1, (nmax + _TPB * _WORDS_PER_THREAD - 1)
                // (_TPB * _WORDS_PER_THREAD)), len(pairs))
    kernel = get_kernel('bandwidth_glue', 'glue_add_arrays')

    def launch():
        kernel(grid, (_TPB,), (table,))

    if len(cached) >= _ADD_LAUNCHES_KEPT:
        cached.pop(next(iter(cached)))
    cached[key] = launch
    return launch


def total_theta(state):
    """Construct ``thb + thp`` with four values per thread."""
    thb, thp = state.thb, state.thp
    if (not _supported((thb, thp)) or thp.ndim != 3
            or thb.shape not in (thp.shape, (thp.shape[0],))
            or not thp.size):
        return (state.prognostic_theta() if getattr(state, "use_theta_m", 0)
                else state.total_theta())
    # Keep the original total_theta temporary's lifetime and pool reuse.
    out = cp.empty_like(thp)
    kernel = get_kernel('bandwidth_glue', 'glue_total_theta')
    kernel(((thp.size + _TPB * _WORDS_PER_THREAD - 1)
            // (_TPB * _WORDS_PER_THREAD),), (_TPB,),
           (thb, thp, out, np.uint64(thp.size),
            np.int32(thp.shape[1] * thp.shape[2]), np.int32(thb.ndim == 3)))
    return out


def capture_theta_forcing(state):
    """Fuse the eager theta-rate export, preserving every FP32 boundary."""
    dst = state.rthften
    arrays = (state.rth_t, state.mub2d, state.mup, state.c1h, state.c2h,
              state.msft, dst)
    if not _supported(arrays) or state.rth_t.ndim != 3:
        return False
    nz, ny, nx = state.rth_t.shape
    if (dst.shape != (nz, ny, nx) or not dst.size
            or any(a.shape != (ny, nx) for a in arrays[1:3] + arrays[5:6])
            or any(a.shape != (nz,) for a in arrays[3:5])
            or any(_overlap(dst, a) for a in arrays[:-1])):
        return False
    kernel = get_kernel('bandwidth_glue', 'glue_capture_theta_forcing')
    kernel(((dst.size + _TPB * _WORDS_PER_THREAD - 1)
            // (_TPB * _WORDS_PER_THREAD),), (_TPB,),
           (*arrays, np.uint64(dst.size), np.int32(ny * nx),
            np.int32(state.has_msf)))
    return True
