"""Scatter-adds for the 4dvar's adjoints: atomic by default, ordered under ``WOOF_DETERMINISTIC=1``.

``cp.add.at`` and the adjoint kernels' ``atomicAdd`` add each contribution to its target as the threads
finish, so a target that takes more than one contribution gets its float32 sum in a different order (and
last bits) on each run.  That is the default (the fastest route, user decision 2026-12-13).  With
``WOOF_DETERMINISTIC=1`` (or exact or strict numerics, :mod:`woof.determinism`) :func:`add_at` sums each
target's contributions in index order instead, the order of a serial loop (``np.add.at``'s), so two runs
give the same words.  The ordered route never runs unless the switch is on, so the default's words do not
move.

A :class:`ScatterPlan` groups the contributions by target once (a sort on a unique key, so no stability
is assumed); callers whose indices are fixed (mesh connectivity, observation cells) keep the plan.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import cupy as cp
import numpy as np

_SRC = r"""
// One thread per (target, column): the target's contributions in entry order, rounded at each add.
extern "C" __global__ void ordered_add_at_f32(
    const int nTarget, const int inner, const int dstride,
    const int* __restrict__ target, const int* __restrict__ start, const int* __restrict__ entry,
    const float* __restrict__ vals, float* __restrict__ dst
) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= nTarget * inner) return;
    int r = t / inner, j = t - r * inner;
    int i = (target[r] * inner + j) * dstride;
    float acc = dst[i];
    for (int e = start[r]; e < start[r + 1]; ++e) acc = __fadd_rn(acc, vals[entry[e] * inner + j]);
    dst[i] = acc;
}
"""

_MOD = None


def deterministic() -> bool:
    """Whether the ordered routes are selected (read at each call, so a test may flip it)."""
    try:
        from woof.determinism import enabled
    except ImportError:     # a recast-woof without the switch: the variable alone
        return os.environ.get("WOOF_DETERMINISTIC", "0").strip() == "1"
    return enabled()


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_SRC, options=("--std=c++17",))
    return _MOD


@dataclass(frozen=True)
class ScatterPlan:
    """Contributions grouped by target: ``entry[start[r]:start[r + 1]]`` are the contribution numbers that
    go to ``target[r]``, ascending."""

    n: int
    target: cp.ndarray
    start: cp.ndarray
    entry: cp.ndarray


def plan(idx: cp.ndarray) -> ScatterPlan:
    """The plan for adding contribution ``i`` to target ``idx[i]`` (``idx`` flattened)."""
    flat = cp.asarray(idx).ravel().astype(cp.int64)
    n = int(flat.size)
    if n == 0:
        z = cp.zeros((0,), dtype=cp.int32)
        return ScatterPlan(0, z, cp.zeros((1,), dtype=cp.int32), z)
    if n >= 2 ** 31:
        raise ValueError(f"ordered scatter: {n} contributions exceed the int32 entry range")
    entry = cp.argsort(flat * n + cp.arange(n, dtype=cp.int64))
    ordered = flat[entry]
    heads = cp.flatnonzero(cp.concatenate([cp.ones(1, dtype=bool), ordered[1:] != ordered[:-1]]))
    start = cp.concatenate([heads, cp.asarray([n], dtype=heads.dtype)]).astype(cp.int32)
    return ScatterPlan(n, ordered[heads].astype(cp.int32), start, entry.astype(cp.int32))


def apply(p: ScatterPlan, dst: cp.ndarray, vals: cp.ndarray) -> None:
    """``dst[target] += vals`` along axis 0 of ``dst`` in the plan's order.  ``dst`` is float32, 1-D (any
    positive stride) or C-contiguous; ``vals`` has ``p.n`` rows of ``dst.shape[1:]`` (or is broadcast to them)."""
    if p.n == 0:
        return
    if dst.dtype != cp.float32:
        raise TypeError(f"ordered scatter: dst dtype {dst.dtype} (float32 only)")
    inner = int(np.prod(dst.shape[1:], dtype=np.int64)) if dst.ndim > 1 else 1
    if dst.ndim == 1:
        dstride = dst.strides[0] // dst.itemsize
        if dstride <= 0:
            raise ValueError("ordered scatter: a 1-D dst needs a positive stride")
    elif dst.flags.c_contiguous:
        dstride = 1
    else:
        raise ValueError("ordered scatter: a multi-dimensional dst must be C-contiguous")
    v = cp.asarray(vals, dtype=dst.dtype)
    if dst.ndim == 1 and v.ndim > 1:
        v = v.ravel()
    v = cp.ascontiguousarray(cp.broadcast_to(v, (p.n,) + tuple(dst.shape[1:])))
    nt = int(p.target.size)
    if max(p.n, int(dst.shape[0])) * inner * dstride >= 2 ** 31:
        raise ValueError("ordered scatter: offsets exceed the int32 range")
    tpb = 256
    _mod().get_function("ordered_add_at_f32")(
        ((nt * inner + tpb - 1) // tpb,), (tpb,),
        (np.int32(nt), np.int32(inner), np.int32(dstride), p.target, p.start, p.entry, v, dst),
    )


def add_at(dst: cp.ndarray, idx: cp.ndarray, vals, p: Optional[ScatterPlan] = None) -> None:
    """``cp.add.at(dst, idx, vals)`` (one index array, on axis 0): atomic by default, ordered (index order)
    under ``WOOF_DETERMINISTIC=1``.  ``p`` is ``plan(idx)`` when the caller keeps one."""
    if not deterministic():
        cp.add.at(dst, idx, vals)
        return
    apply(plan(idx) if p is None else p, dst, vals)
