"""Binary64 ``sum`` on the Metal GPU, word for word NumPy's.

NumPy sums a C-contiguous binary64 array as ``0.0 + pairwise(a)``: below 8
elements a running sum from ``0.``, up to 128 eight running sums (one per
lane) folded ``((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`` plus the tail, and above
that the two halves (the first ``n // 2`` rounded down to a multiple of 8)
summed separately and added.  The split depends on ``n`` alone, so the tree
is a fixed order: :func:`_plan` lays it out once per length (the leaves, and
the joins grouped by depth), one kernel sums every leaf, and one kernel per
depth, deepest first, adds each join's two children -- deterministic partial
sums and a fixed-order final reduction, every addition in soft binary64
(woof/backend/metal/f64_soft.h, round to nearest even, subnormals kept).  So
the words are NumPy's, a NaN only having to be a NaN, as for the facade's
other binary64 kernels.  tests/test_metal_facade_f64_sum.py.

That order is what ``WOOF_DETERMINISTIC=1`` (and exact or strict numerics,
woof/determinism.py) selects.  The default (user decision 2026-12-13: the
fastest route) is a two-pass block sum, about a quarter quicker: ``_GRID``
blocks of ``_TPB`` threads, each thread a running sum over a grid stride, each
block a shared-memory halving tree, then one block the same over the block
sums.  Its order is fixed by the launch shape, so it too gives the same words
on every run, but not NumPy's (the last bits differ).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

#: NumPy's PW_BLOCKSIZE (numpy/_core/src/umath/loops_utils.h.src)
_BLOCK = 128
#: below this many elements the host sum is quicker than ~20 launches
MIN_DEVICE = 1 << 14
_TPB = 256
#: the default route's first-pass blocks (_block_sum)
_GRID = 512

_SOURCE = r"""
extern "C" __global__ void woof_f64sum_blocks(const double* a, double* part, long long n) {
  __shared__ double sh[256];
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long stride = (long long)gridDim.x * blockDim.x;
  double acc = 0.0;
  for (; i < n; i += stride) acc += a[i];
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int h = 128; h > 0; h >>= 1) {
    if (threadIdx.x < h) sh[threadIdx.x] += sh[threadIdx.x + h];
    __syncthreads();
  }
  if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

extern "C" __global__ void woof_f64sum_leaves(const double* a, const long long* lo, const int* len,
                                              double* s, long long nleaf, long long root, double* out) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nleaf) return;
  const double* p = a + lo[t];
  long long n = len[t];
  double res;
  if (n < 8) {
    res = 0.0;
    for (long long i = 0; i < n; i++) res += p[i];
  } else {
    double r0 = p[0], r1 = p[1], r2 = p[2], r3 = p[3], r4 = p[4], r5 = p[5], r6 = p[6], r7 = p[7];
    long long i = 8;
    for (; i < n - (n % 8); i += 8) {
      r0 += p[i + 0]; r1 += p[i + 1]; r2 += p[i + 2]; r3 += p[i + 3];
      r4 += p[i + 4]; r5 += p[i + 5]; r6 += p[i + 6]; r7 += p[i + 7];
    }
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < n; i++) res += p[i];
  }
  if (t == root) { res = 0.0 + res; out[0] = res; }
  s[t] = res;
}

extern "C" __global__ void woof_f64sum_joins(double* s, const int* join, long long first, long long m,
                                             long long root, double* out) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m) return;
  const int* j = join + 3 * (first + t);
  double res = s[j[1]] + s[j[2]];
  if (j[0] == root) { res = 0.0 + res; out[0] = res; }
  s[j[0]] = res;
}

extern "C" __global__ void woof_f64sum_row_leaves(const double* a, const long long* lo, const int* len,
                                                  double* s, long long nleaf, long long rows, long long r,
                                                  long long nodes, long long root, double* out) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nleaf * rows) return;
  long long row = t / nleaf, leaf = t - row * nleaf;
  const double* p = a + row * r + lo[leaf];
  long long n = len[leaf];
  double res;
  if (n < 8) {
    res = 0.0;
    for (long long i = 0; i < n; i++) res += p[i];
  } else {
    double r0 = p[0], r1 = p[1], r2 = p[2], r3 = p[3], r4 = p[4], r5 = p[5], r6 = p[6], r7 = p[7];
    long long i = 8;
    for (; i < n - (n % 8); i += 8) {
      r0 += p[i + 0]; r1 += p[i + 1]; r2 += p[i + 2]; r3 += p[i + 3];
      r4 += p[i + 4]; r5 += p[i + 5]; r6 += p[i + 6]; r7 += p[i + 7];
    }
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < n; i++) res += p[i];
  }
  if (leaf == root) { res = 0.0 + res; out[row] = res; }
  s[row * nodes + leaf] = res;
}

extern "C" __global__ void woof_f64sum_row_joins(double* s, const int* join, long long first, long long m,
                                                 long long rows, long long nodes, long long root, double* out) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m * rows) return;
  long long row = t / m;
  const int* j = join + 3 * (first + (t - row * m));
  double* q = s + row * nodes;
  double res = q[j[1]] + q[j[2]];
  if (j[0] == root) { res = 0.0 + res; out[row] = res; }
  q[j[0]] = res;
}

extern "C" __global__ void woof_f64sum_columns(const double* a, double* out, long long outer, long long r,
                                               long long inner) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= outer * inner) return;
  long long o = t / inner, b = t - o * inner;
  const double* p = a + o * r * inner + b;
  double acc = 0.0;
  for (long long i = 0; i < r; i++) acc += p[i * inner];
  out[t] = acc;
}
"""


@lru_cache(maxsize=64)
def _plan(n: int):
    """NumPy's pairwise tree over ``n`` elements: the leaves' starts and
    lengths in index order (node ids 0..L-1), the joins as (node, left,
    right) rows deepest first, each depth's [first, end) rows, the node count
    and the root's id."""
    lo = np.zeros(1, np.int64)
    ln = np.array([n], np.int64)
    ids = np.zeros(1, np.int64)          # the nodes' provisional ids (breadth first)
    leaf_lo, leaf_ln, leaf_id = [], [], []
    levels = []                          # per depth: (node, left, right) provisional ids
    nxt = 1
    while lo.size:
        leaf = ln <= _BLOCK
        leaf_lo.append(lo[leaf]); leaf_ln.append(ln[leaf]); leaf_id.append(ids[leaf])
        lo, ln, ids = lo[~leaf], ln[~leaf], ids[~leaf]
        if not lo.size:
            break
        n2 = ln // 2
        n2 -= n2 % 8
        k = lo.size
        left = nxt + 2 * np.arange(k, dtype=np.int64)
        nxt += 2 * k
        levels.append(np.stack([ids, left, left + 1], axis=1))
        lo = np.stack([lo, lo + n2], axis=1).ravel()
        ln = np.stack([n2, ln - n2], axis=1).ravel()
        ids = np.stack([left, left + 1], axis=1).ravel()
    leaf_lo = np.concatenate(leaf_lo)
    leaf_ln = np.concatenate(leaf_ln)
    leaf_id = np.concatenate(leaf_id)
    order = np.argsort(leaf_lo, kind="stable")
    nleaf = order.size
    # final ids: leaves 0..L-1 in index order, then the joins
    final = np.empty(nxt, np.int64)
    final[leaf_id[order]] = np.arange(nleaf)
    joins = [j for j in levels]
    internal = np.concatenate([j[:, 0] for j in joins]) if joins else np.zeros(0, np.int64)
    final[internal] = nleaf + np.arange(internal.size)
    rows, bounds, at = [], [], 0
    for j in reversed(joins):
        rows.append(final[j])
        bounds.append((at, at + j.shape[0]))
        at += j.shape[0]
    join = (np.concatenate(rows) if rows else np.zeros((0, 3), np.int64)).astype(np.int32)
    root = int(final[0])
    if nxt >= 2 ** 31:
        raise ValueError("binary64 device sum: too many tree nodes for int32 ids")
    return (leaf_lo[order].astype(np.int64), leaf_ln[order].astype(np.int32), join.ravel(),
            tuple(bounds), nxt, root)


@lru_cache(maxsize=1)
def _kernels():
    from woof.backend.facade import RawModule
    m = RawModule(code=_SOURCE)
    return m.get_function("woof_f64sum_leaves"), m.get_function("woof_f64sum_joins"), \
        m.get_function("woof_f64sum_blocks"), m.get_function("woof_f64sum_row_leaves"), \
        m.get_function("woof_f64sum_row_joins"), m.get_function("woof_f64sum_columns")


@lru_cache(maxsize=64)
def _device_plan(n: int):
    from woof.backend.facade._ops import from_host
    leaf_lo, leaf_ln, join, bounds, nodes, root = _plan(n)
    return from_host(leaf_lo), from_host(leaf_ln), from_host(join), bounds, nodes, root, leaf_lo.size


def device_sum(a):
    """The sum of a C-contiguous binary64 facade array as a 0-d facade array
    computed on the GPU: NumPy's ``0.0 + pairwise(a)`` under determinism,
    else the block sum (module docstring)."""
    from woof.determinism import enabled
    return _pairwise_sum(a) if enabled() else _block_sum(a)


def _block_sum(a):
    from woof.backend.facade._ops import empty
    n = int(a.size)
    blocks = _kernels()[2]
    part = empty((_GRID,), np.float64)
    out = empty((1,), np.float64)
    blocks((_GRID,), (_TPB,), (a.reshape(n), part, np.int64(n)))
    blocks((1,), (_TPB,), (part, out, np.int64(_GRID)))
    return out.reshape(())


def _pairwise_sum(a):
    from woof.backend.facade._ops import empty
    n = int(a.size)
    d_lo, d_ln, d_join, bounds, nodes, root, nleaf = _device_plan(n)
    leaves, joins = _kernels()[:2]
    s = empty((nodes,), np.float64)
    out = empty((), np.float64)    # the root's words, apart from the node buffer
    flat = a.reshape(n)
    leaves(((nleaf + _TPB - 1) // _TPB,), (_TPB,),
           (flat, d_lo, d_ln, s, np.int64(nleaf), np.int64(root), out))
    for first, end in bounds:
        m = end - first
        joins(((m + _TPB - 1) // _TPB,), (_TPB,),
              (s, d_join, np.int64(first), np.int64(m), np.int64(root), out))
    return out


def _layout(shape, axes):
    """``(outer, r, inner)``: NumPy's iteration over a C-contiguous array of
    ``shape`` reducing ``axes``, with the size-1 axes dropped and neighbours
    of a kind merged, when it is ``outer`` kept, ``r`` reduced, ``inner``
    kept; else None (two reduced blocks apart)."""
    runs = []
    for i, n in enumerate(shape):
        if n == 1:
            continue
        kind = i in axes
        if runs and runs[-1][0] == kind:
            runs[-1][1] *= n
        else:
            runs.append([kind, n])
    kinds, sizes = tuple(k for k, _ in runs), [n for _, n in runs]
    return {(): (1, 1, 1), (True,): (1, sizes[0], 1) if sizes else None,
            (False,): (sizes[0], 1, 1) if sizes else None,
            (False, True): tuple(sizes) + (1,), (True, False): (1,) + tuple(sizes),
            (False, True, False): tuple(sizes)}.get(kinds)


#: A reduced block followed by kept axes is a running sum per output (NumPy's
#: order), serial over the block: one GPU thread per output at about 1 us a
#: soft-f64 add.  With fewer than COLUMNS_MIN outputs over a block longer than
#: COLUMNS_SERIAL_MAX the host is faster (facade64_bench: 64 outputs of 16384
#: took 16.7 ms on the GPU against 1.0 ms on the host), so those stay there.
COLUMNS_MIN = 1024
COLUMNS_SERIAL_MAX = 64


def axis_sum(a, axes):
    """NumPy's ``sum`` of the binary64 facade array ``a`` over ``axes``, in
    NumPy's order for a C-contiguous array (callers pass no other), flat over the kept elements in C order; None when the layout is
    not one :func:`_layout` takes.  A reduced block last is NumPy's pairwise
    sum of each row (``0.0 + pairwise(row)``, the tree :func:`_plan` lays
    out, one thread per leaf or join of every row); a block followed by kept
    axes is a running sum from 0.0 per output, in order."""
    from woof.backend.facade._ops import ascontiguousarray, empty
    lay = _layout(a.shape, axes)
    if lay is None:
        return None
    outer, r, inner = lay
    if inner > 1 and outer * inner < COLUMNS_MIN and r > COLUMNS_SERIAL_MAX:
        return None
    flat = ascontiguousarray(a).reshape(outer * r * inner)
    out = empty((outer * inner,), np.float64)
    k = _kernels()
    if inner > 1:
        n = outer * inner
        k[5](((n + _TPB - 1) // _TPB,), (_TPB,), (flat, out, np.int64(outer), np.int64(r), np.int64(inner)))
        return out
    d_lo, d_ln, d_join, bounds, nodes, root, nleaf = _device_plan(r)
    s = empty((outer * nodes,), np.float64)
    t = nleaf * outer
    k[3](((t + _TPB - 1) // _TPB,), (_TPB,), (flat, d_lo, d_ln, s, np.int64(nleaf), np.int64(outer), np.int64(r),
                                            np.int64(nodes), np.int64(root), out))
    for first, end in bounds:
        t = (end - first) * outer
        k[4](((t + _TPB - 1) // _TPB,), (_TPB,), (s, d_join, np.int64(first), np.int64(end - first),
                                                np.int64(outer), np.int64(nodes), np.int64(root), out))
    return out
