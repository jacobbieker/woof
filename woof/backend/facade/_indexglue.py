"""Index glue on the Metal GPU, word for word NumPy's.

The facade ran these on the host copy of the array; they now run on the GPU
and give NumPy's words (a NaN only has to be a NaN):

* ``nonzero`` (``where(cond)``, ``flatnonzero``, a boolean mask index): the
  positions by a prefix count of the mask, after one scalar read of the
  count (CuPy reads it too, to size the result);
* ``take``: MLX's gather of the elements' words.  An out-of-range index
  wraps, as CuPy's does (NumPy raises);
* ``add.at`` (``cupyx.scatter_add``) on binary64: the updates sorted by
  target and, for one target, by their order, then each target's run summed
  in that order from the target's word, so a repeated index adds in NumPy's
  order;
* ``cumsum`` of integers and bool (exact in any order) and of binary64 along
  an axis with more than one line (NumPy's running sum per line, one thread
  each);
* ``searchsorted`` and stable ``argsort`` (``kind="stable"``/``"mergesort"``)
  on keys ordering the words as NumPy compares them (-0 equal to +0, a NaN
  above everything); ``sort`` of integers and bool.

The default ``argsort``/``sort`` of floats (NumPy's quicksort, which orders
ties, and so -0 against +0, in its own way) run on the GPU in fast mode only
(user decision 2026-12-18): the stable order above, so tied keys keep their
index order where NumPy's may not, and ``sort`` gathers the words in that
order (the values are NumPy's; a -0 and a +0, or two NaN payloads, can trade
places).  The result is the same on every run, so ``WOOF_DETERMINISTIC=1``
keeps it; exact mode and strict numerics keep NumPy's host route
(woof.backend.facade._ops._f64_fast).  Everything here returns None when it
does not apply, and the caller keeps the host route.
tests/test_metal_facade_index_glue.py, tests/test_metal_facade_fast_sort.py.
"""

from __future__ import annotations

import numpy as np

from woof.backend.facade._array import ndarray

_F64 = np.dtype(np.float64)
_F32 = np.dtype(np.float32)
_KERNELS: dict = {}


def _mx():
    import mlx.core as mx
    return mx


def _metal() -> bool:
    from woof import backend
    return backend.active() == "mlx"


def _wrap(values, dtype) -> ndarray:
    from woof.backend.facade._ops import _wrap as wrap
    return wrap(values, np.dtype(dtype), fresh=True)


def _real(a) -> bool:
    """bool, integers, binary32 and binary64 (WOOF_METAL_F64_HOST=1 keeps
    binary64 on the host); float16 keeps the host route."""
    if not isinstance(a, ndarray) or a.dtype.kind not in "biuf" or a.dtype.itemsize > 8:
        return False
    if a.dtype.kind == "f":
        from woof.backend.facade import _f64words
        return a.dtype == np.float32 or (a.dtype == _F64 and _f64words.on())
    return True


def _truth(a: ndarray):
    """``a != 0`` from the words (a binary32/binary64 subnormal is nonzero,
    a NaN is nonzero), as an mx bool array of ``a``'s shape."""
    mx = _mx()
    v = a._values()
    if a.dtype == _F64:
        return (v << mx.array(np.uint64(1))) != mx.array(np.uint64(0))
    if a.dtype == _F32:
        return (v.view(mx.uint32) << mx.array(np.uint32(1))) != mx.array(np.uint32(0))
    if a.dtype == np.bool_:
        return v
    return v != 0


# ---------------------------------------------------------------- nonzero

_NONZERO = r"""
extern "C" __global__ void woof_nonzero_from_scan(const int* c, long long* out, long long n, long long total) {
  long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= total) return;
  int key = (int)(j + 1);
  long long lo = 0, hi = n;
  while (lo < hi) {
    long long mid = (lo + hi) >> 1;
    if (c[mid] < key) lo = mid + 1; else hi = mid;
  }
  out[j] = lo;
}
"""


def flat_nonzero(a):
    """The flat C-order positions of ``a``'s nonzero elements (an mx int64
    array), or None."""
    if not _metal() or not _real(a) or a.ndim == 0:
        return None
    mx = _mx()
    m = _truth(a).reshape(-1)
    n = m.size
    if n == 0:
        return mx.zeros((0,), dtype=mx.int64)
    if n >= 2 ** 31 - 1:
        return None
    c = mx.cumsum(m.astype(mx.int32))
    total = int(c[-1].item())
    if total == 0:
        return mx.zeros((0,), dtype=mx.int64)
    # the j-th position is the first whose running count reaches j + 1: a
    # binary search per output over the scan, no scatter
    fn = _KERNELS.get("nonzero")
    if fn is None:
        from woof.backend.facade import RawModule
        fn = _KERNELS["nonzero"] = RawModule(code=_NONZERO).get_function("woof_nonzero_from_scan")
    out = _wrap(mx.zeros((total,), dtype=mx.int64), np.int64)
    fn(((total + 255) // 256,), (256,), (_wrap(c, np.int32), out, np.int64(n), np.int64(total)))
    return out._values()


def nonzero(a):
    """NumPy's ``nonzero(a)``: one int64 array of positions per axis, or None."""
    flat = flat_nonzero(a)
    if flat is None:
        return None
    if a.ndim == 0:
        # NumPy 2 refuses a 0-d nonzero; the host route raises its error
        return None
    out, stride = [], 1
    strides = []
    for n in reversed(a.shape):
        strides.append(stride)
        stride *= n
    for n, s in zip(a.shape, reversed(strides)):
        out.append(_wrap((flat // s) % n if n else flat, np.int64))
    return tuple(out)


# ---------------------------------------------------------------- take

def _index_values(indices):
    mx = _mx()
    # (a uint64 index past int64 would wrap; the host route refuses it)
    if isinstance(indices, ndarray):
        if indices.dtype.kind not in "iu" or indices.dtype == np.uint64:
            return None
        return indices._values().astype(mx.int64)
    host = np.asarray(indices)
    if (host.dtype.kind not in "iu" or host.dtype == np.uint64) and not (host.size == 0):
        return None
    return mx.array(host.astype(np.int64))


def take(a, indices, axis=None, mode="raise"):
    """``take`` as a gather of words, or None."""
    if not _metal() or not isinstance(a, ndarray) or a.dtype == np.complex128:
        return None
    if a.dtype == _F64 and not _real(a):
        return None
    if mode not in ("raise", "wrap", "clip"):
        return None
    idx = _index_values(indices)
    if idx is None:
        return None
    mx = _mx()
    v = a._values()
    if axis is None:
        v, ax = v.reshape(-1), 0
    else:
        if not -max(a.ndim, 1) <= int(axis) < max(a.ndim, 1) or a.ndim == 0:
            return None
        ax = int(axis) % a.ndim
    n = v.shape[ax]
    if n == 0:
        return None
    if mode == "raise" and idx.size and bool(mx.any((idx < -n) | (idx >= n)).item()):
        return None     # (the host route raises NumPy's IndexError)
    idx = mx.clip(idx, 0, n - 1) if mode == "clip" else mx.remainder(idx, n)
    return _wrap(mx.take(v, idx, axis=ax), a.dtype)


# ---------------------------------------------------------------- add.at

_ADD_AT = r"""
extern "C" __global__ void woof_f64_add_at(double* a, const long long* pos, const double* b, long long n) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  long long p = pos[t];
  if (t > 0 && pos[t - 1] == p) return;
  double acc = a[p];
  for (long long j = t; j < n && pos[j] == p; j++) acc += b[j];
  a[p] = acc;
}
"""


def add_at_f64(a: ndarray, items, b) -> bool:
    """``np.add.at(a, items, b)`` for a C-contiguous binary64 ``a``, ``items``
    some leading full slices then one integer index array: the updates in
    NumPy's order per target.  False when it does not apply."""
    from woof.backend.facade import _f64words
    if not _f64words.on() or a.dtype != _F64 or not a.is_c_contiguous() or a.size == 0:
        return False
    lead = 0
    while lead < len(items) and isinstance(items[lead], slice) and items[lead] == slice(None):
        lead += 1
    if lead != len(items) - 1 or not isinstance(items[lead], ndarray) or items[lead].dtype.kind not in "iu":
        return False
    mx = _mx()
    n = a.shape[lead]
    lshape, tshape = a.shape[:lead], a.shape[lead + 1:]
    if items[lead].dtype == np.uint64:
        return False
    k = items[lead]._values().astype(mx.int64)
    if k.size and bool(mx.any((k < -n) | (k >= n)).item()):
        return False    # (the host route raises NumPy's IndexError)
    k = mx.where(k < 0, k + n, k)
    ushape = lshape + tuple(k.shape) + tshape
    L, S, T = int(np.prod(lshape)), int(k.size), int(np.prod(tshape))
    U = L * S * T
    if U == 0:
        return True
    if U >= 2 ** 31 or a.size * U >= 2 ** 62:
        return False
    bw = _f64words.words(b)
    if bw is None:
        return False
    try:
        bw = mx.broadcast_to(bw, ushape).reshape(-1)
    except ValueError:
        return False
    l_ = mx.arange(L, dtype=mx.int64).reshape(L, 1, 1)
    t_ = mx.arange(T, dtype=mx.int64).reshape(1, 1, T)
    pos = ((l_ * n + k.reshape(1, S, 1)) * T + t_).reshape(-1)
    order = mx.argsort(pos * U + mx.arange(U, dtype=mx.int64))
    sp, sb = mx.take(pos, order), mx.take(bw, order)
    fn = _KERNELS.get("add_at")
    if fn is None:
        from woof.backend.facade import RawModule
        fn = _KERNELS["add_at"] = RawModule(code=_ADD_AT).get_function("woof_f64_add_at")
    tpb = 256
    fn(((U + tpb - 1) // tpb,), (tpb,), (a, _wrap(sp, np.int64), _wrap(sb, _F64), np.int64(U)))
    return True


# ---------------------------------------------------------------- cumsum

_CUMSUM = r"""
extern "C" __global__ void woof_f64_cumsum_lines(const double* a, double* out, long long outer, long long r,
                                                 long long inner) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= outer * inner) return;
  long long o = t / inner, b = t - o * inner;
  const double* p = a + o * r * inner + b;
  double* q = out + o * r * inner + b;
  double acc = p[0];
  q[0] = acc;
  for (long long i = 1; i < r; i++) { acc += p[i * inner]; q[i * inner] = acc; }
}
"""
#: A binary64 running sum is serial along its line (its words are the order's),
#: one GPU thread per line at about 1 us a soft-f64 step on an M-series GPU,
#: where the host's NumPy takes a few ns an element.  So lines longer than
#: CUMSUM_SERIAL_MAX go to the GPU only when there are at least
#: CUMSUM_MIN_LINES of them (facade64_bench: 8 lines of 131072 took 113 ms on
#: the GPU against 3.7 ms on the host).
CUMSUM_SERIAL_MAX = 64
CUMSUM_MIN_LINES = 256


def cumsum(a, axis=None, dtype=None):
    """NumPy's ``cumsum`` on the GPU, or None."""
    if not _metal() or not _real(a) or a.size == 0:
        return None
    mx = _mx()
    if axis is not None:
        if a.ndim == 0 or not -a.ndim <= int(axis) < a.ndim:
            return None
        ax = int(axis) % a.ndim
    flat = axis is None or a.ndim <= 1
    if a.dtype.kind in "biu":
        rdt = np.cumsum(np.zeros(1, a.dtype), dtype=dtype).dtype
        if rdt.kind not in "iu":
            return None
        from woof.backend.facade._array import storage_mx_dtype
        v = a._values().astype(storage_mx_dtype(rdt))
        v = v.reshape(-1) if flat else v
        return _wrap(mx.cumsum(v, axis=0 if flat else ax), rdt)
    if a.dtype != _F64 or (dtype is not None and np.dtype(dtype) != _F64):
        return None
    from woof.backend.facade import _f64words
    if not _f64words.on():
        return None
    from woof.backend.facade._ops import ascontiguousarray, empty
    shape = (a.size,) if flat else a.shape
    ax = 0 if flat else ax
    outer = int(np.prod(shape[:ax]))
    r = shape[ax]
    inner = int(np.prod(shape[ax + 1:]))
    if outer * inner < CUMSUM_MIN_LINES and r > CUMSUM_SERIAL_MAX:
        return None
    src = ascontiguousarray(a).reshape(shape)
    out = empty(shape, _F64)
    fn = _KERNELS.get("cumsum")
    if fn is None:
        from woof.backend.facade import RawModule
        fn = _KERNELS["cumsum"] = RawModule(code=_CUMSUM).get_function("woof_f64_cumsum_lines")
    lines = outer * inner
    fn(((lines + 255) // 256,), (256,), (src, out, np.int64(outer), np.int64(r), np.int64(inner)))
    return out


# ---------------------------------------------------------------- keys, search and sort

def _keys(values, dtype):
    """uint64 keys ordering ``values`` (an mx array in ``dtype``'s storage) as
    NumPy compares them in a sort: -0 equal to +0, every NaN equal and above
    +inf; integers in their order."""
    mx = _mx()
    u64 = lambda x: mx.array(np.uint64(x))
    if dtype == _F64 or dtype == _F32:
        w = values if dtype == _F64 else values.view(mx.uint32).astype(mx.uint64) << u64(32)
        mag = w & u64((1 << 63) - 1)
        nan = mag > u64(0x7FF0000000000000 if dtype == _F64 else 0x7F80000000000000)
        w = mx.where(mag == u64(0), u64(0), w)
        k = mx.where((w >> u64(63)) == u64(1), ~w, w | u64(1 << 63))
        return mx.where(nan, u64((1 << 64) - 1), k)
    if dtype == np.bool_ or dtype.kind == "u":
        return values.astype(mx.uint64)
    if dtype.kind == "i":
        return values.astype(mx.int64).view(mx.uint64) ^ u64(1 << 63)
    return None


_SEARCH = r"""
extern "C" __global__ void woof_searchsorted(const unsigned long long* k, const unsigned long long* q,
                                             long long* out, long long n, long long m, int right) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m) return;
  unsigned long long v = q[t];
  long long lo = 0, hi = n;
  while (lo < hi) {
    long long mid = lo + ((hi - lo) >> 1);
    bool go = right ? (k[mid] <= v) : (k[mid] < v);
    if (go) lo = mid + 1; else hi = mid;
  }
  out[t] = lo;
}
"""


def _operand(x, dtype):
    """``x`` (facade, host array or scalar) as an mx array in ``dtype``'s
    storage, when that conversion is NumPy's (exact), else None."""
    mx = _mx()
    if isinstance(x, ndarray):
        if x.dtype == dtype:
            return x._values()
        if dtype == _F64 and x.dtype.kind in "biuf":
            from woof.backend.facade import _f64words
            return _f64words.words(x)
        return None
    host = np.asarray(x)
    if np.result_type(dtype, host) != dtype:
        return None
    from woof.backend.facade._array import to_storage_values
    return to_storage_values(np.ascontiguousarray(host.astype(dtype))).reshape(host.shape)


def searchsorted(a, v, side="left"):
    if not _metal() or not _real(a) or a.ndim != 1 or side not in ("left", "right"):
        return None
    q = _operand(v, a.dtype)
    if q is None:
        return None
    mx = _mx()
    ka, kq = _keys(a._values(), a.dtype), _keys(q, a.dtype)
    if ka is None or kq is None:
        return None
    if a.size == 0:
        return _wrap(mx.zeros(tuple(kq.shape), dtype=mx.int64), np.int64)
    shape = tuple(kq.shape)
    m = int(np.prod(shape)) if shape else 1
    out = mx.zeros((m,), dtype=mx.int64)
    fn = _KERNELS.get("search")
    if fn is None:
        from woof.backend.facade import RawModule
        fn = _KERNELS["search"] = RawModule(code=_SEARCH).get_function("woof_searchsorted")
    o = _wrap(out, np.int64)
    if m:
        fn(((m + 255) // 256,), (256,), (_wrap(ka, np.uint64), _wrap(kq.reshape(-1), np.uint64), o,
                                         np.int64(a.size), np.int64(m), np.int32(side == "right")))
    return o.reshape(shape)


def _stable_order(k, axis):
    """Stable ascending order of uint64 keys along ``axis`` (int64)."""
    mx = _mx()
    n = k.shape[axis]
    shape = [1] * k.ndim
    shape[axis] = n
    idx = mx.arange(n, dtype=mx.uint64).reshape(shape)
    if n >= 2 ** 32:
        return None
    # the keys' rank among the line's sorted keys fits 32 bits: (rank, index) is unique
    srt = mx.sort(k, axis=axis)
    rank = _ranks(srt, k, axis)
    if rank is None:
        return None
    return mx.argsort((rank << mx.array(np.uint64(32))) | idx, axis=axis).astype(mx.int64)


def _ranks(srt, k, axis):
    """For each key, the count of keys below it in its line (``srt`` the
    line's sorted keys): a searchsorted per line."""
    mx = _mx()
    srt_m = mx.moveaxis(srt, axis, -1)
    k_m = mx.moveaxis(k, axis, -1)
    lines = int(np.prod(srt_m.shape[:-1])) if srt_m.ndim > 1 else 1
    n = srt_m.shape[-1]
    fn = _KERNELS.get("rank")
    if fn is None:
        from woof.backend.facade import RawModule
        fn = _KERNELS["rank"] = RawModule(code=_RANK).get_function("woof_line_rank")
    s = _wrap(mx.contiguous(srt_m).reshape(-1), np.uint64)
    q = _wrap(mx.contiguous(k_m).reshape(-1), np.uint64)
    out = _wrap(mx.zeros((lines * n,), dtype=mx.uint64), np.uint64)
    t = lines * n
    fn(((t + 255) // 256,), (256,), (s, q, out, np.int64(n), np.int64(t)))
    return mx.moveaxis(out._values().reshape(srt_m.shape), -1, axis)


_RANK = r"""
extern "C" __global__ void woof_line_rank(const unsigned long long* s, const unsigned long long* q,
                                          unsigned long long* out, long long n, long long total) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const unsigned long long* line = s + (t / n) * n;
  unsigned long long v = q[t];
  long long lo = 0, hi = n;
  while (lo < hi) {
    long long mid = lo + ((hi - lo) >> 1);
    if (line[mid] < v) lo = mid + 1; else hi = mid;
  }
  out[t] = (unsigned long long)lo;
}
"""


def _fast_float_default(a, kind) -> bool:
    """A default-kind (``None``/"quicksort"/"heapsort") sort of binary32 or
    binary64 that fast mode runs as the stable one on the GPU."""
    if kind not in (None, "quicksort", "heapsort") or a.dtype not in (_F32, _F64):
        return False
    from woof.backend.facade._ops import _f64_fast
    return _f64_fast()


def argsort(a, axis=-1, kind=None):
    """A stable ``argsort`` (``kind`` "stable" or "mergesort"; for integers
    and bool, whose ties NumPy's default kind also leaves in index order only
    when stable, the same; in fast mode also a default-kind one of floats),
    or None."""
    if not _metal() or not _real(a):
        return None
    if kind not in ("stable", "mergesort") and not _fast_float_default(a, kind):
        return None
    mx = _mx()
    v = a._values()
    if axis is None:
        v, ax = v.reshape(-1), 0
    else:
        if a.ndim == 0 or not -a.ndim <= int(axis) < a.ndim:
            return None
        ax = int(axis) % a.ndim
    keys = _keys(v, a.dtype)
    if v.size == 0 or keys is None:
        return None
    order = _stable_order(keys, ax)
    return None if order is None else _wrap(order, np.int64)


def stable_sort(a, axis=-1):
    """The values in their stable order, on the card, or None; one of the results ``partition`` may give."""
    order = argsort(a, axis, "stable")
    if order is None:
        return None
    mx = _mx()
    if axis is None:
        return _wrap(mx.take(a._values().reshape(-1), order._values()), a.dtype)
    return _wrap(mx.take_along_axis(a._values(), order._values(), axis=int(axis) % a.ndim), a.dtype)


def sort(a, axis=-1, kind=None):
    """``sort`` of integers and bool (their words are the values, so any
    order of ties gives NumPy's), in fast mode of floats too (the words in
    their stable order), or None."""
    if not _metal() or not isinstance(a, ndarray) or a.ndim == 0:
        return None
    if a.dtype.kind == "f":
        if not _real(a) or not _fast_float_default(a, kind):
            return None
        return stable_sort(a, axis)
    if a.dtype.kind not in "biu":
        return None
    mx = _mx()
    if axis is None:
        return _wrap(mx.sort(a._values().reshape(-1)), a.dtype)
    if not -a.ndim <= int(axis) < a.ndim:
        return None
    v = a._values()
    if a.dtype == np.bool_:
        return _wrap(mx.sort(v.astype(mx.uint8), axis=int(axis)).astype(mx.bool_), a.dtype)
    return _wrap(mx.sort(v, axis=int(axis)), a.dtype)
