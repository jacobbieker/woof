"""Binary64 glue on the Metal GPU from the words, word for word NumPy's.

The facade stores binary64 as its words (``mx.uint64``) and used to run any
binary64 operation that is not one of :data:`woof.backend.facade._ops._F64_DEVICE`'s
on the host copy.  The operations here have a result IEEE 754 fixes from the
operands' words alone, so they run on the GPU as integer work on those words
(MLX's uint64/int64 operations) or as one translated kernel, and give NumPy's
words (as the Mac's arm64 NumPy computes them; a NaN only has to be a NaN, as
for the facade's other binary64 kernels):

* ``where`` (a selection of words); ``abs``, ``copysign``, ``isnan``,
  ``isinf``, ``isfinite``, ``signbit``, ``sign``; ``floor``, ``ceil``,
  ``trunc``, ``rint``/``round``; ``maximum``/``minimum`` (a NaN wins, +0 is
  above -0, as NumPy's on arm64) and ``fmax``/``fmin`` (a quiet NaN loses,
  a signaling one gives a NaN, as arm64's fmaxnm/fminnm);
* ``astype``: binary64 to binary32 (rounded to nearest even from the words,
  subnormals kept: the kernel writes the binary32 bits, which a float store
  on Metal would flush), to bool, to int32/int64 (truncating, saturating, a
  NaN to 0: arm64's conversion, which NumPy's is); integers and bool to
  binary64 (rounded to nearest even);
* the reductions ``max``/``min``/``nanmax``/``nanmin``/``any``/``all`` over
  any axes (order-free on a total order of the words), ``argmax``/``argmin``
  (the first extreme, a NaN first, -0 equal to +0) for every real dtype, and
  ``sum``/``mean`` over the axes NumPy's own order can be laid out for
  (woof.backend.facade._f64sum: a C-contiguous array's reduced axes, once
  size-1 axes are dropped and neighbours merged, being the last -- NumPy's
  pairwise sum per row -- or one block with kept axes after it -- a running
  sum from 0.0 per output, in order).

Anything else returns None and stays on the host, as does everything under
``WOOF_METAL_F64_HOST=1``.  tests/test_metal_facade_f64_words.py.
"""

from __future__ import annotations

import numpy as np

from woof.backend.facade._array import ndarray

F64 = np.dtype(np.float64)
SIGN = 1 << 63
ABS = SIGN - 1
INF = 0x7FF0000000000000
QNAN = 0x7FF8000000000000
ONE = 0x3FF0000000000000
HALF = 0x3FE0000000000000

_KERNELS: dict = {}


def _mx():
    import mlx.core as mx
    return mx


def _c(value: int):
    """A uint64 constant (a 0-d mx.array)."""
    return _mx().array(np.uint64(value))


def on() -> bool:
    from woof.backend.facade._ops import _f64_on_device
    return _f64_on_device()


def _kernel(key, ins, outs, body):
    k = _KERNELS.get(key)
    if k is None:
        from woof.backend.facade._elementwise import ElementwiseKernel
        k = _KERNELS[key] = ElementwiseKernel(ins, outs, body, "woof_f64w_" + "_".join(key))
    return k


def _wrap(values, dtype) -> ndarray:
    from woof.backend.facade._ops import _wrap as wrap
    return wrap(values, np.dtype(dtype), fresh=True)


# ---------------------------------------------------------------- operands

_INTS = tuple(np.dtype(t) for t in (np.bool_, np.int8, np.int16, np.int32, np.int64,
                                    np.uint8, np.uint16, np.uint32))


def from_int(a: ndarray) -> ndarray:
    """An integer or bool array as binary64 (rounded to nearest even, as
    NumPy's ``astype``)."""
    k = _kernel(("from", a.dtype.name), f"{a.dtype.name} a", "float64 out", "out = (double)a")
    return k(a)


def words(x):
    """``x`` as binary64 words (an mx.uint64 array; 0-d for a scalar), or
    None for an operand this module does not take (a host array, complex)."""
    mx = _mx()
    if isinstance(x, ndarray):
        if x.dtype == F64:
            return x._values()
        if x.dtype == np.float32:
            from woof.backend.facade._ops import _f64_astype
            return _f64_astype(x, F64)._values()
        if x.dtype in _INTS:
            return from_int(x)._values()
        return None
    if isinstance(x, (bool, np.bool_)):
        return mx.array(np.float64(bool(x)).view(np.uint64))
    if isinstance(x, (float, np.floating)) and not isinstance(x, np.longdouble):
        return mx.array(np.float64(x).view(np.uint64))
    if isinstance(x, (int, np.integer)):
        return mx.array(np.float64(float(int(x)) if isinstance(x, int) else np.float64(x)).view(np.uint64))
    return None


def _isnan(w):
    return (w & _c(ABS)) > _c(INF)


def _key(w):
    """The total order of the words as unsigned integers: -NaN < -inf < ...
    < -0 < +0 < ... < +inf < +NaN."""
    mx = _mx()
    return mx.where((w >> _c(63)) == _c(1), ~w, w | _c(SIGN))


def _unkey(k):
    mx = _mx()
    return mx.where((k >> _c(63)) == _c(1), k & _c(ABS), ~k)


# ---------------------------------------------------------------- element-wise

def _round_parts(w):
    """(e, sign, mask, base, frac, unit) of the words: the biased exponent,
    the sign, the mask of the fraction bits below the binary point (for
    1023 <= e < 1075), the words with them cleared, those bits, and the
    integer part's unit (mask + 1)."""
    mx = _mx()
    e = ((w >> _c(52)) & _c(0x7FF)).astype(mx.int64)
    s = mx.clip(1075 - e, 0, 63).astype(mx.uint64)
    mask = (_c(1) << s) - _c(1)
    return e, (w >> _c(63)) == _c(1), mask, w & ~mask, w & mask, mask + _c(1)


def _floor_ceil(w, up_sign: bool):
    """floor (up_sign False: a negative value with a fraction moves away
    from zero) or ceil (True: a positive one does)."""
    mx = _mx()
    e, neg, mask, base, frac, unit = _round_parts(w)
    away = neg if not up_sign else ~neg
    nonzero = (w & _c(ABS)) != _c(0)
    small = mx.where(away & nonzero, (w & _c(SIGN)) | _c(ONE), w & _c(SIGN))
    mid = mx.where(away & (frac != _c(0)), base + unit, base)
    return mx.where(e >= 1075, w, mx.where(e < 1023, small, mid))


def _trunc(w):
    mx = _mx()
    e, _, _, base, _, _ = _round_parts(w)
    return mx.where(e >= 1075, w, mx.where(e < 1023, w & _c(SIGN), base))


def _rint(w):
    mx = _mx()
    e, _, mask, base, frac, unit = _round_parts(w)
    half = unit >> _c(1)
    up = (frac > half) | ((frac == half) & ((w & unit) != _c(0)))
    sign = w & _c(SIGN)
    near_one = mx.where((w & _c(ABS)) == _c(HALF), sign, sign | _c(ONE))
    return mx.where(e >= 1075, w, mx.where(e < 1022, sign, mx.where(e == 1022, near_one,
                                                                     mx.where(up, base + unit, base))))


def _sign(w):
    mx = _mx()
    m = w & _c(ABS)
    return mx.where(m > _c(INF), w, mx.where(m == _c(0), _c(0), (w & _c(SIGN)) | _c(ONE)))


def _extreme(a, b, larger: bool, nan_wins: bool):
    mx = _mx()
    ka, kb = _key(a), _key(b)
    pick = mx.where(ka >= kb, a, b) if larger else mx.where(ka <= kb, a, b)
    na, nb = _isnan(a), _isnan(b)
    if nan_wins:
        return mx.where(na, a, mx.where(nb, b, pick))
    # arm64's fmaxnm/fminnm: a signaling NaN operand gives a NaN
    quiet = _c(1 << 51)
    signaling = (na & ((a & quiet) == _c(0))) | (nb & ((b & quiet) == _c(0)))
    return mx.where(signaling, _c(QNAN), mx.where(nb, a, mx.where(na, b, pick)))


_UNARY_WORDS = {
    "abs": lambda w: w & _c(ABS), "absolute": lambda w: w & _c(ABS), "fabs": lambda w: w & _c(ABS),
    "floor": lambda w: _floor_ceil(w, False), "ceil": lambda w: _floor_ceil(w, True),
    "trunc": _trunc, "rint": _rint, "round": _rint, "sign": _sign,
}
_PREDICATES = {
    "isnan": _isnan,
    "isinf": lambda w: (w & _c(ABS)) == _c(INF),
    "isfinite": lambda w: (w & _c(ABS)) < _c(INF),
    "signbit": lambda w: (w >> _c(63)) == _c(1),
}
_BINARY_WORDS = {
    "maximum": lambda a, b: _extreme(a, b, True, True),
    "minimum": lambda a, b: _extreme(a, b, False, True),
    "fmax": lambda a, b: _extreme(a, b, True, False),
    "fmin": lambda a, b: _extreme(a, b, False, False),
    "copysign": lambda a, b: (a & _c(ABS)) | (b & _c(SIGN)),
}


def elementwise(np_name, args, result_dtype):
    """``np_name`` of ``args`` on the words, or None."""
    rdt = np.dtype(result_dtype)
    if np_name in _PREDICATES:
        fn, want = _PREDICATES[np_name], np.dtype(np.bool_)
    elif np_name in _UNARY_WORDS:
        fn, want = _UNARY_WORDS[np_name], F64
    elif np_name in _BINARY_WORDS:
        fn, want = _BINARY_WORDS[np_name], F64
    else:
        return None
    if rdt != want or not on() or not any(isinstance(x, ndarray) for x in args):
        return None
    if len(args) != (2 if np_name in _BINARY_WORDS else 1):
        return None
    if np_name in _PREDICATES and args[0].dtype != F64:
        return None
    ws = [words(x) for x in args]
    if any(w is None for w in ws):
        return None
    return _wrap(fn(*ws), rdt)


def where(cond, x, y):
    """``where(cond, x, y)`` with a binary64 result: the words selected."""
    if not on():
        return None
    mx = _mx()
    if isinstance(cond, ndarray):
        c = (cond._values() << _c(1)) != _c(0) if cond.dtype == F64 else None
        if c is None:
            if cond.dtype.kind not in "biu":
                return None
            from woof.backend.facade._ops import operand_values
            c = operand_values(cond, np.bool_)
    elif isinstance(cond, (bool, np.bool_, int, np.integer)):
        c = mx.array(bool(cond))
    else:
        return None
    xw, yw = words(x), words(y)
    if xw is None or yw is None:
        return None
    return _wrap(mx.where(c, xw, yw), F64)


# ---------------------------------------------------------------- astype

_TO_F32 = r"""
unsigned int sign = (unsigned int)(a >> 63) << 31;
int e = (int)((a >> 52) & 0x7FF);
unsigned long long m = a & 0xFFFFFFFFFFFFFULL;
if (e == 0x7FF) {
  out = m ? (sign | 0x7FC00000u | (unsigned int)(m >> 29)) : (sign | 0x7F800000u);
} else {
  unsigned long long sig = e ? (m | (1ULL << 52)) : m;
  int E = (e ? e : 1) - 896;
  if (E >= 255) {
    out = sign | 0x7F800000u;
  } else {
    int shift = E >= 1 ? 29 : 30 - E;
    unsigned long long q, rem, half;
    if (shift > 62) {
      q = 0; rem = sig; half = 1ULL << 62;
    } else {
      q = sig >> shift; rem = sig & ((1ULL << shift) - 1); half = 1ULL << (shift - 1);
    }
    if (rem > half || (rem == half && (q & 1ULL))) q += 1;
    if (E >= 1) {
      unsigned long long bits = ((unsigned long long)(E - 1) << 23) + q;
      out = bits >= 0x7F800000ULL ? (sign | 0x7F800000u) : (sign | (unsigned int)bits);
    } else {
      out = sign | (unsigned int)q;
    }
  }
}
"""


def astype(a: ndarray, dtype):
    """``a.astype(dtype)`` for a binary64 source or target, or None."""
    dtype = np.dtype(dtype)
    if not on():
        return None
    mx = _mx()
    if a.dtype == F64:
        if dtype == F64:
            return a.copy()
        if dtype == np.float32:
            bits = _kernel(("to", "f32"), "uint64 a", "uint32 out", _TO_F32)(a.view(np.uint64))
            return _wrap(bits._values().view(mx.float32), np.float32)
        if dtype == np.bool_:
            return _wrap((a._values() << _c(1)) != _c(0), np.bool_)
        if dtype in (np.dtype(np.int32), np.dtype(np.int64)):
            ctype = "int" if dtype == np.int32 else "long long"
            return _kernel(("to", dtype.name), "float64 a", f"{dtype.name} out", f"out = ({ctype})a")(a)
        return None
    if dtype == F64 and a.dtype in _INTS:
        return from_int(a)
    return None


# ---------------------------------------------------------------- reductions

def _axes(a, axis):
    """The reduced axes, sorted, or None when ``axis`` is not valid (the
    host route raises NumPy's error)."""
    if axis is None:
        return tuple(range(a.ndim))
    given = list(axis) if isinstance(axis, tuple) else [axis]
    if not all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in given):
        return None
    given = [int(x) for x in given]
    if any(not -a.ndim <= x < a.ndim for x in given) or len({x % a.ndim for x in given}) != len(given):
        return None
    return tuple(sorted(x % max(a.ndim, 1) for x in given))


def _out_shape(a, axes, keepdims):
    return tuple(1 if i in axes else n for i, n in enumerate(a.shape)) if keepdims \
        else tuple(n for i, n in enumerate(a.shape) if i not in axes)


def _minmax(w, axes, larger: bool, skip_nan: bool):
    mx = _mx()
    nan = _isnan(w)
    k = _key(w)
    if skip_nan:
        k = mx.where(nan, _c(0) if larger else _c((1 << 64) - 1), k)
    k = mx.max(k, axis=axes) if larger else mx.min(k, axis=axes)
    r = _unkey(k)
    fill = mx.all(nan, axis=axes) if skip_nan else mx.any(nan, axis=axes)
    return mx.where(fill, _c(QNAN), r)


def reduce(np_name, a: ndarray, axis, dtype, keepdims):
    """The binary64 reduction ``np_name`` of ``a`` on the GPU, or None."""
    if a.dtype != F64 or not on() or a.size == 0:
        return None
    if dtype is not None and np.dtype(dtype) != (np.dtype(np.bool_) if np_name in ("any", "all") else F64):
        return None
    axes = _axes(a, axis)
    if axes is None:
        return None
    mx = _mx()
    shape = _out_shape(a, axes, keepdims)
    if not axes and np_name in ("max", "min", "nanmax", "nanmin", "any", "all"):
        return None     # (no axis reduced: the host route's copy)
    if np_name in ("max", "min", "nanmax", "nanmin"):
        r = _minmax(a._values(), axes, np_name.endswith("max"), np_name.startswith("nan"))
        return _wrap(r.reshape(shape), F64)
    if np_name in ("any", "all"):
        nz = (a._values() << _c(1)) != _c(0)
        r = mx.any(nz, axis=axes) if np_name == "any" else mx.all(nz, axis=axes)
        return _wrap(r.reshape(shape), np.bool_)
    if np_name in ("sum", "mean"):
        # NumPy sums a strided view in its memory order (the host route sums
        # the view's own layout), so only a C-contiguous array is laid out here
        if not a.flags.c_contiguous:
            return None
        from woof.backend.facade import _f64sum
        r = _f64sum.axis_sum(a, axes)
        if r is None:
            return None
        if np_name == "mean":
            from woof.backend.facade._ops import UFUNCS
            count = int(np.prod([a.shape[i] for i in axes])) if axes else 1
            r = UFUNCS["divide"](r, float(count))
        return r.reshape(shape)
    return None


def _arg_keys(a: ndarray, larger: bool):
    """Keys whose first extreme is NumPy's argmax/argmin: a total order with
    -0 equal to +0 and any NaN above (argmax) or below (argmin) all else."""
    mx = _mx()
    v = a._values()
    if a.dtype in (F64, np.dtype(np.float32)):
        bits = 64 if a.dtype == F64 else 32
        ut = mx.uint64 if bits == 64 else mx.uint32
        w = v if bits == 64 else v.view(mx.uint32)
        one = mx.array(1, dtype=ut)
        top = one << mx.array(bits - 1, dtype=ut)
        absmask = top - one
        expmask = mx.array(0x7FF0000000000000 if bits == 64 else 0x7F800000, dtype=ut)
        nan = (w & absmask) > expmask
        w = mx.where((w & absmask) == mx.array(0, dtype=ut), mx.array(0, dtype=ut), w)   # -0 as +0
        k = mx.where((w & top) != mx.array(0, dtype=ut), ~w, w | top)
        return mx.where(nan, ~mx.array(0, dtype=ut) if larger else mx.array(0, dtype=ut), k)
    if a.dtype == np.bool_:
        return v.astype(mx.uint8)
    if a.dtype.kind in "iu":
        return v
    return None


def arg_extreme(a: ndarray, axis, larger: bool):
    """argmax (``larger``) or argmin of a real array as int64, or None."""
    from woof import backend
    if backend.active() != "mlx" or not isinstance(a, ndarray) or a.size == 0:
        return None
    if a.dtype == F64 and not on():
        return None
    if axis is not None and not (isinstance(axis, (int, np.integer)) and -a.ndim <= int(axis) < a.ndim):
        return None
    k = _arg_keys(a, larger)
    if k is None:
        return None
    mx = _mx()
    if axis is None:
        k = k.reshape(-1)
        ax = 0
    else:
        ax = int(axis) % a.ndim
    n = k.shape[ax]
    m = mx.max(k, axis=ax, keepdims=True) if larger else mx.min(k, axis=ax, keepdims=True)
    shape = [1] * k.ndim
    shape[ax] = n
    idx = mx.arange(n, dtype=mx.int64).reshape(shape)
    first = mx.min(mx.where(k == m, idx, mx.array(n, dtype=mx.int64)), axis=ax)
    return _wrap(first, np.int64)
