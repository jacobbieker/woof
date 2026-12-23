"""Array operations of the facade: creation, conversion, element-wise
arithmetic, reductions.

Result dtypes follow NumPy 2's rules (``np.result_type`` with Python scalars
weak), which is what CuPy 14 follows.  Arithmetic involving binary64 runs on
the host through NumPy, because MLX's GPU has no float64; everything else
runs on MLX.

Word-for-word parity of these ops with CuPy's own ElementwiseKernels is
graded per op by the facade receipt (tools/facade_op_receipt.py); an op whose
MLX kernel is not word-exact (sqrt, the transcendental functions) is a known
delta until it is routed to a woof Metal kernel.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from woof.backend.scratch import facade_empty_fill as _facade_empty_fill, poison_fill as _poison_fill
from woof.backend.facade._array import (ndarray, on_host, storage_mx_dtype, to_storage_values,
                                        values_shape)


def _mx():
    import mlx.core as mx
    return mx


# ---------------------------------------------------------------- values

def _dtype_hint(x):
    if isinstance(x, ndarray):
        return x.dtype
    if isinstance(x, np.ndarray):
        return x.dtype
    if isinstance(x, np.generic):
        return x.dtype
    if isinstance(x, (bool, int, float, complex)):
        return x
    return np.asarray(x).dtype


def scalar_values(value, dtype):
    """A Python/NumPy scalar (or a one-element facade array) as a 0-d
    mx.array in ``dtype``'s storage."""
    if isinstance(value, ndarray):
        if value.size != 1:
            raise ValueError(f"a fill value must be a scalar; got shape {value.shape}")
        value = value.get().reshape(())
    host = np.asarray(value, dtype=dtype)
    return to_storage_values(host).reshape(values_shape((), dtype))


def operand_values(value, dtype):
    """Any operand as an mx.array in ``dtype``'s storage representation."""
    mx = _mx()
    dtype = np.dtype(dtype)
    if isinstance(value, ndarray):
        if value.dtype == dtype:
            return value._values()
        return astype(value, dtype)._values()
    host = np.asarray(value)
    if host.dtype != dtype:
        host = host.astype(dtype)
    return to_storage_values(host).reshape(values_shape(host.shape, dtype))


def _wrap(values, dtype, *, fresh: bool = False) -> ndarray:
    """A new array holding ``values`` (storage representation), in its own
    storage; ``fresh`` when ``values`` was just computed (no copy needed)."""
    from woof.backend.facade._array import Storage
    shape = tuple(values.shape)
    if np.dtype(dtype) == np.complex128:
        shape = shape[:-1]          # (the word pairs' trailing axis)
    return ndarray(shape, dtype, _storage=Storage(values.astype(storage_mx_dtype(dtype)), dtype,
                                                  fresh=fresh))


def _ready_storage(flat_host: np.ndarray, shape, strides=None):
    """An array over ``flat_host``'s elements (C order) in a storage that is
    already computed (host_storage_values), or None."""
    from woof.backend.facade._array import Storage, host_storage_values
    values = host_storage_values(flat_host)
    if values is None:
        return None
    return ndarray(tuple(shape), flat_host.dtype, _storage=Storage(values, flat_host.dtype, fresh=True, ready=True),
                   _strides=strides)


def from_host(host: np.ndarray) -> ndarray:
    # (np.ascontiguousarray promotes a 0-d array to 1-d: keep the scalar shape)
    host = np.require(np.asarray(host), requirements="C")
    if host.dtype == np.float64 or host.dtype.kind in "biufc?":
        ready = _ready_storage(host, host.shape)
        if ready is not None:
            return ready
        return _wrap(to_storage_values(host).reshape(values_shape(host.shape, host.dtype)), host.dtype,
                     fresh=True)
    raise TypeError(f"the mlx backend cannot hold dtype {host.dtype}")


def _host(x):
    return x.get() if isinstance(x, ndarray) else x


# ---------------------------------------------------------------- creation

def empty(shape, dtype=np.float64, order="C"):
    """CuPy's ``empty``.  MLX has no uninitialized allocation, so it is
    ``zeros`` unless ``WOOF_METAL_SCRATCH_UNINIT=all`` (woof.backend.scratch)
    leaves a C-ordered buffer unfilled, or ``all`` with WOOF_SCRATCH_POISON
    poisons it (either order)."""
    fill = _facade_empty_fill()
    if fill is None:
        return zeros(shape, dtype, order)
    if order == "F":
        out = zeros(shape, dtype, order)
    else:
        from woof.backend.facade._scratch import uninitialized
        out = uninitialized(shape, dtype)
    return out if fill == "none" else _poison_fill(out, fill)


def zeros(shape, dtype=np.float64, order="C"):
    if order == "F":
        return _fortran_from_host(np.zeros(shape, dtype=dtype, order="F"))
    return ndarray(shape, dtype)


def ones(shape, dtype=np.float64, order="C"):
    return full(shape, 1, dtype, order)


def full(shape, fill_value, dtype=None, order="C"):
    import mlx.core as mx
    if dtype is None:
        dtype = fill_value.dtype if isinstance(fill_value, ndarray) else np.asarray(fill_value).dtype
    shape = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(n) for n in shape)
    if order == "F" and len(shape) > 1:
        return full(tuple(reversed(shape)), fill_value, dtype).transpose()
    return _wrap(mx.broadcast_to(scalar_values(fill_value, dtype), values_shape(shape, dtype)),
                 np.dtype(dtype), fresh=True)


def _like(a, dtype, shape, order="K"):
    """dtype, shape and memory order of a ``*_like`` result: "K" and "A"
    keep a column-major prototype's layout, which a kernel indexing the
    buffer relies on as it does on CUDA."""
    if order in ("K", "A", None):
        f = (isinstance(a, ndarray) and a.ndim > 1 and a.is_f_contiguous()
             and not a.is_c_contiguous() and (shape is None or len(tuple(np.atleast_1d(shape))) == a.ndim))
        order = "F" if f else "C"
    return (a.dtype if dtype is None else dtype), (a.shape if shape is None else shape), order


def empty_like(a, dtype=None, order="K", subok=None, shape=None):
    dtype, shape, order = _like(a, dtype, shape, order)
    return empty(shape, dtype, order)


def zeros_like(a, dtype=None, order="K", subok=None, shape=None):
    dtype, shape, order = _like(a, dtype, shape, order)
    return zeros(shape, dtype, order)


def ones_like(a, dtype=None, order="K", subok=None, shape=None):
    dtype, shape, order = _like(a, dtype, shape, order)
    return ones(shape, dtype, order)


def full_like(a, fill_value, dtype=None, order="K", subok=None, shape=None):
    dtype, shape, order = _like(a, dtype, shape, order)
    return full(shape, fill_value, dtype, order)


def arange(*args, dtype=None):
    return from_host(np.arange(*args, dtype=dtype))


def linspace(*args, **kwargs):
    return from_host(np.linspace(*args, **kwargs))


def asarray(a, dtype=None, order=None, *, blocking=False):
    if isinstance(a, ndarray):
        a = a if dtype is None or np.dtype(dtype) == a.dtype else astype(a, dtype)
        if order == "F":
            return asfortranarray(a)
        # CuPy's order="C": a strided view (``x.T``) becomes a C-contiguous copy
        return a.copy() if order == "C" and not a.is_c_contiguous() else a
    host = np.asarray(a, dtype=dtype, order="C" if order == "C" else None)
    if order == "F" or (order in (None, "K", "A") and host.ndim > 1 and host.flags.f_contiguous
                        and not host.flags.c_contiguous):
        return _fortran_from_host(host)
    return from_host(host)


def array(a, dtype=None, copy=True, order="K", subok=False, ndmin=0, *, blocking=False):
    """NumPy's layout rule: ``order`` C or F is that layout; K and A keep a
    Fortran-contiguous source's column-major memory (kernels index
    ``cp.array(x, order="F")`` buffers as Fortran arrays)."""
    if isinstance(a, ndarray):
        fortran = order == "F" or (order in ("K", "A", None) and a.ndim > 1
                                   and a.is_f_contiguous() and not a.is_c_contiguous())
        out = a if dtype is None else astype(a, dtype)
        if fortran:
            return _fortran_from_host(out.get())
        if not out.is_c_contiguous():
            return out.copy()
        return out.copy() if copy and out is a else out
    host = np.array(a, dtype=dtype, ndmin=ndmin, order=order if order in ("C", "F", "A", "K") else "K")
    if host.ndim > 1 and host.flags.f_contiguous and not host.flags.c_contiguous:
        return _fortran_from_host(host)
    return from_host(host)


def ascontiguousarray(a, dtype=None):
    a = asarray(a, dtype)
    return a if a.is_c_contiguous() else a.copy()


def asfortranarray(a, dtype=None):
    """Column-major storage, with strides to match (NumPy's model)."""
    a = asarray(a, dtype)
    if a.ndim <= 1 or a.is_f_contiguous():
        return a if a.ndim > 1 else ascontiguousarray(a)
    return _fortran_from_host(a.get())


def _fortran_from_host(host: np.ndarray) -> ndarray:
    from woof.backend.facade._array import Storage
    host = np.asfortranarray(host)
    flat = host.ravel(order="F")
    ready = _ready_storage(flat, host.shape, host.strides)
    if ready is not None:
        return ready
    st = Storage(to_storage_values(flat), host.dtype, fresh=True)
    return ndarray(host.shape, host.dtype, _storage=st, _strides=host.strides)


def asnumpy(a, stream=None, order="C", out=None, blocking=True):
    if isinstance(a, ndarray):
        return a.get(out=out)
    return np.asarray(a)


def astype(a: ndarray, dtype) -> ndarray:
    """CuPy's ``astype`` (order "K"): a column-major array stays column-major."""
    if a.ndim > 1 and a._memory_order("K") == "F":
        return astype(a.transpose(), dtype).transpose()
    mx = _mx()
    dtype = np.dtype(dtype)
    if on_host(a.dtype) or on_host(dtype):
        device = _f64_astype(a, dtype)
        if device is None:
            from woof.backend.facade import _f64words
            device = _f64words.astype(a, dtype)
        if device is not None:
            return device
        return from_host(a.get().astype(dtype))
    return _wrap(a._values().astype(storage_mx_dtype(dtype)), dtype)


def copyto(dst, src, casting="same_kind", where=None):
    from woof.backend.facade import _capture
    if _capture.defer(copyto, dst, src, casting=casting, where=where):
        return
    if where is not None:
        src = where_(where, src, dst)
    dst._write(operand_values(src, dst.dtype))


# ---------------------------------------------------------------- element-wise

#: binary32 arithmetic that CuPy's ElementwiseKernels run with the process's
#: NVRTC options: under GPUWM_WRF_EXACT=1 those carry --ftz=false, so CuPy
#: keeps subnormal operands and results.  MLX's own arithmetic flushes them
#: on Metal, so in that process these go through a translated kernel,
#: whose float is then f32s (tests/test_bandwidth_glue.py compares glue
#: kernels with eager `dst + src` on subnormal words).
_SUBNORMAL_ARITH = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "true_divide": "/"}
#: The same holds for comparisons and min/max: Metal's compare and
#: fmax/fmin instructions treat a subnormal as zero (1e-40 > 0 is false,
#: maximum(1e-40, 0) is 0), where CUDA under --ftz=false keeps it.  So in
#: that process these take the translated f32s kernel too.  maximum and
#: minimum propagate a NaN, as NumPy's and CuPy's do; fmax/fmin drop it.
_SUBNORMAL_EXPR = {
    "maximum": "z = (x != x) ? x : ((y != y) ? y : fmaxf(x, y))",
    "minimum": "z = (x != x) ? x : ((y != y) ? y : fminf(x, y))",
    "fmax": "z = fmaxf(x, y)", "fmin": "z = fminf(x, y)",
}
_SUBNORMAL_COMPARE = {"less": "<", "less_equal": "<=", "greater": ">",
                      "greater_equal": ">=", "equal": "==", "not_equal": "!="}
#: binary32 power: MLX's is Metal's pow, which is neither correctly rounded
#: nor CUDA's powf (on the NSSL column oracle's Exner function,
#: (p/p0)**rcp, 1601 of 4800 words differed from CUDA's by 1 ULP).  Under
#: GPUWM_WRF_EXACT=1 it is WOOF's correctly rounded powf
#: (woof/backend/translate/strict_powf.cuh), or, with WOOF_STRICT_POWF=cuda
#: in a source checkout, the opt-in transcription of CUDA's powf
#: (tools/cuda_powf/cuda_powf.cuh; NOTICE), which gives CUDA's words.
_STRICT_POWER = {"power"}
_SUBNORMAL_KERNELS: dict = {}
STRICT_POWF_VARIABLE = "WOOF_STRICT_POWF"


def strict_powf_choice() -> str:
    """``"correctly-rounded"`` (the default) or ``"cuda"`` (the opt-in)."""
    import os
    value = os.environ.get(STRICT_POWF_VARIABLE, "").strip().lower()
    if value in ("", "cr", "correctly-rounded"):
        return "correctly-rounded"
    if value == "cuda":
        return "cuda"
    raise ValueError(f"{STRICT_POWF_VARIABLE}={value!r}; expected 'cuda' or unset")


def _strict_powf_body(choice: str) -> str:
    return "z = woof_cuda_powf(x, y)" if choice == "cuda" else "z = woof_strict_powf(x, y)"


def _strict_powf_source(choice: str) -> str:
    """The preamble of the strict float32 power kernel (read on a cache miss)."""
    from pathlib import Path
    if choice == "cuda":
        import os
        path = Path(os.environ.get("WOOF_STRICT_POWF_CUDA_SOURCE") or
                    Path(__file__).resolve().parents[3] / "tools" / "cuda_powf" / "cuda_powf.cuh")
        if not path.is_file():
            raise RuntimeError(
                f"{STRICT_POWF_VARIABLE}=cuda needs the opt-in transcription of CUDA's powf, "
                f"{path}, which only a source checkout carries (no wheel or container image does; see NOTICE); "
                "WOOF_STRICT_POWF_CUDA_SOURCE names another copy")
        return path.read_text(encoding="utf-8")
    from woof.backend.translate import STRICT_POWF
    return STRICT_POWF.read_text(encoding="utf-8")


def _keeps_subnormals() -> bool:
    import os
    return os.environ.get("GPUWM_WRF_EXACT", "0") == "1"


def _operands_f32(hints) -> bool:
    try:
        return np.result_type(*hints) == np.float32
    except TypeError:
        return False


def _subnormal_arith(np_name, a, b, into=None):
    from woof.backend.facade._elementwise import ElementwiseKernel
    if np_name in _SUBNORMAL_ARITH:
        key, out, body = _SUBNORMAL_ARITH[np_name], "float32 z", f"z = x {_SUBNORMAL_ARITH[np_name]} y"
    elif np_name in _SUBNORMAL_EXPR:
        key, out, body = np_name, "float32 z", _SUBNORMAL_EXPR[np_name]
    elif np_name in _STRICT_POWER:
        choice = strict_powf_choice()
        key, out, body = f"{np_name}:{choice}", "float32 z", _strict_powf_body(choice)
    else:
        key, out, body = np_name, "bool z", f"z = x {_SUBNORMAL_COMPARE[np_name]} y"
    k = _SUBNORMAL_KERNELS.get(key)
    if k is None:
        preamble = _strict_powf_source(choice) if np_name in _STRICT_POWER else ""
        k = _SUBNORMAL_KERNELS[key] = ElementwiseKernel(
            "float32 x, float32 y", out, body, f"woof_f32_{np_name}", preamble=preamble)
    scalars = not isinstance(a, (ndarray, np.ndarray)) and not isinstance(b, (ndarray, np.ndarray))
    if not isinstance(a, (ndarray, np.ndarray)):
        # two scalars: a 0-d operand fixes the loop, as CuPy returns 0-d
        a = np.asarray(a, dtype=np.float32) if scalars else np.float32(a)
    if not isinstance(b, (ndarray, np.ndarray)):
        b = np.float32(b)
    return k(a, b) if into is None else k(a, b, into)


def _strict_in_place(np_name, target, other) -> bool:
    """``target op= other`` under GPUWM_WRF_EXACT=1 as ONE translated kernel
    writing ``target``, where it was the kernel into a new array and a copy
    into ``target``: the same kernel and words, one launch fewer.  Only for
    binary32 arithmetic into a dense ``target`` whose shape the operands
    broadcast to, and an ``other`` that is either another Metal buffer or
    ``target`` itself (an overlapping view, or a reinterpreting alias of the
    same buffer, would read words the kernel has already written)."""
    if np_name not in _SUBNORMAL_ARITH or not _keeps_subnormals():
        return False
    if target.dtype != np.float32 or not target.is_c_contiguous():
        return False
    hint = _dtype_hint(other)
    try:
        if np.result_type(target.dtype, hint) != np.float32 or on_host(hint):
            return False
    except TypeError:
        return False
    if isinstance(other, (ndarray, np.ndarray)):
        try:
            if np.broadcast_shapes(target.shape, other.shape) != target.shape:
                return False
        except ValueError:
            return False
    if isinstance(other, ndarray) and other._st.buffer_root() is target._st.buffer_root() and not (
            other._st is target._st and other._offset == target._offset
            and other.shape == target.shape and other.strides == target.strides):
        return False
    return True


@lru_cache(maxsize=None)
def _float_result(np_name, kinds):
    """The floating dtype NumPy's ``np_name`` gives operands that promote to a
    bool or an integer (``divide`` and ``log`` of int32: float64; ``sqrt`` of
    int8: float16), or None where its result is not floating.  ``kinds``:
    each operand's dtype, or the type of a Python scalar."""
    fn = getattr(np, np_name, None)
    if fn is None:
        return None
    probes = [np.ones((1,), k) if isinstance(k, np.dtype) else k(1) for k in kinds]
    try:
        rdt = np.asarray(fn(*probes)).dtype
    except (TypeError, ValueError):
        return None                 # (NumPy has no loop for them)
    return rdt if rdt.kind == "f" else None


_ORDER = frozenset(("less", "less_equal", "greater", "greater_equal", "equal", "not_equal"))


def _wide_integer_against_float(hints) -> bool:
    """An integer array of 32 bits or more with a binary32 array or a float:
    NumPy and CuPy compare them in binary64, MLX in binary32, where integers
    above 2**24 run together."""
    kinds = [h.kind if isinstance(h, np.dtype) else type(h) for h in hints]
    return (any(k in ("i", "u") and h.itemsize >= 4 for k, h in zip(kinds, hints) if isinstance(k, str))
            and any(k in ("f", float) for k in kinds))


def _negative_power(a, b, dtype):
    """``a ** b`` of integers for a negative scalar ``b``, as CuPy's: 1 stays 1, -1
    keeps its parity, any other base gives 0."""
    one, zero = np.array(1, dtype), np.array(0, dtype)
    return where_(UFUNCS["equal"](a, 1), one,
                  where_(UFUNCS["equal"](a, -1), -one if int(b) % 2 else one, zero))


def _apply(np_name, mx_name, *args, out=None, dtype=None, result_dtype=None):
    if out is not None:
        from woof.backend.facade import _capture
        if _capture.defer(_apply, np_name, mx_name, *args, out=out, dtype=dtype,
                          result_dtype=result_dtype):
            return out
    hints = [_dtype_hint(x) for x in args]
    if result_dtype is None:
        try:
            result_dtype = np.result_type(*hints)
        except TypeError:
            result_dtype = np.result_type(*[np.asarray(h).dtype if not isinstance(h, np.dtype) else h
                                            for h in hints])
        if dtype is None and np.dtype(result_dtype).kind in "biu":
            # maths on integers gives floats: the operands' common type is not
            # the result's (it truncated 1/2 and log(3) to integers)
            kinds = tuple(h if isinstance(h, np.dtype) else type(h) for h in hints)
            result_dtype = _float_result(np_name, kinds) or result_dtype
    if dtype is not None:
        result_dtype = np.dtype(dtype)
    involves_f64 = (on_host(np.dtype(result_dtype))
                    or any(on_host(h) for h in hints)
                    or np_name in _ORDER and _wide_integer_against_float(hints))
    if (np_name == "power" and dtype is None and np.dtype(result_dtype).kind == "i"
            and isinstance(args[1], (int, np.integer)) and args[1] < 0):
        result = _negative_power(args[0], args[1], np.dtype(result_dtype))
        if out is not None:
            copyto(out, result)
            return out
        return result
    mx = _mx()
    if (not involves_f64 and _keeps_subnormals()
            and ((np_name in _SUBNORMAL_ARITH or np_name in _SUBNORMAL_EXPR
                  or np_name in _STRICT_POWER)
                 and np.dtype(result_dtype) == np.float32
                 or np_name in _SUBNORMAL_COMPARE and _operands_f32(hints))):
        result = _subnormal_arith(np_name, args[0], args[1])
        if out is not None:
            copyto(out, result)
            return out
        return result
    device = _f64_device(np_name, args, result_dtype) if involves_f64 and dtype is None else None
    if device is None and involves_f64 and dtype is None:
        from woof.backend.facade import _f64words
        device = _f64words.elementwise(np_name, args, result_dtype)
    if device is not None:
        result = device
    elif (involves_f64 or mx_name is None or not hasattr(mx, mx_name)
          or np.dtype(result_dtype) == np.float16 and all(
              np.dtype(h).kind in "biu" for h in hints if isinstance(h, np.dtype))):
        host = getattr(np, np_name)(*[_host(x) for x in args])
        if dtype is not None:
            host = np.asarray(host).astype(dtype)
        result = from_host(np.asarray(host))
    else:
        operands = []
        for x in args:
            if isinstance(x, ndarray):
                operands.append(x._values())
            elif isinstance(x, np.ndarray):
                operands.append(to_storage_values(x).reshape(x.shape))
            elif isinstance(x, np.generic):
                operands.append(mx.array(x))
            else:
                operands.append(x)
        values = getattr(mx, mx_name)(*operands)
        if not isinstance(values, mx.array):
            values = mx.array(values)
        rdt = np.dtype(result_dtype)
        values = values.astype(storage_mx_dtype(rdt))
        # an operation's result is a new buffer, unless MLX handed an input back
        inputs = [x._st.arr for x in args if isinstance(x, ndarray)]
        result = _wrap(values, rdt, fresh=not any(values is arr for arr in inputs))
    if out is not None:
        copyto(out, result)
        return out
    return result


#: binary64 element-wise operations that run on the GPU as translated
#: kernels (woof/backend/metal/f64_soft.h: IEEE binary64, round to nearest
#: even, subnormals kept), where they used to run NumPy on the host words.
#: Only the correctly rounded operations are here, whose binary64 result is
#: fixed by IEEE 754 (tools/f64_soft_grade.py grades them word for word
#: against the host's hardware), so the words are NumPy's; a binary32
#: operand converts to binary64 exactly first, as NumPy's promotion does.
#: Transcendentals, max/min (NaN and signed-zero rules) and reductions stay
#: on the host; an integer operand converts to binary64 on the GPU first.
#: ``WOOF_METAL_F64_HOST=1`` keeps every
#: binary64 operation on the host (the old route).
_F64_DEVICE = {
    "add": "(double)a + (double)b", "subtract": "(double)a - (double)b",
    "multiply": "(double)a * (double)b", "divide": "(double)a / (double)b",
    "true_divide": "(double)a / (double)b", "square": "(double)a * (double)a",
    "negative": "-(double)a", "sqrt": "sqrt((double)a)",
    "less": "(double)a < (double)b", "less_equal": "(double)a <= (double)b",
    "greater": "(double)a > (double)b", "greater_equal": "(double)a >= (double)b",
    "equal": "(double)a == (double)b", "not_equal": "(double)a != (double)b",
}
#: binary64 transcendentals on the GPU in fast mode only (user decision
#: 2026-12-18): woof's binary64 libm (woof/backend/translate/vendor_libm64.cuh:
#: exp, log, log10, sin, atan, pow correctly rounded; the rest Rust libm
#: transcriptions), not NumPy's, so a last-bit word can differ from the host
#: route's (tests/test_metal_facade_fast_transcendentals.py bounds it).
#: Exact mode and strict numerics keep NumPy's words on the host (:func:`_f64_fast`).
_F64_DEVICE_FAST = {
    "exp": "exp((double)a)", "log": "log((double)a)", "log10": "log10((double)a)",
    "log2": "log2((double)a)", "log1p": "log1p((double)a)", "expm1": "expm1((double)a)",
    "sin": "sin((double)a)", "cos": "cos((double)a)", "tan": "tan((double)a)",
    "arcsin": "asin((double)a)", "arccos": "acos((double)a)", "arctan": "atan((double)a)",
    "sinh": "sinh((double)a)", "cosh": "cosh((double)a)", "tanh": "tanh((double)a)",
    "arctan2": "atan2((double)a, (double)b)", "hypot": "hypot((double)a, (double)b)",
    "power": "pow((double)a, (double)b)",
}
_F64_KERNELS: dict = {}
_F64_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))


def _f64_on_device() -> bool:
    """Binary64 element-wise work runs on the GPU: the Metal backend, unless
    ``WOOF_METAL_F64_HOST=1`` (the host backend keeps NumPy)."""
    import os
    from woof.backend import active
    return active() == "mlx" and os.environ.get("WOOF_METAL_F64_HOST") != "1"


def _f64_fast() -> bool:
    """The fast-mode GPU routes whose words can differ from NumPy's host
    words (user decision 2026-12-18) are on: binary64 runs on the GPU
    (:func:`_f64_on_device`), the process is not in strict numerics
    (``GPUWM_WRF_EXACT=1``, ``GPUWM_NUMERICS=strict``,
    ``WOOF_HEX_NUMERICS=strict``: woof.determinism's forcing variables) and no
    run in it named ``physics.mode = 'exact'`` (``WOOF_PHYSICS_EXACT=1``,
    woof.correct_mode.mark_exact_run); those keep NumPy's words.  Read per
    call, so a test may switch it."""
    import os
    from woof.correct_mode import exact_run
    from woof.determinism import _forced_by
    return _f64_on_device() and _forced_by(os.environ) is None and not exact_run()


def _f64_astype(a, dtype):
    """binary32 -> binary64 ``astype`` as one translated kernel on the GPU
    (exact), or None for any other cast.  Narrowing stays on the host: the
    soft-binary64 rounding is right, but Metal flushes a binary32 subnormal
    result on its way out of the kernel, where NumPy keeps it."""
    pair = (a.dtype, np.dtype(dtype))
    if pair != (np.dtype(np.float32), np.dtype(np.float64)) or not _f64_on_device():
        return None
    key = ("astype",) + tuple(d.name for d in pair)
    k = _F64_KERNELS.get(key)
    if k is None:
        from woof.backend.facade._elementwise import ElementwiseKernel
        cast = "(double)a" if pair[1] == np.float64 else "(float)a"
        k = _F64_KERNELS[key] = ElementwiseKernel(f"{pair[0].name} a", f"{pair[1].name} out", f"out = {cast}",
                                                  f"woof_f64_astype_{pair[0].name}_{pair[1].name}")
    return k(a)


def _f64_device(np_name, args, result_dtype):
    """``np_name`` of ``args`` as one translated binary64 kernel on the GPU,
    or None when it is not one of :data:`_F64_DEVICE`'s operations on
    facade float or integer arrays and float (or exactly representable int) scalars."""
    expr = _F64_DEVICE.get(np_name)
    rdt = np.dtype(result_dtype)
    if expr is None and rdt == np.float64 and np_name in _F64_DEVICE_FAST and _f64_fast():
        expr = _F64_DEVICE_FAST[np_name]
    if expr is None or rdt not in (np.dtype(np.float64), np.dtype(np.bool_)) or not _f64_on_device():
        return None
    operands = []
    for x in args:
        if isinstance(x, ndarray):
            if x.dtype not in _F64_FLOATS:
                from woof.backend.facade import _f64words
                if x.dtype not in _f64words._INTS:
                    return None
                x = _f64words.from_int(x)       # (NumPy's promotion: rounded to nearest even)
            operands.append(x)
        elif isinstance(x, (float, np.floating)) and not isinstance(x, np.longdouble):
            operands.append(np.float64(x))
        elif isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) and abs(int(x)) <= 2 ** 53:
            operands.append(np.float64(int(x)))
        else:
            return None
    if not any(isinstance(x, ndarray) for x in operands):
        return None
    key = (np_name, rdt.name, len(operands))
    k = _F64_KERNELS.get(key)
    if k is None:
        from woof.backend.facade._elementwise import ElementwiseKernel
        ins = "T a" if len(operands) == 1 else "T a, U b"
        out = "float64 out" if rdt == np.float64 else "bool out"
        k = _F64_KERNELS[key] = ElementwiseKernel(ins, out, f"out = {expr}", f"woof_f64_{np_name}")
    return k(*operands)


_BINARY = {
    "add": "add", "subtract": "subtract", "multiply": "multiply", "divide": "divide",
    "true_divide": "divide", "floor_divide": "floor_divide", "power": "power",
    "maximum": "maximum", "minimum": "minimum", "fmax": "maximum", "fmin": "minimum",
    "remainder": "remainder", "mod": "remainder", "arctan2": "arctan2",
    "bitwise_and": "bitwise_and", "bitwise_or": "bitwise_or", "bitwise_xor": "bitwise_xor",
    "left_shift": "left_shift", "right_shift": "right_shift", "hypot": None,
    "copysign": None, "logaddexp": "logaddexp", "nextafter": None, "ldexp": None,
    "float_power": None, "gcd": None, "lcm": None, "heaviside": None,
}
_COMPARE = {
    "less": "less", "less_equal": "less_equal", "greater": "greater",
    "greater_equal": "greater_equal", "equal": "equal", "not_equal": "not_equal",
    "logical_and": "logical_and", "logical_or": "logical_or",
}
_UNARY = {
    "negative": "negative", "abs": "abs", "absolute": "abs", "fabs": "abs", "sqrt": "sqrt",
    "exp": "exp", "log": "log", "log10": "log10", "log2": "log2", "log1p": "log1p",
    "expm1": "expm1", "sin": "sin", "cos": "cos", "tan": "tan", "arcsin": "arcsin",
    "arccos": "arccos", "arctan": "arctan", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
    "floor": "floor", "ceil": "ceil", "trunc": None, "rint": "round", "round": "round",
    "sign": "sign", "square": "square", "reciprocal": "reciprocal", "deg2rad": "radians",
    "rad2deg": "degrees", "degrees": "degrees", "radians": "radians", "cbrt": None, "exp2": None, "erf": "erf",
}
_PREDICATE = {"isfinite": "isfinite", "isnan": "isnan", "isinf": "isinf",
              "logical_not": "logical_not", "signbit": None}


def _binary(np_name):
    mx_name = _BINARY[np_name]

    def fn(a, b, out=None, dtype=None, **_):
        return _apply(np_name, mx_name, a, b, out=out, dtype=dtype)
    fn.__name__ = np_name
    return fn


def _compare(np_name):
    mx_name = _COMPARE[np_name]

    def fn(a, b, out=None, **_):
        return _apply(np_name, mx_name, a, b, out=out, result_dtype=np.bool_)
    fn.__name__ = np_name
    return fn


def _unary(np_name):
    mx_name = _UNARY[np_name]

    def fn(a, out=None, dtype=None, **_):
        return _apply(np_name, mx_name, a, out=out, dtype=dtype)
    fn.__name__ = np_name
    return fn


def _predicate(np_name):
    mx_name = _PREDICATE[np_name]

    def fn(a, out=None, **_):
        return _apply(np_name, mx_name, a, out=out, result_dtype=np.bool_)
    fn.__name__ = np_name
    return fn


class _BinaryUfunc:
    """A binary ufunc with NumPy's methods.  The call runs on the device;
    ``reduce``, ``reduceat``, ``accumulate`` and ``outer`` run NumPy's on the
    host words, so they are exact and slow."""

    def __init__(self, fn):
        self._fn = fn
        self.__name__ = fn.__name__
        self.nin, self.nout = 2, 1

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def _host_method(self, method, *args, out=None, **kwargs):
        r = from_host(np.asarray(getattr(getattr(np, self.__name__), method)(
            *[_host(x) for x in args], **kwargs)))
        if out is not None:
            copyto(out, r)
            return out
        return r

    def reduce(self, a, axis=0, dtype=None, out=None, keepdims=False):
        return self._host_method("reduce", a, axis=axis, dtype=dtype, out=out, keepdims=keepdims)

    def reduceat(self, a, indices, axis=0, dtype=None, out=None):
        return self._host_method("reduceat", a, indices, axis=axis, dtype=dtype, out=out)

    def accumulate(self, a, axis=0, dtype=None, out=None):
        return self._host_method("accumulate", a, axis=axis, dtype=dtype, out=out)

    def outer(self, a, b, **kwargs):
        return self._host_method("outer", a, b, **kwargs)

    def at(self, a, indices, b=None):
        """``ufunc.at(a, indices, b)``: unbuffered in place, a repeated index
        applies once per occurrence.  ``add`` on float32 or int32 with integer
        array indices, optionally after leading full slices (``cupyx.scatter_add(
        a, (slice(None), idx), b)``), runs on the device (MLX's scatter-add; the
        order the repeats are summed in is unspecified, as with CuPy's atomics);
        any other case runs NumPy's on the host words and writes them back."""
        if not isinstance(a, ndarray):
            raise TypeError(f"{self.__name__}.at needs a device array, got {type(a).__name__}")
        items = indices if isinstance(indices, tuple) else (indices,)
        if len(items) > a.ndim:
            raise IndexError(f"too many indices for {a.ndim}-dimensional array: {len(items)} were indexed")
        lead = 0
        while lead < len(items) and isinstance(items[lead], slice) and items[lead] == slice(None):
            lead += 1
        if (self.__name__ == "add" and b is not None and a.dtype in (np.float32, np.int32)
                and lead < len(items)
                and all(isinstance(k, ndarray) and k.dtype.kind in "iu" for k in items[lead:])):
            idx = [slice(None)] * lead
            for k, n in zip(items[lead:], a.shape[lead:]):
                v = k._values()
                if k.dtype.kind == "i":
                    v = _mx().where(v < 0, v + n, v)     # NumPy's negative indices
                idx.append(v)
            new = a._values().at[tuple(idx) if isinstance(indices, tuple) else idx[0]].add(
                operand_values(b, a.dtype))
            copyto(a, _wrap(new, a.dtype, fresh=True))
            return None
        if self.__name__ == "add" and b is not None and a.dtype == np.float64:
            from woof.backend.facade._indexglue import add_at_f64
            if add_at_f64(a, items, b):
                return None
        host = _host(a).copy()
        key = tuple(_host(k) if isinstance(k, ndarray) else k for k in items)
        key = key if isinstance(indices, tuple) else key[0]
        getattr(np, self.__name__).at(host, key, *([] if b is None else [_host(b)]))
        copyto(a, from_host(host))
        return None


UFUNCS = {}
UFUNCS.update({n: _BinaryUfunc(_binary(n)) for n in _BINARY})
UFUNCS.update({n: _compare(n) for n in _COMPARE})
UFUNCS.update({n: _unary(n) for n in _UNARY})
UFUNCS.update({n: _predicate(n) for n in _PREDICATE})


def where_(cond, x=None, y=None):
    if x is None and y is None:
        from woof.backend.facade._indexglue import nonzero
        device = nonzero(cond)
        if device is not None:
            return device
        return tuple(from_host(i) for i in np.nonzero(_host(cond)))
    result_dtype = np.result_type(_dtype_hint(x), _dtype_hint(y))
    mx = _mx()
    if on_host(result_dtype):
        if result_dtype == np.float64:
            from woof.backend.facade import _f64words
            device = _f64words.where(cond, x, y)
            if device is not None:
                return device
        return from_host(np.where(_host(cond), _host(x), _host(y)))
    c = operand_values(cond, np.bool_)
    xv = operand_values(x, result_dtype)
    yv = operand_values(y, result_dtype)
    return _wrap(mx.where(c, xv, yv), result_dtype)


def clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None):
    # min=/max= are NumPy 2.1's np.clip and ndarray.clip spelling
    if min is not None:
        if a_min is not None:
            raise TypeError("clip: pass a_min or min, not both")
        a_min = min
    if max is not None:
        if a_max is not None:
            raise TypeError("clip: pass a_max or max, not both")
        a_max = max
    if a_min is None and a_max is None:
        raise ValueError("One of max or min must be given")
    r = a
    if a_min is not None:
        r = UFUNCS["maximum"](r, a_min)
    if a_max is not None:
        r = UFUNCS["minimum"](r, a_max)
    if out is not None:
        copyto(out, r)
        return out
    return r


# ---------------------------------------------------------------- reductions

def _f64_device_sum(np_name, a, axis, dtype) -> bool:
    """A whole-array binary64 ``sum`` that runs on the GPU in NumPy's
    pairwise order (woof.backend.facade._f64sum): a C-contiguous array of at
    least ``MIN_DEVICE`` elements, every axis reduced, no other dtype.
    Anything else (axis sums, strided views, whose NumPy order follows the
    memory layout) stays on the host."""
    from woof.backend.facade._f64sum import MIN_DEVICE
    if np_name != "sum" or a.dtype != np.float64 or a.size < MIN_DEVICE or not _f64_on_device():
        return False
    if dtype is not None and np.dtype(dtype) != np.float64:
        return False
    if axis is not None:
        given = [int(x) for x in np.atleast_1d(axis)]
        # (an out-of-range or repeated axis goes to the host, where NumPy raises)
        if any(not -a.ndim <= x < a.ndim for x in given) or len({x % a.ndim for x in given}) != len(given) \
                or len(given) != a.ndim:
            return False
    return a.is_c_contiguous()


def _reduce(np_name, mx_name, a, axis=None, dtype=None, out=None, keepdims=False, **_):
    a = asarray(a)
    mx = _mx()
    if _f64_device_sum(np_name, a, axis, dtype):
        from woof.backend.facade._f64sum import device_sum
        r = device_sum(a)
        if keepdims:
            r = r.reshape((1,) * a.ndim)
    elif on_host(a.dtype) or (dtype is not None and on_host(np.dtype(dtype))) or mx_name is None:
        from woof.backend.facade import _f64words
        r = _f64words.reduce(np_name, a, axis, dtype, keepdims)
        if r is not None:
            if out is not None:
                copyto(out, r)
                return out
            return r
        host = getattr(np, np_name)(a.get(), axis=axis, keepdims=keepdims,
                                    **({"dtype": dtype} if dtype is not None else {}))
        r = from_host(np.asarray(host))
    else:
        if np_name == "mean" and dtype is None and a.dtype.kind in "biu":
            # NumPy's and CuPy's: the exact sum over the count, in binary64
            total = _reduce("sum", "sum", a, axis=axis, keepdims=keepdims)
            r = UFUNCS["divide"](total, a.size // max(total.size, 1))
            if out is not None:
                copyto(out, r)
                return out
            return r
        values = a._values()
        if dtype is not None:
            values = values.astype(storage_mx_dtype(np.dtype(dtype)))
        elif np_name in ("sum", "prod") and a.dtype.kind in "biu":
            # NumPy accumulates a narrow integer in 64 bits; MLX in 32
            values = values.astype(storage_mx_dtype(np.dtype(
                np.uint64 if a.dtype.kind == "u" else np.int64)))
        kw = {"keepdims": keepdims}
        if axis is not None:
            kw["axis"] = axis
        v = getattr(mx, mx_name)(values, **kw)
        if dtype is not None and np_name in ("sum", "prod", "mean"):
            rdt = np.dtype(dtype)       # NumPy's: an explicit dtype is the result's
        else:
            rdt = np.result_type(getattr(np, np_name)(np.zeros((1,), dtype or a.dtype)))
        r = _wrap(v.astype(storage_mx_dtype(rdt)), rdt)
    if out is not None:
        copyto(out, r)
        return out
    return r


def _reduction(np_name, mx_name):
    def fn(a, axis=None, dtype=None, out=None, keepdims=False, **kw):
        return _reduce(np_name, mx_name, a, axis=axis, dtype=dtype, out=out, keepdims=keepdims)
    fn.__name__ = np_name
    return fn


REDUCTIONS = {
    "sum": _reduction("sum", "sum"), "prod": _reduction("prod", "prod"),
    "max": _reduction("max", "max"), "min": _reduction("min", "min"),
    "amax": _reduction("max", "max"), "amin": _reduction("min", "min"),
    "mean": _reduction("mean", "mean"), "any": _reduction("any", "any"),
    "all": _reduction("all", "all"), "nanmax": _reduction("nanmax", None),
    "nanmin": _reduction("nanmin", None), "std": _reduction("std", None),
    "var": _reduction("var", None),
}


def count_nonzero(a, axis=None):
    a = asarray(a)
    return _reduce("sum", "sum", UFUNCS["not_equal"](a, 0), axis=axis, dtype=np.int64)


def argmax(a, axis=None):
    from woof.backend.facade import _f64words
    r = _f64words.arg_extreme(a, axis, True)
    return r if r is not None else from_host(np.asarray(np.argmax(_host(a), axis=axis)))


def argmin(a, axis=None):
    from woof.backend.facade import _f64words
    r = _f64words.arg_extreme(a, axis, False)
    return r if r is not None else from_host(np.asarray(np.argmin(_host(a), axis=axis)))


def concatenate(arrays, axis=0, out=None, dtype=None):
    arrays = [asarray(x) for x in arrays]
    rdt = np.result_type(*[x.dtype for x in arrays]) if dtype is None else np.dtype(dtype)
    if on_host(rdt):
        r = from_host(np.concatenate([x.get() for x in arrays], axis=axis).astype(rdt))
    else:
        mx = _mx()
        r = _wrap(mx.concatenate([operand_values(x, rdt) for x in arrays], axis=axis), rdt)
    if out is not None:
        copyto(out, r)
        return out
    return r


def stack(arrays, axis=0, out=None):
    arrays = [asarray(x) for x in arrays]
    rdt = np.result_type(*[x.dtype for x in arrays])
    if on_host(rdt):
        r = from_host(np.stack([x.get() for x in arrays], axis=axis))
    else:
        mx = _mx()
        r = _wrap(mx.stack([operand_values(x, rdt) for x in arrays], axis=axis), rdt)
    if out is not None:
        copyto(out, r)
        return out
    return r


def broadcast_to(a, shape):
    a = asarray(a)
    shape = tuple(int(n) for n in shape)
    nd = len(shape)
    src_shape = (1,) * (nd - a.ndim) + a.shape
    src_strides = (0,) * (nd - a.ndim) + a.strides
    strides = tuple(0 if s == 1 and n != 1 else st for s, n, st in zip(src_shape, shape, src_strides))
    for s, n in zip(src_shape, shape):
        if s != 1 and s != n:
            raise ValueError(f"cannot broadcast {a.shape} to {shape}")
    return ndarray(shape, a.dtype, _storage=a._st, _offset=a._offset, _strides=strides)


def allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return bool(np.allclose(_host(a), _host(b), rtol=rtol, atol=atol, equal_nan=equal_nan))


# ---------------------------------------------------------------- ndarray methods

def _inplace(name):
    fn = UFUNCS[name]

    def method(self, other):
        from woof.backend.facade import _capture
        if _capture.defer(method, self, other):
            return self
        if _strict_in_place(name, self, other):
            _subnormal_arith(name, self, other, into=self)
            return self
        if not _keeps_subnormals():
            from woof.backend.facade._write import arith_in_place
            if arith_in_place(name, self, other):
                return self
        r = fn(self, other)
        if not np.can_cast(r.dtype, self.dtype, "same_kind"):
            # NumPy's and CuPy's rule: ``integers /= 2`` is an error, not a truncation
            raise TypeError(f"in-place {name}: a {r.dtype} result cannot be cast to {self.dtype}")
        self._write(operand_values(r, self.dtype))
        return self
    return method


_DUNDER = {
    "__add__": ("add", False), "__radd__": ("add", True),
    "__sub__": ("subtract", False), "__rsub__": ("subtract", True),
    "__mul__": ("multiply", False), "__rmul__": ("multiply", True),
    "__truediv__": ("divide", False), "__rtruediv__": ("divide", True),
    "__floordiv__": ("floor_divide", False), "__rfloordiv__": ("floor_divide", True),
    "__pow__": ("power", False), "__rpow__": ("power", True),
    "__mod__": ("remainder", False), "__rmod__": ("remainder", True),
    "__and__": ("bitwise_and", False), "__rand__": ("bitwise_and", True),
    "__or__": ("bitwise_or", False), "__ror__": ("bitwise_or", True),
    "__xor__": ("bitwise_xor", False), "__rxor__": ("bitwise_xor", True),
    "__lshift__": ("left_shift", False), "__rshift__": ("right_shift", False),
    "__lt__": ("less", False), "__le__": ("less_equal", False),
    "__gt__": ("greater", False), "__ge__": ("greater_equal", False),
    "__eq__": ("equal", False), "__ne__": ("not_equal", False),
}

for _name, (_uf, _reflected) in _DUNDER.items():
    def _make(uf=_uf, reflected=_reflected):
        fn = UFUNCS[uf]
        if reflected:
            return lambda self, other: fn(other, self)
        return lambda self, other: fn(self, other)
    setattr(ndarray, _name, _make())


def _pow(self, other):
    # NumPy's ``a ** 2`` on a float array is ``square(a)`` (fast_scalar_power):
    # for binary64, square's GPU kernel (the same words) rather than the host power
    if (self.dtype == np.float64 and type(other) in (int, float) and other == 2
            and _f64_on_device()):
        return UFUNCS["square"](self)
    return UFUNCS["power"](self, other)


ndarray.__pow__ = _pow

for _name, _uf in {"__iadd__": "add", "__isub__": "subtract", "__imul__": "multiply",
                   "__itruediv__": "divide", "__ifloordiv__": "floor_divide",
                   "__ipow__": "power", "__imod__": "remainder", "__iand__": "bitwise_and",
                   "__ior__": "bitwise_or", "__ixor__": "bitwise_xor"}.items():
    setattr(ndarray, _name, _inplace(_uf))

ndarray.__neg__ = lambda self: UFUNCS["negative"](self)
ndarray.__pos__ = lambda self: self.copy()
ndarray.__abs__ = lambda self: UFUNCS["abs"](self)
ndarray.__invert__ = lambda self: _apply("invert", "bitwise_invert", self)
ndarray.__hash__ = None
# a @ b: on the GPU in fast mode (woof.backend.facade._matmul), else NumPy's
# matmul on the host words (cupy.matmul in the facade)
def _matmul(a, b):
    from woof.backend.facade._matmul import matmul
    r = matmul(a, b)
    return r if r is not None else from_host(np.matmul(_host(a), _host(b)))


def _dot(a, b):
    from woof.backend.facade._matmul import dot
    r = dot(a, b)
    return r if r is not None else from_host(np.dot(_host(a), _host(b)))


ndarray.__matmul__ = lambda self, other: _matmul(self, other)
ndarray.__rmatmul__ = lambda self, other: _matmul(other, self)

def _cumsum(a, axis=None, dtype=None):
    from woof.backend.facade._indexglue import cumsum
    r = cumsum(a, axis, dtype)
    return r if r is not None else from_host(np.cumsum(_host(a), axis=axis, dtype=dtype))


def _take(a, indices, axis=None, mode="raise"):
    from woof.backend.facade._indexglue import take
    r = take(a, indices, axis, mode)
    return r if r is not None else from_host(np.take(_host(a), _host(indices), axis=axis, mode=mode))


def _scan_out(r, out):
    if out is None:
        return r
    copyto(out, r)
    return out


# .real / .imag: the array itself and zeros for a real dtype; for a complex
# one, views of the parts over the same storage (the real part at the
# element's offset, the imaginary half an element on), so that writes
# through them land in the array, as CuPy's and NumPy's do
def _complex_part(a, imag):
    part = np.dtype(a.dtype.char.lower())
    return ndarray(a.shape, part, _storage=a._st, _offset=a._offset + (part.itemsize if imag else 0),
                   _strides=a.strides)


ndarray.real = property(lambda self: _complex_part(self, False) if self.dtype.kind == "c" else self)
ndarray.imag = property(lambda self: _complex_part(self, True)
                        if self.dtype.kind == "c" else zeros(self.shape, self.dtype))

METHODS = {name: fn for name, fn in REDUCTIONS.items()}
METHODS.update({
    "clip": clip,
    "argmax": argmax, "argmin": argmin,
    "nonzero": lambda a: where_(a),
    "round": lambda a, decimals=0: UFUNCS["round"](a) if decimals == 0 else
    from_host(np.round(a.get(), decimals)),
    "cumsum": lambda a, axis=None, dtype=None, out=None: _scan_out(_cumsum(a, axis, dtype), out),
    "dot": _dot,
    "take": lambda a, indices, axis=None, out=None, mode="raise": _scan_out(
        _take(a, indices, axis, mode), out),
})
