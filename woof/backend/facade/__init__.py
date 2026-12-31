"""A CuPy-compatible module for the ``mlx`` (and ``cpu``) backends.

:func:`woof.backend.install` puts this module in ``sys.modules["cupy"]``, so
every ``import cupy as cp`` in woof gets it and runs unchanged.  It
implements the part of CuPy's API that woof uses (the census in
tools/cupy_surface_census.py lists it); any other attribute raises
:class:`BackendUnsupported` naming it, so a gap fails loudly at its first use
instead of degrading.

Arrays are :class:`woof.backend.facade._array.ndarray`; raw kernels
(``RawModule``/``RawKernel``) are the same CUDA source translated to Metal
(:mod:`woof.backend.translate`, :mod:`woof.backend.metal.loader`).
"""

from __future__ import annotations

import builtins
import sys
import types

import numpy as np

from woof.backend.facade import cuda
from woof.backend.facade._array import ndarray
from woof.backend.facade._ops import (  # noqa: F401  -- the public surface
    REDUCTIONS, UFUNCS, allclose, arange, argmax, argmin, array, ascontiguousarray,
    asfortranarray, asnumpy, asarray, broadcast_to, clip, concatenate, copyto,
    count_nonzero, empty, empty_like, full, full_like, linspace, ones, ones_like,
    stack, where_ as where, zeros, zeros_like,
)

__woof_facade__ = True
__version__ = "14.0.0+woof.facade"
#: Bytes in the largest one-dimensional uint8 allocation (woof sizes
#: scratch pools with it; MLX sizes an array with int32).
MAX_ALLOCATION_BYTES = 2**31 - 1

_kind: str | None = None


class BackendUnsupported(AttributeError):
    """A CuPy attribute the woof facade does not implement."""


def configure(kind: str):
    global _kind
    if kind != "mlx":
        raise BackendUnsupported(f"the facade backend {kind!r} is not implemented yet")
    from woof.backend.metal.loader import set_wired_limit, share_one_stream
    set_wired_limit()
    share_one_stream()
    _kind = kind


# dtypes: NumPy's own, as CuPy's are.
float16, float32, float64 = np.float16, np.float32, np.float64
int8, int16, int32, int64 = np.int8, np.int16, np.int32, np.int64
uint8, uint16, uint32, uint64 = np.uint8, np.uint16, np.uint32, np.uint64
bool_, complex64, complex128 = np.bool_, np.complex64, np.complex128
dtype = np.dtype
result_type, promote_types, can_cast = np.result_type, np.promote_types, np.can_cast
finfo, iinfo = np.finfo, np.iinfo
nan, inf, pi, e, newaxis = np.nan, np.inf, np.pi, np.e, None

globals().update(UFUNCS)
globals().update(REDUCTIONS)


def get_array_module(*args):
    import sys
    return sys.modules[__name__] if builtins.any(isinstance(a, ndarray) for a in args) else np


def isscalar(x):
    return np.isscalar(x)


def shape(a):
    return a.shape if isinstance(a, ndarray) else np.shape(a)          # as CuPy: also of None, a number or a list


def ndim(a):
    return a.ndim if isinstance(a, ndarray) else np.ndim(a)


def size(a):
    return a.size if isinstance(a, ndarray) else np.size(a)


def reshape(a, shape):
    return asarray(a).reshape(shape)


def ravel(a, order="C"):
    return asarray(a).ravel(order)


def transpose(a, axes=None):
    return asarray(a).transpose(axes)


def swapaxes(a, x, y):
    return asarray(a).swapaxes(x, y)


def squeeze(a, axis=None):
    return asarray(a).squeeze(axis)


def expand_dims(a, axis):
    a = asarray(a)
    axis = axis % (a.ndim + 1)
    return a.reshape(a.shape[:axis] + (1,) + a.shape[axis:])


def copy(a):
    return asarray(a).copy()


def flatnonzero(a):
    from woof.backend.facade._indexglue import flat_nonzero
    flat = flat_nonzero(a)
    if flat is not None:
        from woof.backend.facade._ops import _wrap
        return _wrap(flat, np.int64, fresh=True)
    return asarray(np.flatnonzero(asnumpy(a)))


def nonzero(a):
    return where(a)


def take(a, indices, axis=None, out=None, mode="raise"):
    from woof.backend.facade._indexglue import take as device_take
    r = device_take(a, indices, axis, mode)
    if r is not None:
        if out is not None:
            copyto(out, r)
            return out
        return r
    host = np.take(asnumpy(a), asnumpy(indices) if isinstance(indices, ndarray) else indices,
                   axis=axis, mode=mode)
    if out is not None:
        copyto(out, asarray(host))
        return out
    return asarray(host)


def roll(a, shift, axis=None):
    return asarray(np.roll(asnumpy(a), shift, axis=axis))


def tile(a, reps):
    return asarray(np.tile(asnumpy(a), reps))


def repeat(a, repeats, axis=None):
    if isinstance(a, ndarray) and a.size and isinstance(repeats, (int, np.integer)) and repeats > 0:
        import mlx.core as mx
        from woof.backend.facade import _ops
        a, axis = (a.ravel(), 0) if axis is None else (a, axis)
        if -a.ndim <= axis < a.ndim:
            return _ops._wrap(mx.repeat(a._values(), int(repeats), axis=axis % a.ndim), a.dtype)
    if isinstance(repeats, ndarray):
        repeats = asnumpy(repeats)
    return asarray(np.repeat(asnumpy(a), repeats, axis=axis))


def meshgrid(*xi, **kw):
    return [asarray(m) for m in np.meshgrid(*[asnumpy(x) for x in xi], **kw)]


def indices(dimensions, dtype=int, sparse=False):
    r = np.indices(tuple(int(d) for d in dimensions), dtype=dtype, sparse=sparse)
    return tuple(asarray(x) for x in r) if sparse else asarray(r)


def unique(a, **kw):
    r = np.unique(asnumpy(a), **kw)
    return tuple(asarray(x) for x in r) if isinstance(r, tuple) else asarray(r)


def sort(a, axis=-1, kind=None):
    from woof.backend.facade._indexglue import sort as device_sort
    r = device_sort(a, axis, kind)
    if r is not None:
        return r
    return asarray(np.sort(asnumpy(a), axis=axis, kind=kind))


def partition(a, kth, axis=-1):
    """``a`` with its ``kth`` entries where a sort puts them (WOOF-RDA's 4dvar gradient clip)."""
    from woof.backend.facade._indexglue import stable_sort
    r = stable_sort(a, axis) if isinstance(a, ndarray) else None
    return asarray(np.partition(asnumpy(a), kth, axis=axis)) if r is None else r


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    # a host reduction like sort/unique above (woof.ad.gfs_v17.check gates, hex ad_doors spacing)
    r = asarray(np.median(asnumpy(a), axis=axis, keepdims=keepdims))
    if out is not None:
        out[...] = r
        return out
    return r


def _host_quantile(fn):
    # a host reduction like median (WOOF-RDA's 4dvar L-BFGS gradient soft clip: cp.percentile)
    def reduce(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *,
               interpolation=None):
        r = asarray(fn(asnumpy(a), asnumpy(q) if isinstance(q, ndarray) else q, axis=axis,
                       method=interpolation or method, keepdims=keepdims))
        if out is not None:
            out[...] = r
            return out
        return r
    reduce.__name__ = fn.__name__
    return reduce


percentile = _host_quantile(np.percentile)
quantile = _host_quantile(np.quantile)


def argsort(a, axis=-1, kind=None):
    # CuPy's signature: the MPAS longwave groups columns with kind='stable'.
    from woof.backend.facade._indexglue import argsort as device_argsort
    r = device_argsort(a, axis, kind)
    if r is not None:
        return r
    return asarray(np.argsort(asnumpy(a), axis=axis, kind=kind))


def searchsorted(a, v, side="left"):
    from woof.backend.facade._indexglue import searchsorted as device_search
    r = device_search(a, v, side)
    if r is not None:
        return r
    return asarray(np.searchsorted(asnumpy(a), asnumpy(v), side=side))


def cumsum(a, axis=None, dtype=None, out=None):
    from woof.backend.facade._indexglue import cumsum as device_cumsum
    r = device_cumsum(a, axis, dtype)
    r = r if r is not None else asarray(np.cumsum(asnumpy(a), axis=axis, dtype=dtype))
    if out is not None:
        out[...] = r
        return out
    return r


def diff(a, n=1, axis=-1, prepend=np._NoValue, append=np._NoValue):
    ends = {k: asnumpy(v) for k, v in (("prepend", prepend), ("append", append)) if v is not np._NoValue}
    return asarray(np.diff(asnumpy(a), n=n, axis=axis, **ends))


def dot(a, b):
    from woof.backend.facade._ops import _dot
    return _dot(a, b)


def vdot(a, b):
    """CuPy's vdot: both flattened, the first conjugated; a 0-d array."""
    a, b = asarray(a), asarray(b)
    if np.iscomplexobj(np.zeros(0, a.dtype)):
        return asarray(np.array(np.vdot(asnumpy(a), asnumpy(b))))
    if a.size != b.size:
        raise ValueError("cupy.vdot: the arrays must have the same number of elements")
    return REDUCTIONS["sum"](UFUNCS["multiply"](a.ravel(), b.ravel()))


def array_equal(a, b, equal_nan=False):
    # CuPy's answer is a 0-d device array (``.item()``, ``bool()``)
    return asarray(np.array(np.array_equal(asnumpy(a), asnumpy(b), equal_nan=equal_nan)))


def isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return asarray(np.isclose(asnumpy(a), asnumpy(b), rtol=rtol, atol=atol, equal_nan=equal_nan))


def pad(a, pad_width, mode="constant", **kw):
    return asarray(np.pad(asnumpy(a), pad_width, mode=mode, **kw))


def atleast_1d(*arys):
    r = [asarray(a) if asarray(a).ndim else asarray(a).reshape(1) for a in arys]
    return r[0] if len(r) == 1 else r


# Host-evaluated array functions: NumPy on a host copy (unified memory, so
# no transfer over a bus), the result back in a facade array.  Word for word
# NumPy's -- index and integer work exactly as CuPy's; the floating ones
# (interp, gradient, cross, outer, matmul, linalg) are NumPy's arithmetic, a
# recorded delta against cuBLAS/cuSOLVER rather than a translated kernel.
def _on_host(np_fn):
    def fn(*args, **kwargs):
        def down(x):
            if isinstance(x, ndarray):
                return asnumpy(x)
            if isinstance(x, (list, tuple)):
                return type(x)(down(y) for y in x)
            return x

        def up(r):
            if isinstance(r, (np.ndarray, np.generic)):
                # NumPy scalars (linalg.norm, det, ...) come back as 0-d device
                # arrays, as CuPy's do, so `.get()` and `.item()` work on them.
                return asarray(r)
            if isinstance(r, tuple) and hasattr(r, "_fields"):
                # NumPy 2's named results (linalg.eigh's EighResult, ...)
                return type(r)(*(up(y) for y in r))
            if isinstance(r, (list, tuple)):
                return type(r)(up(y) for y in r)
            return r
        return up(np_fn(*[down(a) for a in args], **{k: down(v) for k, v in kwargs.items()}))
    fn.__name__ = np_fn.__name__
    fn.__doc__ = f"NumPy's {np_fn.__name__} on the host (woof facade)."
    return fn


for _name in ("eye", "identity", "broadcast_arrays", "bincount", "interp", "gradient", "cross",
              "diagonal", "isin", "lexsort", "unravel_index", "ravel_multi_index", "take_along_axis",
              "outer", "matmul", "nan_to_num", "packbits", "unpackbits", "fromfile", "load", "tril",
              "triu", "histogram", "digitize", "einsum", "trapz" if hasattr(np, "trapz") else "trapezoid",
              "argwhere", "divmod", "angle"):
    globals()[_name] = _on_host(getattr(np, _name))
broadcast_shapes = np.broadcast_shapes
_host_matmul = globals()["matmul"]


def matmul(a, b, out=None, **kwargs):
    """``cupy.matmul``: on the GPU in fast mode (woof.backend.facade._matmul), else NumPy's on the host."""
    if out is None and not kwargs:
        from woof.backend.facade._matmul import matmul as device_matmul
        r = device_matmul(a, b)
        if r is not None:
            return r
    if out is not None:
        kwargs["out"] = out
    return _host_matmul(a, b, **kwargs)


def _signed_inf(x, out, compare):
    """``cupy.isposinf``/``isneginf``: an infinity (``isinf``, whose binary64
    form reads the words) of the asked sign, on the device."""
    r = UFUNCS["logical_and"](UFUNCS["isinf"](x), UFUNCS[compare](x, 0))
    if out is None:
        return r
    copyto(out, r)
    return out


def isposinf(x, out=None):
    return _signed_inf(x, out, "greater")


def isneginf(x, out=None):
    return _signed_inf(x, out, "less")


def moveaxis(a, source, destination):
    """A view, as CuPy's (a transpose of the same buffer)."""
    return _moveaxis_view(asarray(a), source, destination)


def _moveaxis_view(a, source, destination):
    from numpy.lib.array_utils import normalize_axis_tuple
    src = normalize_axis_tuple(source, a.ndim, "source")
    dst = normalize_axis_tuple(destination, a.ndim, "destination")
    order = [n for n in range(a.ndim) if n not in src]
    for d, s_ in sorted(zip(dst, src)):
        order.insert(d, s_)
    return a.transpose(order)


class _OGrid:
    def __getitem__(self, key):
        return [asarray(g) for g in np.ogrid[key]]


ogrid = _OGrid()
linalg = types.SimpleNamespace(**{n: _on_host(getattr(np.linalg, n))
                                  for n in ("eigh", "eigvalsh", "solve", "lstsq", "inv", "norm", "cholesky",
                                            "det", "svd", "qr")})
_host_norm = linalg.norm


def _norm(x, ord=None, axis=None, keepdims=False):
    """``linalg.norm``.  The 2-norm of a whole C-contiguous binary64 array of
    ``MIN_DEVICE`` or more values on Metal is ``sqrt(sum(x * x))`` on the GPU
    by default (user decision 2026-12-13, the fastest route: 33 to 7 ms on
    44.6 M values, an M3 Max; WOOF-RDA's L-BFGS takes 72 a cycle), not
    NumPy's (OpenBLAS ``dnrm2``) words.  Under ``WOOF_DETERMINISTIC=1`` (or
    exact or strict numerics), with ``WOOF_METAL_F64_HOST=1``, for any other
    argument, or when the squares overflow or underflow (a result that is not
    finite or is below 1e-140, where ``dnrm2``'s scaling matters), it is
    NumPy's on the host."""
    if ord is None and axis is None and isinstance(x, ndarray) and x.dtype == np.float64:
        from woof.backend.facade._f64sum import MIN_DEVICE
        from woof.backend.facade._ops import _f64_on_device
        from woof.determinism import enabled
        if x.size >= MIN_DEVICE and x.is_c_contiguous() and _f64_on_device() and not enabled():
            r = UFUNCS["sqrt"](REDUCTIONS["sum"](UFUNCS["square"](x)))
            v = float(r.get())
            if np.isfinite(v) and v >= 1e-140:
                return r.reshape((1,) * x.ndim) if keepdims else r
    return _host_norm(x, ord=ord, axis=axis, keepdims=keepdims)


linalg.norm = _norm


def putmask(a, mask, values):
    if np.ndim(values) == 0 and isinstance(mask, ndarray) and mask.shape == a.shape:
        copyto(a, where(mask.astype(np.bool_), asarray(values, dtype=a.dtype), a))
        return
    host = asnumpy(a)
    np.putmask(host, asnumpy(mask), asnumpy(values) if isinstance(values, ndarray) else values)
    copyto(a, asarray(host))


def put_along_axis(arr, indices, values, axis):
    """NumPy's on a host copy, written back into ``arr`` (woof.ad.regional's reflectivity measure)."""
    host = np.array(asnumpy(arr))
    np.put_along_axis(host, asnumpy(indices), asnumpy(values) if isinstance(values, ndarray) else values, axis)
    copyto(arr, asarray(host))


def shares_memory(a, b, max_work=None):
    """Same storage and overlapping byte intervals (a view shares its base's
    storage).  Interval overlap, as CuPy's may_share_memory answers it."""
    if not (isinstance(a, ndarray) and isinstance(b, ndarray)) or a._st is not b._st:
        return False
    if a.size == 0 or b.size == 0:
        return False

    def bounds(x):
        lo = x._offset + builtins.sum(builtins.min(0, (n - 1) * st) for n, st in zip(x.shape, x.strides))
        hi = x._offset + builtins.sum(builtins.max(0, (n - 1) * st) for n, st in zip(x.shape, x.strides)) + x.itemsize
        return lo, hi
    (alo, ahi), (blo, bhi) = bounds(a), bounds(b)
    return alo < bhi and blo < ahi


may_share_memory = shares_memory


def clear_memo():
    return None


# FFTs: NumPy's pocketfft on the host -- a recorded delta against cuFFT
# (DA perturbations, stochastic patterns), never a parity claim.
def _fft_on_host(np_fn):
    """A ``cupy.fft`` transform on the host.  Inside a CUDA-graph capture
    (spectral nudging's captured operator) it is recorded as a host step:
    its result array is allocated once, now, and each replay rewrites it
    from the input's values at that point, as CUDA's graph reruns the
    cuFFT node into its graph-owned output."""
    eager = _on_host(np_fn)

    def fn(a, *args, **kwargs):
        from woof.backend.facade import _capture
        if _capture.recording() is None or not isinstance(a, ndarray):
            return eager(a, *args, **kwargs)
        if builtins.any(isinstance(x, ndarray) for x in (*args, *kwargs.values())):
            _capture.refuse(f"cupy.fft.{np_fn.__name__} with array arguments past the input")
            return eager(a, *args, **kwargs)
        like = np_fn(np.zeros(a.shape, a.dtype), *args, **kwargs)
        with _capture.suspended():
            out = empty(like.shape, like.dtype)
        _capture.defer(lambda: out.set(np.asarray(np_fn(a.get(), *args, **kwargs))))
        return out
    fn.__name__ = np_fn.__name__
    fn.__doc__ = eager.__doc__
    return fn


fft = types.ModuleType("cupy.fft")
fft.__dict__.update({n: _fft_on_host(getattr(np.fft, n)) for n in (
    "fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "rfft2", "irfft2", "fftn", "ifftn", "rfftn",
    "irfftn", "hfft", "ihfft")})
fft.__path__ = []
fft.fftfreq, fft.rfftfreq = _on_host(np.fft.fftfreq), _on_host(np.fft.rfftfreq)
fft.fftshift, fft.ifftshift = _on_host(np.fft.fftshift), _on_host(np.fft.ifftshift)
fft.config = types.SimpleNamespace(
    enable_nd_planning=False, get_plan_cache=lambda: types.SimpleNamespace(clear=lambda: None))
# cuFFT plans (stochastic patterns' workspace probe, DA perturbations)
fft._fft = types.ModuleType("cupy.fft._fft")
fft._fft._get_cufft_plan_nd = lambda *a, **k: _cufft().get_cufft_plan_nd(*a, **k)


def _cufft():
    from woof.backend.facade import cufft
    return cufft

# cupy.testing: NumPy's assertions on host copies
class _RandomState:
    """``cupy.random.RandomState`` with NumPy's generator on the host: the
    draws are uploaded (CuPy's cuRAND streams differ anyway, so no CUDA
    reproduction is lost; seeded draws repeat run to run)."""

    def __init__(self, seed=None):
        self._rs = np.random.RandomState(seed)

    def seed(self, seed=None):
        self._rs.seed(seed)

    @staticmethod
    def _up(values, dtype):
        return asarray(np.asarray(values).astype(dtype if dtype is not None else np.float64, copy=False))

    def random_sample(self, size=None, dtype=float):
        return self._up(self._rs.random_sample(size), dtype)

    random = random_sample

    def rand(self, *size, dtype=float):
        return self._up(self._rs.random_sample(size or None), dtype)

    def randn(self, *size, dtype=float):
        return self._up(self._rs.standard_normal(size or None), dtype)

    def standard_normal(self, size=None, dtype=float):
        return self._up(self._rs.standard_normal(size), dtype)

    def uniform(self, low=0.0, high=1.0, size=None, dtype=float):
        return self._up(self._rs.uniform(low, high, size), dtype)

    def normal(self, loc=0.0, scale=1.0, size=None, dtype=float):
        return self._up(self._rs.normal(loc, scale, size), dtype)

    def randint(self, low, high=None, size=None, dtype=int):
        return asarray(self._rs.randint(low, high, size).astype(dtype))


class _Generator(_RandomState):
    """``cupy.random.default_rng(seed)``: NumPy's Generator on the host, draws uploaded
    (1.2.0's gfs_v17 adjoint checks draw their directions with it)."""

    def __init__(self, seed=None):
        self._rs = np.random.default_rng(seed)

    def random(self, size=None, dtype=float):
        return self._up(self._rs.random(size), dtype)

    random_sample = random

    def integers(self, low, high=None, size=None, dtype=np.int64):
        return asarray(self._rs.integers(low, high, size).astype(dtype))


_GLOBAL_RANDOM = _RandomState()
random = types.SimpleNamespace(
    RandomState=_RandomState, seed=_GLOBAL_RANDOM.seed, default_rng=_Generator,
    Generator=_Generator,
    **{n: getattr(_GLOBAL_RANDOM, n) for n in ("random_sample", "random", "rand", "randn",
                                               "standard_normal", "uniform", "normal", "randint")})


def _testing_on_host(fn):
    def check(*args, **kwargs):
        return fn(*[asnumpy(a) if isinstance(a, ndarray) else a for a in args], **kwargs)
    check.__name__ = fn.__name__
    return check


testing = types.SimpleNamespace(**{n: _testing_on_host(getattr(np.testing, n)) for n in (
    "assert_array_equal", "assert_array_almost_equal", "assert_allclose", "assert_array_less",
    "assert_array_max_ulp", "assert_array_almost_equal_nulp", "assert_equal")})

get_default_memory_pool = cuda.get_default_memory_pool
get_default_pinned_memory_pool = cuda.get_default_pinned_memory_pool


# ---------------------------------------------------------------- raw kernels

class RawModule:
    """``cupy.RawModule(code=..., options=...)`` over the Metal translator."""

    def __init__(self, code=None, path=None, options=(), backend="nvrtc", translate_cucomplex=False,
                 enable_cooperative_groups=False, name_expressions=None, jitify=False):
        if code is None and path is not None:
            with open(path, "rb") as f:
                data = f.read()
            from woof.backend.facade.cuda import _MARK, _read_image
            if data.startswith(_MARK):
                # an image this facade's compile_using_nvrtc wrote (a direct compiler's cached
                # ".cubin", e.g. MPAS Noah's): its source and options, as cupy loads a cubin
                code, image_options, _filename, _digest, image_names = _read_image(data)
                options = tuple(options or ()) or image_options
                name_expressions = name_expressions or image_names
            else:
                code = data.decode("utf-8")
        if code is None:
            raise ValueError("RawModule needs code= or path=")
        from woof.backend.metal.loader import load_unit
        import hashlib
        name = "rawmodule-" + hashlib.sha256(code.encode()).hexdigest()[:12]
        self._module = load_unit(name, code, options=tuple(options or ()),
                                 name_expressions=tuple(name_expressions or ()))
        self.code = code
        self.options = tuple(options or ())

    def get_function(self, name):
        return self._module.get_function(name)

    def get_global(self, name):
        return self._module.get_global(name)

    get_global_var = get_global

    def compile(self, log_stream=None):
        return None


class RawKernel:
    """``cupy.RawKernel(code, name, options=...)``."""

    def __init__(self, code, name, options=(), backend="nvrtc", translate_cucomplex=False,
                 enable_cooperative_groups=False, jitify=False):
        self._function = RawModule(code=code, options=options).get_function(name)
        self.code = code
        self.name = name
        self.attributes = {"local_size_bytes": 0}

    def __call__(self, grid, block, args, shared_mem=0, stream=None):
        return self._function(grid, block, args, shared_mem=shared_mem, stream=stream)

    def compile(self, log_stream=None):
        return None


class _Unsupported:
    def __init__(self, name):
        self._name = name

    def __call__(self, *a, **k):
        raise BackendUnsupported(f"cupy.{self._name} is not implemented by woof's mlx backend")


from woof.backend.facade._elementwise import ElementwiseKernel, ReductionKernel  # noqa: E402
fuse = lambda *a, **k: (lambda f: f) if not a or not callable(a[0]) else a[0]  # noqa: E731

cupyx = types.ModuleType("cupyx")
cupyx.__woof_facade__ = True


def _cupyx_getattr(name):
    raise BackendUnsupported(f"cupyx.{name} is not implemented by woof's mlx backend")


cupyx.__getattr__ = _cupyx_getattr
# cupyx.scatter_add(a, slices, value) is add.at (WOOF-RDA's global 4D-Var control transform adjoint)
cupyx.scatter_add = lambda a, slices, value: UFUNCS["add"].at(a, slices, value)
# unified memory: a pinned host array is a host array
cupyx.empty_pinned = lambda shape, dtype=np.float64, order="C": np.empty(shape, dtype=dtype, order=order)
cupyx.zeros_pinned = lambda shape, dtype=np.float64, order="C": np.zeros(shape, dtype=dtype, order=order)


def _scipy_on_host(module, name):
    def fn(*a, **k):
        import importlib
        return _on_host(getattr(importlib.import_module(f"scipy.{module}"), name))(*a, **k)
    return fn


def _module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__path__ = []          # a package, so `import cupyx.scipy.special` resolves
    return m


class _HostSparse:
    """``cupyx.scipy.sparse``'s compressed matrices, held by SciPy on the
    host: built from facade or host arrays, and ``A @ x`` / ``A.dot(x)`` on
    a facade array returns a facade array (the hex moving ocean and wave
    remaps).  The product runs on the host, as the facade's other SciPy
    calls do."""

    _kind = "csr_matrix"

    def __init__(self, arg, shape=None, dtype=None, copy=False):
        import scipy.sparse as sp

        def down(x):
            if isinstance(x, ndarray):
                return asnumpy(x)
            if isinstance(x, (list, tuple)):
                return type(x)(down(y) for y in x)
            return x._host_matrix() if isinstance(x, _HostSparse) else x
        self._m = getattr(sp, self._kind)(down(arg), shape=shape, dtype=dtype, copy=copy)

    shape = property(lambda self: self._m.shape)
    dtype = property(lambda self: self.__dict__.get("_parts", {}).get("data", self._m).dtype)
    nnz = property(lambda self: self._host_matrix().nnz)
    # CuPy's compressed parts are the matrix's own device arrays.  Each is
    # made from the host words on first use and kept, and ``_host_matrix``
    # takes its words back, so ``A.data[:] = ...`` changes the matrix.
    data = property(lambda self: self._part("data"), lambda self, value: self._set_part("data", value))
    indices = property(lambda self: self._part("indices"), lambda self, value: self._set_part("indices", value))
    indptr = property(lambda self: self._part("indptr"), lambda self, value: self._set_part("indptr", value))

    def _part(self, name):
        parts = self.__dict__.setdefault("_parts", {})
        if name not in parts:
            parts[name] = asarray(getattr(self._m, name))
        return parts[name]

    def _set_part(self, name, value):
        self.__dict__.setdefault("_parts", {})[name] = asarray(value)

    def _host_matrix(self):
        """The SciPy matrix, with the words of the parts handed out (new
        arrays: SciPy may share the ones the caller built it from)."""
        for name, part in list(self.__dict__.get("_parts", {}).items()):
            setattr(self._m, name, asnumpy(part))
            if name != "data":      # SciPy's cached index order
                for flag in ("_has_sorted_indices", "_has_canonical_format"):
                    self._m.__dict__.pop(flag, None)
        return self._m

    def dot(self, other):
        if isinstance(other, _HostSparse):
            out = type(self).__new__(type(self))
            out._m = self._host_matrix() @ other._host_matrix()
            return out
        host = asnumpy(other) if isinstance(other, ndarray) else np.asarray(other)
        return asarray(np.asarray(self._host_matrix() @ host))

    __matmul__ = dot

    def toarray(self):
        return asarray(self._host_matrix().toarray())

    def get(self):
        return self._host_matrix()

    def transpose(self):
        out = _HostSparse.__new__(_HostSparse)
        out._m = self._host_matrix().transpose().tocsr()
        return out

    T = property(transpose)


class _HostCsc(_HostSparse):
    _kind = "csc_matrix"


class _HostCoo(_HostSparse):
    _kind = "coo_matrix"


class _NoPlan:
    """``cupyx.scipy.fft.get_fft_plan``: the facade's FFTs run through NumPy
    on the host, so a plan is a context that changes nothing."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


cupyx.scipy = _module("cupyx.scipy",
    sparse=_module("cupyx.scipy.sparse", csr_matrix=_HostSparse, csc_matrix=_HostCsc, coo_matrix=_HostCoo,
                   issparse=lambda x: isinstance(x, _HostSparse)),
    fft=_module("cupyx.scipy.fft", get_fft_plan=lambda *a, **k: _NoPlan(),
                **{n: getattr(fft, n) for n in vars(fft) if not n.startswith("_")}),
    special=_module("cupyx.scipy.special", **{n: _scipy_on_host("special", n)
                                              for n in ("erf", "erfc", "gamma", "gammaln")}),
    ndimage=_module("cupyx.scipy.ndimage", **{n: _scipy_on_host("ndimage", n) for n in (
        "minimum_filter", "maximum_filter", "uniform_filter", "gaussian_filter", "label", "convolve")}))
cupyx.__path__ = []
#: the facade's own submodules, for `import cupyx.scipy.special` (backend._FacadeFinder)
SUBMODULES = {"cupyx.scipy": cupyx.scipy, "cupyx.scipy.special": cupyx.scipy.special,
              "cupyx.scipy.ndimage": cupyx.scipy.ndimage, "cupyx.scipy.sparse": cupyx.scipy.sparse,
              "cupyx.scipy.fft": cupyx.scipy.fft, "cupy.fft": fft, "cupy.fft._fft": fft._fft}
# `from cupy.fft._fft import ...`: found in sys.modules, as cupy.cuda's are
sys.modules.setdefault("cupy.fft._fft", fft._fft)


def __getattr__(name):
    raise BackendUnsupported(f"cupy.{name} is not implemented by woof's mlx backend")
