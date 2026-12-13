"""Binary64 element-wise arithmetic through the Metal facade runs on the GPU, word for word.

The facade stores binary64 as its words; its add, subtract, multiply,
divide, square, negative, sqrt, the six comparisons and binary32 -> binary64
``astype`` used to run NumPy on the host copy.  They now run one translated
kernel each (woof/backend/metal/f64_soft.h, IEEE binary64 rounded to nearest
even with subnormals kept), so every word must be NumPy's (a NaN only has to
be a NaN: payloads are not compared, as elsewhere on Metal): random words,
signed zeros, infinities, NaNs, subnormals, binary32, NumPy and Python scalar
operands, 0-d and strided arrays, broadcasts, operator expressions and
in-place updates, under fast and exact numerics.  ``WOOF_METAL_F64_HOST=1``
keeps the host route.  Narrowing ``astype`` stays on the host (Metal flushes
binary32 subnormal kernel results), and its words are checked too.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")

N = 1 << 14
BINARY = ("add", "subtract", "multiply", "divide", "less", "less_equal", "greater", "greater_equal",
          "equal", "not_equal")
UNARY = ("negative", "sqrt", "square")


@pytest.fixture(params=["0", "1"], ids=["fast", "exact"])
def cp(request, monkeypatch):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    monkeypatch.setenv("GPUWM_WRF_EXACT", request.param)
    monkeypatch.delenv("WOOF_METAL_F64_HOST", raising=False)
    import cupy
    return cupy


def _f64(rng, n):
    w = rng.integers(0, 2 ** 64, n, dtype=np.uint64).view(np.float64).copy()
    sp = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -5e-324, 2.2250738585072014e-308,
                   1.7976931348623157e308, 1.0, -1.0, 3.0, 0.1])
    w[:sp.size] = sp
    w[sp.size:2 * sp.size] = sp[::-1]
    sub = rng.integers(0, 2 ** 52, n // 8, dtype=np.uint64).view(np.float64)
    w[-sub.size:] = sub
    return w


def _f32(rng, n):
    f = rng.integers(0, 2 ** 32, n, dtype=np.uint64).astype(np.uint32).view(np.float32).copy()
    f[:4] = [1e-45, -1e-45, 1e-40, np.nan]
    return f


def _same(dev, host):
    got = dev.get()
    assert got.dtype == host.dtype and got.shape == host.shape
    if host.dtype.kind != "f":
        np.testing.assert_array_equal(got, host)
        return
    u = np.uint64 if host.dtype == np.float64 else np.uint32
    gn, hn = np.isnan(got), np.isnan(host)
    assert (gn == hn).all()
    assert (got.view(u)[~hn] == host.view(u)[~hn]).all()


def _cases(cp, rng):
    a, b, f = _f64(rng, N), _f64(rng, N)[rng.permutation(N)], _f32(rng, N)
    A, B, F = cp.asarray(a), cp.asarray(b), cp.asarray(f)
    for name in BINARY:
        yield name, (A, B), (a, b)
        yield name, (A, F), (a, f)
        yield name, (F, A), (f, a)
        yield name, (A, 2.5), (a, 2.5)
        yield name, (A, 3), (a, 3)
        yield name, (A[:64, None], B[None, :64]), (a[:64, None], b[None, :64])
    for name in UNARY:
        yield name, (A,), (a,)


def test_binary64_ufuncs_are_numpys_words(cp):
    from woof.backend.facade import _ops
    rng = np.random.default_rng(11)
    with np.errstate(all="ignore"):
        for name, dev, host in _cases(cp, rng):
            _same(_ops.UFUNCS[name](*dev), getattr(np, name)(*host))
    assert any(k[0] == "add" for k in _ops._F64_KERNELS), "the add ran on the host"


def test_expressions_and_in_place(cp):
    rng = np.random.default_rng(12)
    a, b = _f64(rng, N), _f64(rng, N)
    A, B = cp.asarray(a), cp.asarray(b)
    with np.errstate(all="ignore"):
        _same((A * 2.0 + B) / 3.0, (a * 2.0 + b) / 3.0)
        C, c = cp.asarray(a.copy()), a.copy()
        C += B
        c += b
        _same(C, c)


def test_scalars_views_and_host_fallbacks(cp):
    from woof.backend.facade import _ops
    rng = np.random.default_rng(15)
    a, f = _f64(rng, 512), _f32(rng, 512)
    A, F = cp.asarray(a), cp.asarray(f)
    I, i = cp.asarray(np.arange(512, dtype=np.int64)), np.arange(512, dtype=np.int64)
    with np.errstate(all="ignore"):
        _same(2.5 - A, 2.5 - a)
        _same(A[::3] * A[1::3][:A[::3].shape[0]], a[::3] * a[1::3][:a[::3].shape[0]])
        _same(cp.asarray(a[7]) + cp.asarray(a[9]), np.asarray(a[7]) + np.asarray(a[9]))
        _same(F * np.float64(0.1), f * np.float64(0.1))
        _same(F * 0.1, f * 0.1)
        _same(F < 0.1, f < 0.1)
        _same(I + A, i + a)
        _same(A + 2 ** 60 + 1, a + 2 ** 60 + 1)
    assert _ops._f64_device("multiply", (F, 0.1), np.float32) is None, "binary32 with a Python float stays binary32"


def test_astype_between_binary32_and_binary64(cp):
    rng = np.random.default_rng(13)
    g = np.concatenate([_f64(rng, N), rng.standard_normal(N) * 10.0 ** rng.integers(-50, 40, N),
                        [1e-40, 1.4e-45, 7.006e-46, 7.0065e-46, -1e-39, 3.4028235e38, 3.40282357e38, 3.5e38]])
    f = _f32(rng, N)
    with np.errstate(all="ignore"):
        _same(cp.asarray(g).astype(np.float32), g.astype(np.float32))
        _same(cp.asarray(f).astype(np.float64), f.astype(np.float64))


def test_host_route_opt_out(cp, monkeypatch):
    from woof.backend.facade import _ops
    monkeypatch.setenv("WOOF_METAL_F64_HOST", "1")
    assert _ops._f64_device("add", (cp.zeros(4, dtype=np.float64), 1.0), np.float64) is None
    a = _f64(np.random.default_rng(14), 256)
    _same(cp.asarray(a) * 3.0, a * 3.0)
