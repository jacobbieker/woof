"""Binary64 glue through the Metal facade runs on the GPU from the words, word for word NumPy's.

woof.backend.facade._f64words: ``where``, ``abs``/``copysign``/``sign``, the
predicates, ``floor``/``ceil``/``trunc``/``rint``, ``maximum``/``minimum``/
``fmax``/``fmin``, narrowing and integer ``astype``, the max/min/any/all
reductions over any axes, axis ``sum``/``mean`` in NumPy's order
(woof.backend.facade._f64sum.axis_sum) and ``argmax``/``argmin``.  They used
to run NumPy on the host copy; every word must still be NumPy's (a NaN only
has to be a NaN): random words, signed zeros, infinities, NaNs, subnormals,
halfway cases, binary32/integer/scalar operands, broadcasts, strided views,
shapes and axes, under fast and exact numerics, and none of them may touch
the host (``_ops.from_host`` is counted).  ``WOOF_METAL_F64_HOST=1`` keeps the
host route.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")

N = 1 << 13


@pytest.fixture(params=["0", "1"], ids=["fast", "exact"])
def cp(request, monkeypatch):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    monkeypatch.setenv("GPUWM_WRF_EXACT", request.param)
    monkeypatch.delenv("WOOF_METAL_F64_HOST", raising=False)
    # every shape on the GPU (the words are what is graded; the serial-length
    # host choice is graded on its own)
    from woof.backend.facade import _f64sum
    monkeypatch.setattr(_f64sum, "COLUMNS_MIN", 0)
    import cupy
    return cupy


@pytest.fixture
def host_calls(monkeypatch):
    """Every facade upload of host words (``from_host``) made while the test
    runs, after its inputs were uploaded (call ``host_calls.clear()``)."""
    from woof.backend.facade import _ops
    import traceback
    calls = []
    real = _ops.from_host

    def counted(h):
        line = next((f"{f.name}:{f.lineno}" for f in reversed(traceback.extract_stack()[:-1]) if f.filename == __file__), "")
        calls.append((np.asarray(h).dtype.str, np.shape(h), line))
        return real(h)
    monkeypatch.setattr(_ops, "from_host", counted)
    return calls


SPECIAL = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, -np.nan, 5e-324, -5e-324, 2.2250738585072014e-308,
                    -2.225073858507201e-308, 1.7976931348623157e308, -1.7976931348623157e308, 1.0, -1.0,
                    0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.49999999999999994, -0.49999999999999994,
                    4503599627370495.5, -4503599627370495.5, 4503599627370496.0, 9007199254740993.0,
                    0.1, -0.7, 3.0, 1e300, -1e-300, 2 ** 52 + 0.5, 2 ** 53 - 1.0])


def _f64(rng, n):
    w = rng.integers(0, 2 ** 64, n, dtype=np.uint64).view(np.float64).copy()
    w[:SPECIAL.size] = SPECIAL
    w[SPECIAL.size:2 * SPECIAL.size] = SPECIAL[::-1]
    m = n // 4
    w[2 * SPECIAL.size:2 * SPECIAL.size + m] = (rng.standard_normal(m) * 10.0 ** rng.integers(-5, 18, m))
    w[-m:] = np.round(rng.standard_normal(m) * 1e3) / 4          # halves and quarters for rint
    sub = rng.integers(0, 2 ** 52, n // 16, dtype=np.uint64).view(np.float64)
    w[-m - sub.size:-m] = sub * np.where(rng.random(sub.size) < 0.5, 1, -1)
    return w


def _same(dev, host):
    got = dev.get() if hasattr(dev, "get") else np.asarray(dev)
    host = np.asarray(host)
    assert got.dtype == host.dtype, (got.dtype, host.dtype)
    assert got.shape == host.shape, (got.shape, host.shape)
    if host.dtype.kind != "f":
        np.testing.assert_array_equal(got, host)
        return
    u = np.uint64 if host.dtype == np.float64 else np.uint32
    gn, hn = np.isnan(got), np.isnan(host)
    nb = np.flatnonzero(gn != hn)
    assert nb.size == 0, (nb[:5], got.reshape(-1)[nb[:5]], host.reshape(-1)[nb[:5]])
    bad = np.flatnonzero(got.view(u)[~hn] != host.view(u)[~hn])
    assert bad.size == 0, (bad[:5], got[~hn][bad[:5]], host[~hn][bad[:5]])


UNARY = ("abs", "absolute", "fabs", "floor", "ceil", "trunc", "rint", "sign", "isnan", "isinf", "isfinite",
         "signbit")
BINARY = ("maximum", "minimum", "fmax", "fmin", "copysign")


def _named(label, dev, host):
    try:
        _same(dev, host)
    except AssertionError as e:
        raise AssertionError(f"{label}: {e}") from None


def test_elementwise_words(cp, host_calls):
    from woof.backend.facade import _ops
    rng = np.random.default_rng(31)
    a, b = _f64(rng, N), _f64(rng, N)[rng.permutation(N)]
    f = rng.standard_normal(N).astype(np.float32)
    i = rng.integers(-2 ** 40, 2 ** 40, N)
    i32 = rng.integers(-2 ** 31, 2 ** 31, N, dtype=np.int64).astype(np.int32)
    A, B, F, I, I32 = cp.asarray(a), cp.asarray(b), cp.asarray(f), cp.asarray(i), cp.asarray(i32)
    host_calls.clear()
    with np.errstate(all="ignore"):
        for name in UNARY:
            _named(name, _ops.UFUNCS[name](A), getattr(np, name)(a))
            _named(name + " strided", _ops.UFUNCS[name](A[::3]), getattr(np, name)(a[::3]))
        _same(_ops.UFUNCS["round"](A), np.round(a))
        for name in BINARY:
            fn, ref = _ops.UFUNCS[name], getattr(np, name)
            _named(f"{name} AB", fn(A, B), ref(a, b))
            _named(f"{name} BA", fn(B, A), ref(b, a))
            _named(f"{name} AF", fn(A, F), ref(a, f))
            _named(f"{name} FA", fn(F, A), ref(f, a))
            _named(f"{name} AI32", fn(A, I32), ref(a, i32))
            _named(f"{name} A0", fn(A, 0.0), ref(a, 0.0))
            _named(f"{name} -0A", fn(-0.0, A), ref(-0.0, a))
            _named(f"{name} Anan", fn(A, np.float64(np.nan)), ref(a, np.float64(np.nan)))
            _named(f"{name} bcast", fn(A[:64, None], B[None, :64]), ref(a[:64, None], b[None, :64]))
        _same(cp.maximum(A, I), np.maximum(a, i))
        _same(cp.clip(A, -1.0, 2.0), np.clip(a, -1.0, 2.0))
        _same(abs(A), abs(a))
    assert host_calls == []


def test_where_words(cp, host_calls):
    rng = np.random.default_rng(32)
    a, b = _f64(rng, N), _f64(rng, N)
    f = rng.standard_normal(N).astype(np.float32)
    i = rng.integers(-5, 5, N).astype(np.int32)
    c = rng.random(N) < 0.5
    A, B, F, I, C = cp.asarray(a), cp.asarray(b), cp.asarray(f), cp.asarray(i), cp.asarray(c)
    host_calls.clear()
    _same(cp.where(C, A, B), np.where(c, a, b))
    _same(cp.where(C, A, 0.0), np.where(c, a, 0.0))
    _same(cp.where(C, -0.0, A), np.where(c, -0.0, a))
    _same(cp.where(C, A, F), np.where(c, a, f))
    _same(cp.where(I > 0, I, A), np.where(i > 0, i, a))
    _same(cp.where(I, A, B), np.where(i, a, b))
    _same(cp.where(A > 0, A, A.dtype.type(0)), np.where(a > 0, a, a.dtype.type(0)))
    _same(cp.where(C[:64, None], A[None, :64], B[:64, None]), np.where(c[:64, None], a[None, :64], b[:64, None]))
    head = A[:100].reshape(50, 2)
    _same(cp.where(C[:50, None], head, head.dtype.type(0)), np.where(c[:50, None], a[:100].reshape(50, 2), 0.0))
    o = A.copy()
    cp.copyto(o, B, where=C)
    want = a.copy()
    np.copyto(want, b, where=c)
    _same(o, want)
    assert host_calls == []


def test_astype_words(cp, host_calls):
    rng = np.random.default_rng(33)
    g = np.concatenate([_f64(rng, N), rng.standard_normal(N) * 10.0 ** rng.integers(-50, 40, N),
                        [1e-40, 1.4e-45, 7.006e-46, 7.0065e-46, 7.006492321624085e-46, 7.006492321624087e-46,
                         -1e-39, 1.1754942e-38, 1.17549428e-38, 3.4028235e38, 3.40282357e38, 3.4028236e38,
                         3.5e38, 2.0 ** -149 * 1.5, 2.0 ** -149 * 2.5, 2.0 ** -150, 2.0 ** -151]])
    halfway = (rng.standard_normal(4096).astype(np.float32).astype(np.float64)
               + np.ldexp(1.0, -25) * np.where(rng.random(4096) < 0.5, 1, -1)
               * np.abs(rng.standard_normal(4096).astype(np.float32).astype(np.float64)))
    g = np.concatenate([g, halfway])
    ints = np.concatenate([g, rng.standard_normal(N) * 1e12, [2.0 ** 31 - 0.5, 2.0 ** 31, -2.0 ** 31 - 0.5, 2.0 ** 63,
                                                               -2.0 ** 63, 2.0 ** 63 - 1024, -2.0 ** 63 - 2048]])
    G, J = cp.asarray(g), cp.asarray(ints)
    big = np.concatenate([rng.integers(-2 ** 63, 2 ** 63 - 1, N, dtype=np.int64),
                          np.array([2 ** 53 + 1, 2 ** 54 + 2, 2 ** 54 + 6, -(2 ** 53) - 1, 2 ** 63 - 1, -2 ** 63])])
    small = {t: rng.integers(np.iinfo(t).min, np.iinfo(t).max, 1000, dtype=t, endpoint=True)
             for t in (np.int8, np.int16, np.int32, np.uint8, np.uint16, np.uint32)}
    flags = rng.random(1000) < 0.5
    D = {t: cp.asarray(v) for t, v in small.items()}
    BIG, FL = cp.asarray(big), cp.asarray(flags)
    host_calls.clear()
    with np.errstate(all="ignore"):
        _same(G.astype(np.float32), g.astype(np.float32))
        _same(G[::2].astype(np.float32), g[::2].astype(np.float32))
        _same(G.astype(bool), g.astype(bool))
        _same(J.astype(np.int32), ints.astype(np.int32))
        _same(J.astype(np.int64), ints.astype(np.int64))
        _same(G.astype(np.float64), g.astype(np.float64))
        _same(BIG.astype(np.float64), big.astype(np.float64))
        for t, v in small.items():
            _same(D[t].astype(np.float64), v.astype(np.float64))
        _same(FL.astype(np.float64), flags.astype(np.float64))
    assert host_calls == []


SHAPES_AXES = [((5000,), None), ((5000,), 0), ((37, 300), 1), ((37, 300), 0), ((300, 37), None),
               ((3, 20001), 1), ((20001, 3), 0), ((20001, 3), 1), ((4, 5, 6), 1), ((4, 5, 6), (1, 2)),
               ((4, 5, 6), (0, 1)), ((4, 5, 6), 2), ((4, 5, 6), -1), ((7, 1, 9), 0), ((7, 1, 9), 2),
               ((1, 129), 1), ((5, 1), 1), ((1, 1), None), ((6, 1, 300), (1, 2)), ((2, 3, 1, 257), (2, 3)),
               ((9, 1025), 1), ((3, 8, 5), (0, 1)), ((64, 64), (0, 1))]


def _reduce_cases(rng, shape):
    n = int(np.prod(shape))
    yield rng.standard_normal(n).reshape(shape) * np.exp(rng.uniform(-20, 20, n)).reshape(shape)
    yield np.full(shape, -0.0)
    z = rng.choice([0.0, -0.0], n).reshape(shape)
    yield z
    w = _f64(rng, max(n, 128))[:n].reshape(shape).copy()
    # (a signaling NaN, which no arithmetic makes, quiet: NumPy's nanmax of one
    # depends on its reduction order, arm64's fmax making it a quiet NaN)
    w.reshape(-1)[np.isnan(w.reshape(-1))] = np.nan
    yield w
    w2 = rng.standard_normal(n).reshape(shape)
    w2.reshape(-1)[rng.integers(0, n, max(1, n // 50))] = np.nan
    yield w2


def test_reductions_words(cp, host_calls):
    rng = np.random.default_rng(34)
    cases = [(shape, axis, h, cp.asarray(h)) for shape, axis in SHAPES_AXES for h in _reduce_cases(rng, shape)]
    host_calls.clear()
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        for shape, axis, h, d in cases:
            for name in ("sum", "mean", "max", "min", "nanmax", "nanmin", "any", "all"):
                ref = getattr(np, name)
                if name in ("sum", "mean") and np.isnan(h).any():
                    continue
                for keep in (False, True):
                    try:
                        _same(getattr(cp, name)(d, axis=axis, keepdims=keep), ref(h, axis=axis, keepdims=keep))
                    except AssertionError as e:
                        raise AssertionError(f"{name} {shape} axis={axis} keepdims={keep}: {e}") from None
            if np.isnan(h).any():
                continue
            if len(shape) > 1:
                # a strided view keeps the host route: NumPy sums it in its memory order
                n0 = len(host_calls)
                _same(cp.sum(d.T, axis=0), np.sum(d.T.get(), axis=0))
                _same(cp.sum(d.T), np.sum(d.T.get()))
                del host_calls[n0:]
    # (the pairwise plans' int32/int64 index tables upload once per row length)
    words = [c for c in host_calls if c[0] not in ("<i4", "<i8")]
    assert words == [], words[:5]


def test_few_long_columns_stay_on_the_host(cp, monkeypatch, host_calls):
    from woof.backend.facade import _f64sum
    monkeypatch.setattr(_f64sum, "COLUMNS_MIN", 1024)
    rng = np.random.default_rng(37)
    long_few = rng.standard_normal((5000, 16))
    short = rng.standard_normal((40, 16))
    L, S = cp.asarray(long_few), cp.asarray(short)
    host_calls.clear()
    _same(cp.sum(S, axis=0), np.sum(short, axis=0))
    assert [c for c in host_calls if c[0] not in ("<i4", "<i8")] == []
    _same(cp.sum(L, axis=0), np.sum(long_few, axis=0))
    assert [c[0] for c in host_calls if c[0] not in ("<i4", "<i8")] == ["<f8"]


def test_sum_needs_numpys_layout_else_host(cp):
    from woof.backend.facade import _f64sum
    assert _f64sum._layout((4, 5, 6), (0, 2)) is None
    rng = np.random.default_rng(35)
    h = rng.standard_normal((4, 5, 6))
    _same(cp.sum(cp.asarray(h), axis=(0, 2)), np.sum(h, axis=(0, 2)))


ARG_DTYPES = (np.float64, np.float32, np.int64, np.int32, np.int16, np.uint8, np.bool_)


def test_argmax_argmin(cp, host_calls):
    rng = np.random.default_rng(36)
    cases = []
    for t in ARG_DTYPES:
        for shape in ((1000,), (40, 70), (3, 4, 50)):
            n = int(np.prod(shape))
            if t == np.float64:
                hs = [_f64(rng, max(n, 2000))[:n], rng.choice([0.0, -0.0, 1.0, -1.0], n), np.full(n, -0.0)]
                v = rng.standard_normal(n)
                v[rng.integers(0, n, 3)] = np.nan
                hs.append(v)
            elif t == np.float32:
                hs = [rng.standard_normal(n).astype(t), rng.choice([0.0, -0.0, 2.0], n).astype(t),
                      np.where(rng.random(n) < 0.01, np.nan, rng.standard_normal(n)).astype(t)]
            elif t == np.bool_:
                hs = [rng.random(n) < 0.3, np.zeros(n, bool)]
            else:
                hs = [rng.integers(np.iinfo(t).min, np.iinfo(t).max, n, dtype=t, endpoint=True),
                      rng.integers(0, 3, n).astype(t)]
            for h in hs:
                h = h.reshape(shape)
                cases.append((h, cp.asarray(h)))
    host_calls.clear()
    for h, d in cases:
        for axis in [None] + list(range(h.ndim)) + [-1]:
            _same(cp.argmax(d, axis=axis), np.argmax(h, axis=axis))
            _same(cp.argmin(d, axis=axis), np.argmin(h, axis=axis))
        _same(d.argmax(), h.argmax())
    assert host_calls == []


def test_host_route_opt_out(cp, monkeypatch, host_calls):
    from woof.backend.facade import _f64words
    monkeypatch.setenv("WOOF_METAL_F64_HOST", "1")
    a = _f64(np.random.default_rng(37), 256)
    A = cp.asarray(a)
    assert _f64words.where(A > 0, A, 0.0) is None
    assert _f64words.astype(A, np.float32) is None
    assert _f64words.reduce("max", A, None, None, False) is None
    host_calls.clear()
    with np.errstate(all="ignore"):
        _same(cp.where(A > 0, A, 0.0), np.where(a > 0, a, 0.0))
        _same(cp.floor(A), np.floor(a))
        _same(A.astype(np.float32), a.astype(np.float32))
        _same(cp.max(A), np.max(a))
    assert len(host_calls) >= 4
