"""Index glue through the Metal facade runs on the GPU, word for word NumPy's.

woof.backend.facade._indexglue: ``nonzero``/``where(cond)``/``flatnonzero``
and boolean-mask indexing, ``take``, binary64 ``add.at``/``cupyx.scatter_add``
(a repeated index adds in NumPy's order), ``cumsum`` of integers and of
binary64 lines, ``searchsorted``, stable ``argsort`` and integer ``sort``.
They used to run NumPy on the host copy; the results must be NumPy's words
(a NaN only has to be a NaN), with no upload of host words
(``_ops.from_host`` is counted).
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")


@pytest.fixture(params=["0", "1"], ids=["fast", "exact"])
def cp(request, monkeypatch):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    monkeypatch.setenv("GPUWM_WRF_EXACT", request.param)
    monkeypatch.delenv("WOOF_METAL_F64_HOST", raising=False)
    # every shape on the GPU (the words are what is graded; the serial-length
    # host choice is graded on its own)
    from woof.backend.facade import _indexglue
    monkeypatch.setattr(_indexglue, "CUMSUM_MIN_LINES", 0)
    import cupy
    return cupy


@pytest.fixture
def host_calls(monkeypatch):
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
    assert (gn == hn).all()
    bad = np.flatnonzero(got.view(u)[~hn] != host.view(u)[~hn])
    assert bad.size == 0, (bad[:5], got[~hn][bad[:5]], host[~hn][bad[:5]])


def _floats(rng, n, dtype=np.float64):
    v = rng.standard_normal(n) * 10.0 ** rng.integers(-3, 3, n)
    v[rng.integers(0, n, n // 10)] = 0.0
    v[rng.integers(0, n, n // 10)] = -0.0
    v[rng.integers(0, n, 3)] = np.nan
    if dtype == np.float32:
        v = v.astype(np.float32)
        v[:4] = np.array([1e-40, -1e-41, 0.0, -0.0], np.float32)
    else:
        v[:4] = [5e-324, -5e-324, np.inf, -np.inf]
    return v


def test_nonzero_and_masks(cp, host_calls):
    rng = np.random.default_rng(41)
    cases = [_floats(rng, 5000), _floats(rng, 5000, np.float32), rng.random(5000) < 0.2,
             rng.integers(-2, 3, 5000).astype(np.int32), np.zeros(100), np.ones(7, bool)]
    cases += [c.reshape(50, 100) for c in cases[:4]] + [cases[0].reshape(10, 20, 25)]
    dev = [cp.asarray(c) for c in cases]
    vals = rng.standard_normal(5000)
    V = cp.asarray(vals)
    host_calls.clear()
    for h, d in zip(cases, dev):
        for got, want in zip(cp.nonzero(d), np.nonzero(h)):
            _same(got, want)
        for got, want in zip(cp.where(d), np.where(h)):
            _same(got, want)
        _same(cp.flatnonzero(d), np.flatnonzero(h))
        for got, want in zip(d.nonzero(), h.nonzero()):
            _same(got, want)
        if h.dtype == bool and h.shape == (5000,):
            _same(V[d], vals[h])
        if h.dtype == bool and h.ndim == 2:
            _same(V.reshape(50, 100)[d], vals.reshape(50, 100)[h])
    assert host_calls == []


def test_take(cp, host_calls):
    rng = np.random.default_rng(42)
    a = _floats(rng, 6000).reshape(20, 30, 10)
    i = rng.integers(-30, 30, (7, 5))
    A, I = cp.asarray(a), cp.asarray(i)
    I32 = cp.asarray(i.astype(np.int32))
    f = rng.standard_normal(500).astype(np.float32)
    F = cp.asarray(f)
    host_calls.clear()
    for axis in (None, 0, 1, 2, -1):
        n = a.size if axis is None else a.shape[axis]
        j = i % (2 * n) - n
        J = cp.asarray(j)
        _same(cp.take(A, J, axis=axis), np.take(a, j, axis=axis))
        _same(A.take(J, axis=axis), a.take(j, axis=axis))
    _same(cp.take(A, I32, axis=1), np.take(a, i.astype(np.int32), axis=1))
    _same(cp.take(F, cp.asarray(np.arange(499, -1, -3))), np.take(f, np.arange(499, -1, -3)))
    _same(cp.take(A, 3, axis=2), np.take(a, 3, axis=2))
    assert [c for c in host_calls if c[0] not in ("<i8", "<i4") or not c[2]] == []


def test_f64_add_at_order(cp, host_calls):
    import cupyx
    rng = np.random.default_rng(43)
    for shape, lead, idx_shape in (((50,), 0, (4000,)), ((6, 40), 1, (300,)), ((3, 4, 25, 2), 2, (10, 9)),
                                   ((30, 5), 0, (200,))):
        a = rng.standard_normal(shape) * 1e10
        n = shape[lead]
        idx = rng.integers(-n, n, idx_shape)
        ushape = shape[:lead] + idx_shape + shape[lead + 1:]
        b = rng.standard_normal(ushape) * 10.0 ** rng.integers(-8, 8, ushape)
        A, IDX, B = cp.asarray(a), cp.asarray(idx), cp.asarray(b)
        host_calls.clear()
        key = (slice(None),) * lead + (IDX,)
        cupyx.scatter_add(A, key, B)
        want = a.copy()
        np.add.at(want, (slice(None),) * lead + (idx,), b)
        _same(A, want)
        assert [c for c in host_calls if c[0] not in ("<i8", "<i4") or not c[2]] == []
    a = rng.standard_normal(64)
    A = cp.asarray(a)
    idx = rng.integers(0, 64, 1000)
    cp.add.at(A, cp.asarray(idx), 0.1)
    np.add.at(a, idx, 0.1)
    _same(A, a)


def test_cumsum(cp, host_calls):
    rng = np.random.default_rng(44)
    ints = {t: rng.integers(-100, 100, (40, 30)).astype(t) for t in (np.int32, np.int64, np.int8)}
    ints[np.uint16] = rng.integers(0, 1000, (40, 30)).astype(np.uint16)
    flags = rng.random((40, 30)) < 0.5
    f = rng.standard_normal((40, 30, 7)) * 10.0 ** rng.integers(-5, 5, (40, 30, 7))
    f[0, 0, 0] = -0.0
    f[:, 3, :] = -0.0
    D = {t: cp.asarray(v) for t, v in ints.items()}
    FL, F = cp.asarray(flags), cp.asarray(f)
    short = rng.standard_normal(3000)
    S = cp.asarray(short)
    host_calls.clear()
    for t, v in ints.items():
        for axis in (None, 0, 1):
            _same(cp.cumsum(D[t], axis=axis), np.cumsum(v, axis=axis))
        _same(cp.cumsum(D[t], dtype=np.int32), np.cumsum(v, dtype=np.int32))
    _same(cp.cumsum(FL), np.cumsum(flags))
    _same(cp.cumsum(FL, axis=1, dtype=cp.int32), np.cumsum(flags, axis=1, dtype=np.int32))
    for axis in (0, 1, 2, -1):
        _same(cp.cumsum(F, axis=axis), np.cumsum(f, axis=axis))
        _same(F.cumsum(axis=axis), f.cumsum(axis=axis))
    _same(cp.cumsum(F), np.cumsum(f))
    _same(cp.cumsum(S), np.cumsum(short))
    _same(cp.cumsum(F[:, ::2, 1:], axis=0), np.cumsum(f[:, ::2, 1:], axis=0))
    assert host_calls == []


def test_searchsorted(cp, host_calls):
    rng = np.random.default_rng(45)
    for dtype in (np.float64, np.float32, np.int64, np.int32):
        if dtype in (np.float64, np.float32):
            a = np.sort(_floats(rng, 3000, dtype))
            q = np.concatenate([_floats(rng, 2000, dtype), a[::7]])
        else:
            a = np.sort(rng.integers(-1000, 1000, 3000)).astype(dtype)
            q = rng.integers(-1100, 1100, 2000).astype(dtype)
        q = q[:q.size // 2 * 2]
        A, Q = cp.asarray(a), cp.asarray(q)
        host_calls.clear()
        for side in ("left", "right"):
            _same(cp.searchsorted(A, Q, side=side), np.searchsorted(a, q, side=side))
            _same(cp.searchsorted(A, Q.reshape(-1, 2)[:, 0], side=side), np.searchsorted(a, q.reshape(-1, 2)[:, 0], side=side))
        assert [c for c in host_calls if c[0] not in ("<i8", "<i4") or not c[2]] == []
    a = np.sort(rng.standard_normal(100))
    A = cp.asarray(a)
    _same(cp.searchsorted(A, cp.asarray(np.float32(0.5)).astype(np.float32)), np.searchsorted(a, np.float32(0.5)))
    _same(cp.searchsorted(A, 0.25, side="right"), np.searchsorted(a, 0.25, side="right"))


def test_stable_argsort_and_integer_sort(cp, host_calls):
    rng = np.random.default_rng(46)
    cases = [_floats(rng, 4000), _floats(rng, 4000, np.float32), rng.integers(0, 5, 4000),
             rng.integers(-2 ** 62, 2 ** 62, 4000), rng.integers(-3, 3, 4000).astype(np.int32),
             rng.random(4000) < 0.5, rng.integers(0, 4, (40, 100)).astype(np.int16),
             _floats(rng, 4000).reshape(40, 100), np.round(_floats(rng, 4000)).reshape(8, 50, 10)]
    dev = [cp.asarray(c) for c in cases]
    host_calls.clear()
    for h, d in zip(cases, dev):
        for axis in [None, -1] + list(range(h.ndim)):
            for kind in ("stable", "mergesort"):
                _same(cp.argsort(d, axis=axis, kind=kind), np.argsort(h, axis=axis, kind=kind))
        if h.dtype.kind in "biu":
            for axis in [None, -1] + list(range(h.ndim)):
                _same(cp.sort(d, axis=axis), np.sort(h, axis=axis))
    assert host_calls == []


def test_few_long_binary64_lines_stay_on_the_host(cp, monkeypatch, host_calls):
    from woof.backend.facade import _indexglue
    monkeypatch.setattr(_indexglue, "CUMSUM_MIN_LINES", 256)
    rng = np.random.default_rng(47)
    long_few = rng.standard_normal((5000, 8))
    short_many = rng.standard_normal((60, 300))
    L, S = cp.asarray(long_few), cp.asarray(short_many)
    host_calls.clear()
    _same(cp.cumsum(S, axis=0), np.cumsum(short_many, axis=0))
    assert host_calls == []
    _same(cp.cumsum(L, axis=0), np.cumsum(long_few, axis=0))
    assert [c[0] for c in host_calls] == ["<f8"]


def test_what_the_host_refuses_is_still_refused(cp):
    """Out-of-range indices, float16 keys and empty or unreduced inputs keep
    the host route's answer (its error, or NumPy's result)."""
    import cupyx
    a = cp.zeros((2, 3))
    with pytest.raises(IndexError):
        cupyx.scatter_add(a, (slice(None), cp.asarray([3])), cp.ones((2, 1)))
    with pytest.raises(IndexError):
        cp.add.at(cp.zeros(4), cp.asarray([0, -5]), 1.0)
    with pytest.raises(IndexError):
        cp.take(cp.arange(3.0), cp.asarray([5]))
    _same(cp.take(cp.arange(3.0), cp.asarray([5, -4]), mode="wrap"), np.take(np.arange(3.0), [5, -4], mode="wrap"))
    h = np.array([3.0, 1.0, 1.0, 2.0], np.float16)
    _same(cp.argsort(cp.asarray(h), kind="stable"), np.argsort(h, kind="stable"))
    _same(cp.searchsorted(cp.asarray(np.sort(h)), cp.asarray(h)), np.searchsorted(np.sort(h), h))
    _same(cp.searchsorted(cp.asarray(np.zeros(0)), cp.asarray([1.0, -2.0])), np.searchsorted(np.zeros(0), [1.0, -2.0]))
    d = np.array([[1.5, -0.0], [np.nan, 2.0]])
    for name in ("max", "min", "any", "all", "sum"):
        _same(getattr(cp, name)(cp.asarray(d), axis=()), getattr(np, name)(d, axis=()))
        _same(getattr(cp, name)(cp.asarray(np.float64(-0.0))), getattr(np, name)(np.float64(-0.0)))
    _same(cp.flatnonzero(cp.asarray(np.float64(2.0))), np.flatnonzero(np.float64(2.0)))
