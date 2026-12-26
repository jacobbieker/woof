"""Binary64 ``sum`` through the Metal facade runs on the GPU, word for word NumPy's.

A whole-array sum of a C-contiguous binary64 array (``cp.sum``, ``.sum()``,
``cp.vdot``) used to copy the array to the host for NumPy's pairwise sum.
woof.backend.facade._f64sum lays NumPy's pairwise tree out once per length
and runs it on the GPU in soft binary64, so every word must be NumPy's (a NaN
only has to be a NaN): random magnitudes over 600 binades, cancelling sums,
signed zeros, infinities, NaNs, subnormals, lengths on and off the tree's
8- and 128-element boundaries, shapes, ``keepdims``, ``axis`` naming every
axis, ``out=``, under fast and exact numerics.  The plan itself is checked
against ``np.sum`` with no GPU.  Axis sums, strided views and short arrays
do not take this whole-array route (tests/test_metal_facade_f64_words.py
grades their GPU route, ``_f64sum.axis_sum``), nor does anything under
``WOOF_METAL_F64_HOST=1``.
"""

import importlib.util

import numpy as np
import pytest

from woof.backend.facade._f64sum import MIN_DEVICE, _plan

needs_mlx = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx (Apple silicon)")


def _host_run(a):
    """The plan executed on the host, one addition at a time, as the kernels do."""
    lo, ln, join, bounds, nodes, root = _plan(a.size)
    s = np.zeros(nodes)
    for t in range(lo.size):
        p, n = a[lo[t]:lo[t] + ln[t]], int(ln[t])
        if n < 8:
            res = np.float64(0.0)
            for x in p:
                res = res + x
        else:
            r, i = list(p[:8]), 8
            while i < n - n % 8:
                for k in range(8):
                    r[k] = r[k] + p[i + k]
                i += 8
            res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
            for x in p[i:]:
                res = res + x
        s[t] = np.float64(0.0) + res if t == root else res
    rows = join.reshape(-1, 3)
    for first, end in bounds:
        for d, left, right in rows[first:end]:
            v = s[left] + s[right]
            s[d] = np.float64(0.0) + v if d == root else v
    return s[root]


def _wide(rng, n):
    return rng.standard_normal(n) * np.exp(rng.uniform(-300, 300, n))


def test_plan_is_numpys_pairwise_order():
    rng = np.random.default_rng(21)
    for n in list(range(0, 300)) + [1000, 4096, 8191, 8193, 50001, 131079]:
        a = rng.standard_normal(n) * np.exp(rng.uniform(-30, 30, n))
        assert _host_run(a).view(np.uint64) == np.sum(a).view(np.uint64), n
    assert _host_run(np.full(40, -0.0)).view(np.uint64) == np.sum(np.full(40, -0.0)).view(np.uint64)


@pytest.fixture(params=["0", "1"], ids=["fast", "exact"])
def cp(request, monkeypatch):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    monkeypatch.setenv("GPUWM_WRF_EXACT", request.param)
    monkeypatch.delenv("WOOF_METAL_F64_HOST", raising=False)
    import cupy
    return cupy


def _same(dev, host):
    got = dev.get()
    host = np.asarray(host)
    assert got.dtype == host.dtype and got.shape == host.shape
    if np.isnan(host).any() or np.isnan(got).any():
        assert np.isnan(got).all() and np.isnan(host).all()
        return
    assert (got.view(np.uint64) == host.view(np.uint64)).all()


def _counted(monkeypatch):
    from woof.backend.facade import _f64sum
    calls = []
    real = _f64sum.device_sum
    monkeypatch.setattr(_f64sum, "device_sum", lambda a: calls.append(a.size) or real(a))
    return calls


@needs_mlx
def test_device_sum_is_numpys_words(cp, monkeypatch):
    calls = _counted(monkeypatch)
    rng = np.random.default_rng(22)
    for n in (MIN_DEVICE, MIN_DEVICE + 1, MIN_DEVICE + 7, 100003, 1 << 20, 3 * 1000 * 1000 + 5):
        a = _wide(rng, n)
        _same(cp.sum(cp.asarray(a)), np.sum(a))
        c = rng.standard_normal(n)
        c = np.concatenate([c, -c[::-1]])[:n] * 1e10 + rng.standard_normal(n)
        _same(cp.asarray(c).sum(), c.sum())
    assert len(calls) == 12


def _block_order(a, grid=512, tpb=256):
    """The default route's order (_f64sum._block_sum), on the host."""
    def one(v, g):
        width = g * tpb
        rows = -(-v.size // width)
        m = np.zeros(rows * width)
        m[:v.size] = v                       # (a +0.0 leaves a running sum from 0.0 unchanged)
        acc = np.zeros(width)
        for r in m.reshape(rows, width):
            acc = acc + r
        sh = acc.reshape(g, tpb)
        h = tpb // 2
        while h:
            sh[:, :h] = sh[:, :h] + sh[:, h:2 * h]
            h //= 2
        return sh[:, 0].copy()
    return one(one(np.asarray(a, np.float64), grid), 1)[0]


def test_block_order_emulation_is_a_sum():
    a = np.random.default_rng(3).standard_normal(70001)
    assert abs(_block_order(a) - np.sum(a)) < 1e-9


@needs_mlx
def test_default_is_the_block_sum_and_the_switch_numpys(cp, monkeypatch):
    # The fastest route is the default (user decision 2026-12-13); exact mode and WOOF_DETERMINISTIC=1 give
    # NumPy's words.  The battery sets the switch, so clear it and the strict numerics names here.
    for name in ("WOOF_DETERMINISTIC", "GPUWM_NUMERICS", "WOOF_HEX_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    import os
    exact = os.environ["GPUWM_WRF_EXACT"] == "1"
    rng = np.random.default_rng(23)
    for n in (MIN_DEVICE, 100003, 3 * 1000 * 1000 + 5):
        a = _wide(rng, n)
        d = cp.asarray(a)
        want = np.sum(a) if exact else _block_order(a)
        assert cp.sum(d).get().view(np.uint64) == np.float64(want).view(np.uint64), n
        assert cp.sum(d).get().view(np.uint64) == cp.sum(d).get().view(np.uint64)
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    _same(cp.sum(cp.asarray(a)), np.sum(a))


@needs_mlx
def test_special_values_shapes_and_arguments(cp, monkeypatch):
    calls = _counted(monkeypatch)
    rng = np.random.default_rng(23)
    n = 6 * MIN_DEVICE + 13
    a = _wide(rng, n)
    sub = rng.integers(1, 2 ** 52, 4096, dtype=np.uint64).view(np.float64)
    for case in (np.full(n, -0.0), np.concatenate([np.full(n - 4096, -0.0), -sub]),
                 np.resize(np.concatenate([sub, -sub[::3]]), n)):
        _same(cp.sum(cp.asarray(case)), np.sum(case))
    for v in (np.inf, -np.inf, np.nan):
        b = a.copy()
        b[n // 3] = v
        _same(cp.sum(cp.asarray(b)), np.sum(b))
    b = a.copy()
    b[5], b[n - 9] = np.inf, -np.inf
    _same(cp.sum(cp.asarray(b)), np.sum(b))
    m = a[:59 * 1601].reshape(59, 1601)
    M = cp.asarray(m)
    _same(cp.sum(M), np.sum(m))
    _same(cp.sum(M, axis=(0, 1)), np.sum(m, axis=(0, 1)))
    _same(cp.sum(M, keepdims=True), np.sum(m, keepdims=True))
    _same(cp.sum(M, dtype=np.float64), np.sum(m, dtype=np.float64))
    out = cp.zeros((), np.float64)
    cp.sum(M, out=out)
    _same(out, np.sum(m))
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    _same(cp.vdot(cp.asarray(x), cp.asarray(y)), np.sum(x * y))
    f, g = rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32)
    _same(cp.sum(cp.asarray(f).astype(cp.float64) * cp.asarray(g).astype(cp.float64)),
          np.sum(f.astype(np.float64) * g.astype(np.float64)))
    device = len(calls)
    assert device == 14
    # not the whole-array route: an axis sum, a strided view, a short array
    _same(cp.sum(M, axis=1), np.sum(m, axis=1))
    _same(cp.sum(M.T), np.sum(m.T))
    _same(cp.sum(cp.asarray(a)[::2]), np.sum(a[::2]))
    _same(cp.sum(cp.asarray(a[:MIN_DEVICE - 1])), np.sum(a[:MIN_DEVICE - 1]))
    assert len(calls) == device
    for bad in (2, (0, 0), (0, 1, 1)):
        with pytest.raises(Exception):
            cp.sum(M, axis=bad)
    assert len(calls) == device


@needs_mlx
def test_host_route_opt_out(cp, monkeypatch):
    calls = _counted(monkeypatch)
    monkeypatch.setenv("WOOF_METAL_F64_HOST", "1")
    a = _wide(np.random.default_rng(24), 2 * MIN_DEVICE)
    _same(cp.sum(cp.asarray(a)), np.sum(a))
    assert not calls


@needs_mlx
def test_square_by_power_runs_on_the_device(cp, monkeypatch):
    """``x ** 2`` (NumPy: ``square``) on binary64 is the GPU square, so
    ``cp.sum(x.astype(cp.float64) ** 2)`` never leaves the device."""
    from woof.backend.facade import _ops
    rng = np.random.default_rng(25)
    a = _wide(rng, 2 * MIN_DEVICE)
    f = rng.standard_normal(2 * MIN_DEVICE).astype(np.float32)
    host_power = []
    real = _ops.UFUNCS["power"]
    monkeypatch.setitem(_ops.UFUNCS, "power", lambda *x, **k: host_power.append(1) or real(*x, **k))
    with np.errstate(all="ignore"):
        _same(cp.asarray(a) ** 2, a ** 2)
        _same(cp.asarray(a) ** 2.0, a ** 2.0)
        _same(cp.sum(cp.asarray(f).astype(cp.float64) ** 2), np.sum(f.astype(np.float64) ** 2))
        assert not host_power
        _same(cp.asarray(a[:64]) ** 3, a[:64] ** 3)
    assert host_power


@needs_mlx
def test_norm_on_the_device_by_default_numpys_under_the_switch(cp, monkeypatch):
    import os
    for name in ("WOOF_DETERMINISTIC", "GPUWM_NUMERICS", "WOOF_HEX_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    exact = os.environ["GPUWM_WRF_EXACT"] == "1"
    rng = np.random.default_rng(24)
    a = rng.standard_normal(3 * MIN_DEVICE + 5)
    d = cp.asarray(a)
    got = cp.linalg.norm(d)
    if exact:
        assert got.get().view(np.uint64) == np.linalg.norm(a).view(np.uint64)
    else:
        assert got.get().view(np.uint64) == cp.sqrt(cp.sum(d * d)).get().view(np.uint64)
        np.testing.assert_allclose(got.get(), np.linalg.norm(a), rtol=1e-13)
    assert cp.linalg.norm(d, keepdims=True).shape == (1,)
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    assert cp.linalg.norm(d).get().view(np.uint64) == np.linalg.norm(a).view(np.uint64)
    monkeypatch.delenv("WOOF_DETERMINISTIC")
    tiny = a * 1e-160                                   # squares underflow: NumPy's scaled dnrm2
    assert cp.linalg.norm(cp.asarray(tiny)).get().view(np.uint64) == np.linalg.norm(tiny).view(np.uint64)
    big = a * 1e200                                     # squares overflow
    assert cp.linalg.norm(cp.asarray(big)).get().view(np.uint64) == np.linalg.norm(big).view(np.uint64)
