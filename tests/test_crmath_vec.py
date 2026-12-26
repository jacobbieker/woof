"""woof.core.crmath_vec is crmath's words over arrays, and LambertWRFDA.llxy_array is llxy's.

The fast path is double-double with Ziv's rounding test, so a disagreement
would mean an error bound that does not hold; every comparison is of the
binary64 words, signed zeros included.  The arguments cover llxy's ranges
(``tan`` of half the colatitude, ``pow_`` of the ratio to the cone factor,
sine and cosine of cone times the longitude offset) and the edges the fast
path hands back to crmath.
"""

from __future__ import annotations

import numpy as np
import pytest

from woof.core import crmath
from woof.core import crmath_vec as cv

N = 4000


def _words(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def _same(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert got.shape == want.shape
    bad = np.flatnonzero(_words(got) != _words(want))
    assert bad.size == 0, [(float(got[k]), float(want[k])) for k in bad[:5]]


def test_sin_cos_are_crmaths_words():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.uniform(-3.2, 3.2, N), rng.uniform(-1e-6, 1e-6, 200),
                        [0.0, -0.0, 5e-324, 1e-300, np.pi / 2, -np.pi / 2, 3.0, -3.0, 3.0000000000000004,
                         np.pi, 10.0, -40.0]])
    s, c = cv.sin_cos(x)
    _same(s, [crmath.sin(v) for v in x])
    _same(c, [crmath.cos(v) for v in x])
    assert cv.sin_cos(np.array([-0.0]))[0].view(np.uint64)[0] == np.float64(-0.0).view(np.uint64)


def test_tan_is_crmaths_words():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.uniform(0.0, np.pi / 2, N), rng.uniform(-3.0, 3.0, 500),
                        [0.0, -0.0, 1e-12, np.pi / 2 - 1e-12, np.pi / 4, 1.5707963267948966]])
    _same(cv.tan(x), [crmath.tan(v) for v in x])


@pytest.mark.parametrize("y", [0.7155668463619037, 0.42261826174069944, 1.0, 0.5, 2.0, 0.0, -0.3])
def test_pow_is_crmaths_words(y):
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.uniform(0.05, 20.0, N), np.exp(rng.uniform(-30, 30, 300)),
                        [0.0, 1.0, 2.0, 4.0, 0.25, 5e-324, 1e300]])
    with np.errstate(all="ignore"):
        got = cv.pow_(x, y)
    _same(got, [crmath.pow_(float(v), y) for v in x])


def test_pow_of_a_negative_base_raises_as_crmath_does():
    with pytest.raises(ValueError):
        cv.pow_(np.array([1.0, -2.0]), 0.7)


def _projections():
    from woof.da.var.obs_wrfda import LambertWRFDA

    south = LambertWRFDA(cen_lat=-30.5, cen_lon=21.0, stand_lon=21.0, truelat1=-25.0, truelat2=-35.0,
                         moad_cen_lat=-30.5, dx=9000.0, ide=97, jde=97)
    north = LambertWRFDA(cen_lat=40.0, cen_lon=-98.0, stand_lon=-98.0, truelat1=30.0, truelat2=60.0,
                         moad_cen_lat=40.0, dx=30000.0, ide=73, jde=60)
    rng = np.random.default_rng(4)
    yield south, rng.uniform(-60, 0, N), rng.uniform(-30, 75, N)
    yield north, rng.uniform(0, 80, N), np.concatenate([rng.uniform(-200, 100, N - 2), [82.0, -278.0]])


def test_llxy_array_is_llxys_words():
    for proj, lat, lon in _projections():
        x, y = proj.llxy_array(lat, lon)
        want = [proj.llxy(float(a), float(o)) for a, o in zip(lat, lon)]
        _same(x, [w[0] for w in want])
        _same(y, [w[1] for w in want])


def test_ffdduv_array_is_ffdduvs_words():
    rng = np.random.default_rng(7)
    for proj, _lat, lon in _projections():
        # wind directions in whole degrees and in tenths (repeats), speeds, and 0/360
        dirn = np.concatenate([rng.integers(0, 361, N // 2).astype(float), rng.uniform(0, 360, N // 2).round(1)])
        dirn[:3] = (0.0, 360.0, 180.0)
        speed = rng.uniform(0.0, 40.0, N).round(1)
        u, v = proj.ffdduv_array(speed, dirn, lon)
        want = [proj.ffdduv(float(s), float(d), float(o)) for s, d, o in zip(speed, dirn, lon)]
        _same(u, [w[0] for w in want])
        _same(v, [w[1] for w in want])


def test_the_readers_memo_is_the_librarys_words():
    from woof.da.var.obs_wrfda import _Memo, _libm

    lib = _libm("correctly-rounded")
    memo = _Memo(lib)
    for x in (0.3, -0.0, 0.0, 1.7, 0.3, 273.15 - 300.0):
        for name in ("sin", "cos", "exp", "tan"):
            assert np.float64(getattr(memo, name)(x)).view(np.uint64) == np.float64(getattr(lib, name)(x)).view(np.uint64)
        assert memo.sin_cos(x) == (lib.sin(x), lib.cos(x))
    assert memo.pow_(2.5, 0.7) == lib.pow_(2.5, 0.7) and memo.pow_(2.5, -0.7) == lib.pow_(2.5, -0.7)


def test_locate_is_the_per_point_llxy():
    from woof.da.var.radiance import locate

    for proj, lat, lon in _projections():
        got = locate(proj, lat, lon)
        xs, ys = np.full(lat.size, np.nan), np.full(lat.size, np.nan)
        for k in range(lat.size):
            xs[k], ys[k] = proj.llxy(float(lat[k]), float(lon[k]))
        inside = np.isfinite(xs) & (xs >= 1.0) & (xs < proj.ide) & (ys >= 1.0) & (ys < proj.jde)
        assert inside.any()
        np.testing.assert_array_equal(got["inside"], inside)
        _same(got["x"][inside], xs[inside])
        _same(got["y"][inside], ys[inside])


def test_exact_and_tie_cases_and_the_chunked_path(monkeypatch):
    x = np.array([2.0 ** 27 - 1.0, 3.0, 4.0, 0.25, 2.0 ** 500, 2.0 ** -500, 2.0 ** 501, 9.0, 1.0 + 2.0 ** -52])
    for y in (2.0, 0.5, 3.0, -1.5, 1.0 / 3.0):
        _same(cv.pow_(x, y), [crmath.pow_(float(v), y) for v in x])
    monkeypatch.setattr(cv, "_CHUNK", 257)
    rng = np.random.default_rng(5)
    a = rng.uniform(-3.0, 3.0, 2000)
    s, c = cv.sin_cos(a)
    _same(s, [crmath.sin(v) for v in a])
    _same(c, [crmath.cos(v) for v in a])
    _same(cv.tan(np.abs(a) / 2), [crmath.tan(v) for v in np.abs(a) / 2])
    _same(cv.pow_(np.abs(a) + 0.1, 0.7), [crmath.pow_(float(v) + 0.0, 0.7) for v in np.abs(a) + 0.1])


def test_the_fast_path_settles_almost_every_element(monkeypatch):
    calls = []
    for name in ("sin", "cos", "tan", "pow_"):
        real = getattr(crmath, name)
        monkeypatch.setattr(cv.crmath, name, lambda *a, _r=real: calls.append(1) or _r(*a))
    rng = np.random.default_rng(6)
    n = 20000
    cv.sin_cos(rng.uniform(-2.5, 2.5, n))
    cv.tan(rng.uniform(0.1, 1.4, n))
    cv.pow_(rng.uniform(0.3, 3.0, n), 0.7155668463619037)
    assert len(calls) <= 4 * n // 1000, len(calls)
