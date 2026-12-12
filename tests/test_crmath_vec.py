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
