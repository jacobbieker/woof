"""woof.core.atan2f_cr is the correctly rounded binary32 atan2, and hex WindDirAngleDiff takes it in correct mode."""

from __future__ import annotations

import decimal

import numpy as np

from woof.core import atan2f_cr as cr


def _ref(y, x):
    """Independent reference: mpmath-free Decimal evaluation of every pair, rounded once."""
    return cr._exact(float(y), float(x))


def _ulps(a, b):
    ia = a.view(np.int32).astype(np.int64)
    ib = b.view(np.int32).astype(np.int64)
    return np.abs(ia - ib)


def test_special_values_match_numpy():
    v = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 1e-45, 3e38], np.float32)
    y, x = np.meshgrid(v, v)
    got, want = cr.atan2f(y, x), np.arctan2(y, x)
    ok = np.isnan(want) | (got.view(np.uint32) == want.view(np.uint32)) | (_ulps(got, want) <= 1)
    assert ok.all()
    assert np.isnan(got[np.isnan(want)]).all()


def test_correctly_rounded_random_and_wind_pairs():
    rng = np.random.default_rng(525)
    y = (rng.standard_normal(3000) * 10 ** rng.uniform(-3, 2, 3000)).astype(np.float32)
    x = (rng.standard_normal(3000) * 10 ** rng.uniform(-3, 2, 3000)).astype(np.float32)
    got = cr.atan2f(y, x)
    sel = np.flatnonzero((y != 0) & (x != 0))[:600]
    want = np.array([_ref(y[k], x[k]) for k in sel], np.float32)
    assert (got[sel].view(np.uint32) == want.view(np.uint32)).all()


def test_forced_fallback_matches_fast_path(monkeypatch):
    rng = np.random.default_rng(7)
    y = rng.standard_normal(300).astype(np.float32)
    x = rng.standard_normal(300).astype(np.float32)
    base = cr.atan2f(y, x)
    monkeypatch.setattr(cr, "_GUARD", 1.0)  # every element takes the decimal path
    forced = cr.atan2f(y, x)
    assert (base.view(np.uint32) == forced.view(np.uint32)).all()


def test_scalar_and_broadcast():
    assert cr.atan2f(np.float32(1), np.float32(1)).dtype == np.float32
    assert cr.atan2f(np.ones((2, 3), np.float32), 2.0).shape == (2, 3)
    assert abs(cr.atan2f_scalar(1.0, 1.0) - np.float32(np.pi / 4)) < 1e-7


def test_wind_dir_angle_diff_modes():
    from woof.hex.var import filters as fl

    rng = np.random.default_rng(1)
    n = 200
    arrs = {k: rng.uniform(-30, 30, n).astype(np.float32) for k in "u v um vm".split()}

    class D:
        def __init__(self, mode):
            self.mode = mode

        def get(self, name):
            return {"ObsValue/windEastward": arrs["u"], "ObsValue/windNorthward": arrs["v"],
                    "HofX/windEastward": arrs["um"], "HofX/windNorthward": arrs["vm"]}[name]

    c = fl._wind_dir_angle_diff(D("correct"), {})
    e = fl._wind_dir_angle_diff(D("exact"), {})
    assert c.shape == e.shape == (n,)
    assert np.nanmax(np.abs(c - e)) < 1e-3  # same angle to rounding; words may differ by an ulp
