"""The radiance term's device route (woof/da/var/radiance_device.py) against its host route.

With ``WOOF_DETERMINISTIC=1`` (the battery's) the TL and AD are the host's words on CUDA and Metal: the
same binary64 operations without contraction, and the AD's scatter summed in the host's ``np.add.at``
order.  By default CUDA's scatter is atomic: the TL is still the host's words, the AD agrees to round-off.
Several batches, repeated targets, the surface-pressure term and 4D-Var slots are covered.
"""

from __future__ import annotations

import numpy as np
import pytest

from woof.da.var import radiance as rad

from test_var_radiance import _batch


def _cp_or_skip():
    from woof import backend
    if backend.active() not in ("cuda", "mlx", "host"):
        pytest.skip("needs a woof backend")
    import cupy
    return cupy


def _term(rng, nx=12, ny=10, nz=9, slots=False):
    bs = [_batch(rng, nx, ny, nz, n=400, nchan=4), _batch(rng, nx, ny, nz, n=150, nchan=3, sensor="ahi_himawari9")]
    bs[1].kps = rng.uniform(-0.05, 0.05, (150, 3))
    if slots:
        bs[1].slot = 1
    return rad.RadianceTerm(bs, (nx, ny, nz))


def _x(rng, nx=12, ny=10, nz=9):
    return {"t": rng.standard_normal((nx, ny, nz)), "q": rng.standard_normal((nx, ny, nz)) * 1e-3,
            "psfc": rng.standard_normal((nx, ny)) * 100.0}


def _words(a):
    a = np.asarray(a.get() if hasattr(a, "get") and not isinstance(a, np.ndarray) else a, dtype=np.float64)
    return a.view(np.uint64)


def test_device_route_is_the_host_words_under_the_switch(monkeypatch):
    cp = _cp_or_skip()
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    rng = np.random.default_rng(31)
    term = _term(rng)
    x = _x(rng)
    y = rng.standard_normal(term.m)
    host_tl, host_ad = term.tl(x), term.ad(y)
    dev_tl = term.tl({k: cp.asarray(v) for k, v in x.items()})
    assert not isinstance(dev_tl, np.ndarray)
    assert np.array_equal(_words(dev_tl), _words(host_tl))
    for _ in range(2):
        dev_ad = term.ad(cp.asarray(y))
        for k in ("t", "q", "psfc"):
            assert np.array_equal(_words(dev_ad[k]), _words(host_ad[k])), k


def test_device_slots_are_the_host_words_under_the_switch(monkeypatch):
    cp = _cp_or_skip()
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    rng = np.random.default_rng(32)
    term = _term(rng, slots=True)
    xs = [_x(rng), _x(rng)]
    y = rng.standard_normal(term.m)
    assert np.array_equal(_words(term.tl_slots([{k: cp.asarray(v) for k, v in x.items()} for x in xs])),
                          _words(term.tl_slots(xs)))
    host, _ = term.ad_slots(y, 2)
    dev, _ = term.ad_slots(cp.asarray(y), 2)
    for h, d in zip(host, dev):
        for k in h:
            assert np.array_equal(_words(d[k]), _words(h[k])), k


def test_default_route_agrees_to_round_off(monkeypatch):
    cp = _cp_or_skip()
    for name in ("WOOF_DETERMINISTIC", "GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "WOOF_HEX_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    rng = np.random.default_rng(33)
    term = _term(rng)
    x = _x(rng)
    y = rng.standard_normal(term.m)
    assert np.array_equal(_words(term.tl({k: cp.asarray(v) for k, v in x.items()})), _words(term.tl(x)))
    host_ad, dev_ad = term.ad(y), term.ad(cp.asarray(y))
    for k in ("t", "q", "psfc"):
        np.testing.assert_allclose(dev_ad[k].get(), host_ad[k], rtol=1e-12, atol=1e-12 * np.abs(host_ad[k]).max())
