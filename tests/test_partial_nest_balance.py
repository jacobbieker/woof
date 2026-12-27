"""The water a two-way partial-depth band and its parent move through the interface (balance_water).

woof/core/partial_nest_balance.py: the parent's own face flux is the one its transport used,
the parent's first level above the interface is given the band's in its place, and what a cell
cannot pay is owed to later steps.  Restart: tests/test_partial_nest_restart.py's balance cases.
"""

from dataclasses import replace

import numpy as np
import pytest
from conftest import requires_gpu
from test_partial_nest_fall import _host
from test_partial_nest_restart import _map_factor
from test_partial_nest_run import _skip_strict


def _band(feedback=1, balance=True, **kw):
    from woof.verify.partial_nest_envelope import build_chain
    return build_chain("moist_bubble", band_overrides=dict(feedback=feedback, balance_water=balance), **kw)[0][0]


def _cloud(nest):
    """Water in the middle of the footprint alone, through the interface: none reaches the band's sides."""
    p, c, r = nest.parent, nest.child, int(nest.band.parent_grid_ratio)
    j0, i0 = int(nest.band.j_parent_start) - 1, int(nest.band.i_parent_start) - 1
    ny, nx = c.mup.shape[0] // r, c.mup.shape[1] // r
    for name in nest.species:
        getattr(p, name)[...] = 0.0
        getattr(c, name)[...] = 0.0
    box = (slice(j0 + ny // 2 - 1, j0 + ny // 2 + 1), slice(i0 + nx // 3, i0 + nx - nx // 3))
    fine = tuple(slice((s.start - o) * r, (s.stop - o) * r) for s, o in zip(box, (j0, i0)))
    p.qv[(slice(nest.k - 3, nest.k + 3),) + box] = 1e-3
    c.qv[(slice(nest.k - 3, nest.k),) + fine] = 1e-3
    return box


def _water(nest):
    """Pa kg/kg on the parent's plane: its levels above the interface and the band's own.  (Not its
    levels below: the feedback copies mixing ratios, and the two grids' masses differ.)"""
    total = 0.0
    for state, levels, cells in ((nest.parent, slice(nest.k, None), 1),
                                 (nest.child, slice(None), int(nest.band.parent_grid_ratio) ** 2)):
        mass = _host(state.c1h)[:, None, None] * (_host(state.mub2d) + _host(state.mup)) + _host(state.c2h)[:, None, None]
        mass = mass * np.abs(_host(state.dnw))[:, None, None] / cells
        if state.has_msf:
            mass = mass / _host(state.msft) ** 2
        rim = slice(5, -5) if state is nest.child else slice(None)      # its sides take the parent's water
        total += float(sum((mass * _host(getattr(state, n)))[levels, rim, rim].sum() for n in nest.species))
    return total


def test_where_the_balance_is_on():
    from woof.core.partial_nest import PartialNestBand, PartialNestRefused
    from woof.core.partial_nest_balance import default_choice, refuse, why_not
    from woof.config import RunConfig
    band = PartialNestBand(k_top=20, parent_grid_ratio=3, parent_time_step_ratio=3, i_parent_start=5,
                           j_parent_start=5, nx=30, ny=30, feedback=1)
    cfg = RunConfig(nx=60, ny=60, nz=40, dx=1e3, dy=1e3, ztop=2e4, dt=6.0, run_seconds=60.0, moist=True)
    assert why_not(band, cfg) is None
    assert why_not(replace(band, feedback=0), cfg) == "the band feeds no water back"
    assert default_choice(replace(band, feedback=0), cfg, cfg) == (False, None)
    for key, value in (("moist_adv_opt", 2), ("scalar_adv_opt", 4), ("zadvect_implicit", 1)):
        other = replace(cfg, **{key: value})
        assert key in why_not(band, other)
        with pytest.raises(PartialNestRefused, match=key):
            refuse(band, other)
    assert "another band" in why_not(band, cfg, (band,))
    assert why_not(band, cfg, (replace(band, i_parent_start=25),)) is None


def test_the_default_and_a_resume(tmp_path, monkeypatch):
    _skip_strict()
    from test_partial_nest_fall import _loaded
    from woof import explain
    from woof.core.model import restart_identity_payload
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_fall import keep_checkpoint_fallout
    from woof.io import restart
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    key = lambda exp: exp.domain(2).partial_nest.balance_water
    on, off = _loaded(tmp_path), _loaded(tmp_path, "k_top = 21, balance_water = false")
    asked = _loaded(tmp_path, "k_top = 21, balance_water = true")
    assert key(on) and key(asked) and not key(off)
    assert not key(_loaded(tmp_path, d02='woof_quirk_corrections = "none"'))
    assert not key(_loaded(tmp_path, "k_top = 21, feedback = 0"))
    assert "balance_water" in repr(restart_identity_payload(on))
    assert "balance_water" not in repr(restart_identity_payload(off))      # an older checkpoint's words
    with pytest.raises(ValueError, match="feeds no water back"):
        _loaded(tmp_path, "k_top = 21, feedback = 0, balance_water = true")
    for written, now in ((off, on), (on, on), (off, off)):
        said.clear()
        monkeypatch.setattr(restart, "read_restart_header", lambda path: {
            "experiment_fingerprint_components": {"experiment_identity": restart_identity_payload(written)}})
        kept = keep_checkpoint_fallout(now, tmp_path / "c.npz")
        assert key(kept) is key(written) and bool(said) is (key(written) != key(now))
        assert restart_identity_payload(kept) == restart_identity_payload(written)
        with pytest.raises(PartialNestRefused, match="sets balance_water"):
            keep_checkpoint_fallout(asked if written is off else off, tmp_path / "c.npz")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("limited", [True, False])
@pytest.mark.parametrize("map_factor", [None, _map_factor])
def test_the_measured_flux_is_the_transports_own(limited, map_factor):
    """Against the parent's transport over its whole depth: the slab's face flux, limiter and
    sources in, is the full column's word for word, and with no horizontal wind it is what
    the levels above the face lose."""
    _skip_strict()
    import cupy as cp
    from types import SimpleNamespace
    from woof.core.advection import scalar_horizontal_order, vertical_orders
    from woof.core.moist import launch_pd_fluxes, launch_pd_renorm_apply, pd_west_symmetric
    nest = _band(map_factor=map_factor)
    p, b, k = nest.parent, nest.balance, nest.k
    cfg = replace(nest.pcfg, moist_adv_opt=int(limited))
    nz, ny, nx = p.qv.shape
    rng = np.random.default_rng(3)
    cloud = cp.asarray((rng.random((nz, ny, nx)) > 0.6) * 1e-3 * rng.random((nz, ny, nx)), dtype=p.qv.dtype)
    p.qv[...], p.qv0[...] = cloud, cloud
    source = cp.asarray(1e-3 * rng.standard_normal((nz, ny, nx)), dtype=p.qv.dtype)
    physics = SimpleNamespace(scalar_for=lambda name: source if name == "qv" else None)
    ww = cp.asarray(40.0 * rng.standard_normal((nz + 1, ny, nx)), dtype=p.qv.dtype)
    ww[0], ww[nz] = 0.0, 0.0
    dt, m = float(cfg.dt), nest.species.index("qv")
    for wind in (3e5, 0.0):
        ru = cp.full((nz, ny, nx + 1), wind, dtype=p.qv.dtype)
        rv = cp.full((nz, ny + 1, nx), -wind, dtype=p.qv.dtype)
        b.measure(cfg, ru, rv, ww, dt, physics)
        got = _host(b.by_parent[m])
        assert np.abs(got).max() > 0.0
        mu0 = p.mub2d + p.mup0
        q0 = p.qv0 + np.float32(dt) * source / (p.c1h[:, None, None] * mu0 + p.c2h[:, None, None])
        if not limited:
            q0 = p.qv0
        f = [cp.zeros(s, dtype=p.qv.dtype) for s in ((nz, ny, nx + 1),) * 2 + ((nz, ny + 1, nx),) * 2
             + ((nz + 1, ny, nx),) * 2]
        edge = p.msft if p.has_msf else cp.ones((ny, nx), dtype=p.qv.dtype)
        bounds = dict(open_x=bool(cfg.open_x), open_y=bool(cfg.open_y))
        launch_pd_fluxes(p.qv, q0, ru, rv, ww, p.mub2d + p.mup, p, cfg.dx, cfg.dy, dt, *f, msft=edge,
                         has_msf=p.has_msf, west_symmetric=pd_west_symmetric(cfg), vorder=vertical_orders(cfg)[0],
                         horder=scalar_horizontal_order(cfg), **bounds)
        if not limited:
            want = _host(edge) * _host(f[4] + f[5])[k] * dt
            np.testing.assert_allclose(got, want[b.window], rtol=1e-6)
        elif not wind:
            tend = cp.zeros_like(p.qv)
            launch_pd_renorm_apply(q0, mu0, *f, tend, p, cfg.dx, cfg.dy, dt, msft=edge, has_msf=p.has_msf, **bounds)
            above = -(_host(tend) * np.abs(_host(p.dnw))[:, None, None])[k:].sum(axis=0) * dt * _host(edge)
            np.testing.assert_allclose(got, above[b.window], atol=2e-5 * np.abs(got).max())


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("map_factor", [None, _map_factor])
def test_the_interface_makes_no_water(map_factor):
    """A cloud through the interface, far from the band's sides: with the balance the band and
    the levels above it keep their water, without it the interface makes or loses some."""
    _skip_strict()
    from woof.core.partial_nest_run import run
    change = {}
    for balance in (True, False):
        nest = _band(balance=balance, map_factor=map_factor)
        still = dict(mp_physics=0, ra_lw_physics=0, ra_sw_physics=0, diff_6th_opt=0)      # nothing carries it sideways
        nest.pcfg, nest.ccfg = replace(nest.pcfg, **still), replace(nest.ccfg, **still)
        _cloud(nest)
        before = _water(nest)
        dt = float(nest.pcfg.dt)
        run(nest, run_seconds=2 * dt, time_step=int(dt))
        owed = 0.0
        if balance:
            debt = _host(nest.balance.debt())
            if nest.parent.has_msf:
                debt = debt / _host(nest.parent.msft)[nest.balance.window] ** 2
            owed = float(debt.sum())
        change[balance] = (_water(nest) + owed - before) / before
    assert abs(change[True]) < 2e-6 and abs(change[False]) > 20 * abs(change[True]), change


@requires_gpu
@pytest.mark.gpu
def test_a_cell_that_cannot_pay_owes_the_rest():
    _skip_strict()
    nest = _band()
    b, p, m = nest.balance, nest.parent, nest.species.index("qr")
    at = (nest.k,) + b.window
    mass = _host((p.c1h[nest.k] * (p.mub2d + p.mup) + p.c2h[nest.k]) * abs(p.dnw[nest.k]))[b.window]
    p.qr[at] = 1e-3
    b.by_parent[...], b.by_band[...] = 0.0, 0.0
    b.by_band[m] = 1.5e-3 * mass.max()
    b.measured = True
    b.settle()
    assert not _host(p.qr[at]).any() and not _host(b.by_band).any()
    np.testing.assert_allclose(_host(b.debt()[m]), 1e-3 * mass - 1.5e-3 * mass.max(), rtol=1e-4)
    assert b.debt_kg()["qr"] > 0.0
    p.qr[at] = 2e-3                                    # the next step's rain pays it
    b.by_parent[...], b.measured = 0.0, True
    b.settle()
    assert not _host(b.debt()).any()
    np.testing.assert_allclose(_host(p.qr[at]) * mass, 3e-3 * mass - 1.5e-3 * mass.max(), rtol=1e-4)
    b.settle()                                         # nothing measured since: nothing to settle
    np.testing.assert_allclose(_host(p.qr[at]) * mass, 3e-3 * mass - 1.5e-3 * mass.max(), rtol=1e-4)


@requires_gpu
@pytest.mark.gpu
def test_bands_side_by_side_keep_their_own_accounts(tmp_path):
    """Two bands under one parent: each corrects its own columns, whatever the order."""
    _skip_strict()
    from test_partial_nest_restart import _owing
    first, second = _owing(tmp_path, bands=2)
    parent, m = first.parent, first.species.index("qr")
    for nest, water in ((first, 1.0), (second, 2.0)):
        b = nest.balance
        assert b in parent._band_balances
        b.debt()[...] = 0.0
        b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
        b.by_parent[m] = water
    start = _host(parent.qr)
    second.balance.settle()
    first.balance.settle()
    gain = _host(parent.qr) - start
    mass = _host((parent.c1h[first.k] * (parent.mub2d + parent.mup) + parent.c2h[first.k]) * abs(parent.dnw[first.k]))
    for nest, water in ((first, 1.0), (second, 2.0)):
        at = nest.balance.window
        np.testing.assert_allclose((gain[first.k] * mass)[at], water, rtol=1e-4)
        gain[(first.k,) + at] = 0.0
    assert not gain.any()


@requires_gpu
@pytest.mark.gpu
def test_theta_keeps_its_value_when_vapour_moves():
    _skip_strict()
    from woof.core.constants import RVOVRD
    nest = _band()
    b, p, at = nest.balance, nest.parent, (nest.k,) + nest.balance.window
    p.use_theta_m = 1                                  # thp then holds theta_m
    thb = _host(p.thb[at] if p.thb.ndim == 3 else p.thb[nest.k])
    theta = lambda: (thb + _host(p.thp[at])) / (1.0 + RVOVRD * _host(p.qv[at]))
    before, vapour = theta(), _host(p.qv[at])
    b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
    b.by_parent[nest.species.index("qv")] = 0.5
    b.settle()
    assert (_host(p.qv[at]) > vapour).all()
    np.testing.assert_allclose(theta(), before, rtol=5e-7)


@requires_gpu
@pytest.mark.gpu
def test_off_and_one_way_keep_their_words():
    """The key off binds nothing, and no kernel of the balance runs."""
    _skip_strict()
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_balance import ATTR, DEBT
    nest = _band(balance=False)
    assert nest.balance is None and not getattr(nest.parent, ATTR, ()) and DEBT not in nest.child._scratch
    with pytest.raises(PartialNestRefused, match="feeds no water back"):
        _band(feedback=0)
