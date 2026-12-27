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


def test_the_balance_goes_with_the_fallout(tmp_path, monkeypatch):
    """On by default only for the measured schemes, and only with the fallout; alone it is refused for
    WDM5 and P3 by both keys' names (more water lost than with neither key)."""
    _skip_strict()
    from types import SimpleNamespace as NS
    from test_partial_nest_fall import _loaded
    from woof.core import partial_nest_balance as balance
    from woof.core.partial_nest import PartialNestRefused

    def keys(*a, **k):
        band = _loaded(tmp_path, *a, **k).domain(2).partial_nest
        return band.carry_fallout, band.balance_water
    assert keys() == (True, False)                                   # Thompson: not on the list
    assert keys("k_top = 21, balance_water = true") == (True, True)
    assert keys(mp=14) == (True, True)                               # WDM5: on the list
    assert keys("k_top = 21, balance_water = true", mp=14) == (True, True)
    assert keys("k_top = 21, carry_fallout = true", mp=14) == (True, True)
    # The fallout alone gains water: neither key where the balance is off.
    assert keys("k_top = 21, balance_water = false", mp=14) == (False, False)
    assert keys("k_top = 21, carry_fallout = false", mp=14) == (False, False)
    assert keys("k_top = 21, feedback = 0", mp=14) == (False, False)
    assert keys("k_top = 21, carry_fallout = true, balance_water = false", mp=14) == (True, False)
    assert keys(d02='woof_quirk_corrections = "none"', mp=14) == (False, False)
    assert keys("k_top = 21, carry_fallout = true, balance_water = true", mp=14) == (True, True)
    with pytest.raises(ValueError, match="balance_water = true needs carry_fallout = true with mp_physics 14"):
        _loaded(tmp_path, "k_top = 21, carry_fallout = false, balance_water = true", mp=14)
    thompson = NS(mp_physics=8)
    assert "not measured" in balance.unmeasured(thompson, thompson)
    monkeypatch.setitem(balance.ON_BY_DEFAULT, 8, "a test")
    assert balance.unmeasured(thompson, thompson) is None
    assert keys() == (True, True)
    assert keys("k_top = 21, carry_fallout = false") == (False, False)
    assert keys("k_top = 21, carry_fallout = false, balance_water = true") == (False, True)
    assert keys(mp=10) == (True, False)
    for mp in balance.NEEDS_FALLOUT:
        with pytest.raises(PartialNestRefused, match="needs carry_fallout = true"):
            balance.refuse_alone(NS(carry_fallout=False, balance_water=True), NS(mp_physics=mp))
        balance.refuse_alone(NS(carry_fallout=True, balance_water=True), NS(mp_physics=mp))


def test_every_scheme_on_the_list_carries_its_fallout_and_its_measurement():
    from woof.core.partial_nest_balance import ON_BY_DEFAULT
    from woof.core.partial_nest_fall import FALLING, UNSTABLE
    assert set(ON_BY_DEFAULT) == {14}                                # another scheme: the user decides
    assert set(ON_BY_DEFAULT) <= set(FALLING) - set(UNSTABLE)
    assert all("supercell" in text and "line" in text for text in ON_BY_DEFAULT.values())


def test_the_default_and_a_resume(tmp_path, monkeypatch):
    _skip_strict()
    from test_partial_nest_fall import _loaded
    from woof import explain
    from woof.core.model import restart_identity_payload
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_balance import ON_BY_DEFAULT
    from woof.core.partial_nest_fall import keep_checkpoint_fallout
    from woof.io import restart
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, *a, **k: said.append(text))
    monkeypatch.setitem(ON_BY_DEFAULT, 8, "a test")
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
    # WDM5's checkpoint from before both defaults goes on with neither key, and says so for each.
    old = _loaded(tmp_path, "k_top = 21, carry_fallout = false", mp=14)
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {
        "experiment_fingerprint_components": {"experiment_identity": restart_identity_payload(old)}})
    said.clear()
    kept = keep_checkpoint_fallout(_loaded(tmp_path, mp=14), tmp_path / "c.npz")
    assert not key(kept) and not kept.domain(2).partial_nest.carry_fallout
    assert restart_identity_payload(kept) == restart_identity_payload(old)
    assert [text.count("carry_fallout = false") + 2 * text.count("balance_water = false")
            for text in said if "resumed run keeps it" in text] == [1, 2]
    with pytest.raises(PartialNestRefused, match="sets balance_water = true"):
        keep_checkpoint_fallout(_loaded(tmp_path, "k_top = 21, balance_water = true", mp=14), tmp_path / "c.npz")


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


def _level(nest):
    """The parent's first level above the interface: mass (Pa), T, theta_m factor, over the window."""
    from woof.core.constants import P0, RCP, RVOVRD
    p, at = nest.parent, (nest.k,) + nest.balance.window
    mass = _host((p.c1h[nest.k] * (p.mub2d + p.mup) + p.c2h[nest.k]) * abs(p.dnw[nest.k]))[at[1:]]
    theta = _host(p.thp[at]) + _host(p.thb[at] if p.thb.ndim == 3 else p.thb[nest.k])
    if p.use_theta_m:
        theta = theta / (1.0 + RVOVRD * _host(p.qv[at]))
    return at, mass, theta * (_host(p.p[at]) / P0) ** RCP


@requires_gpu
@pytest.mark.gpu
def test_heat_of_fusion_is_the_schemes_own():
    """By value: Goddard's ``alf`` (3.336e9 erg/g, gsfcgce_constants), WSM/WDM's xls - xl(T) and XLF0."""
    import cupy as cp
    from woof.core.partial_nest_balance import heat_of_fusion
    t = cp.asarray([250.0, 280.0], dtype=cp.float32)

    def value(mp):
        return _host(cp.broadcast_to(cp.asarray(heat_of_fusion(mp, t)), t.shape))
    for mp, expected in {7: 3.336e5, 97: 3.336e5, 2: 3.5e5, 8: 3.34e5, 10: 3.353e5, 18: 333690.6}.items():
        np.testing.assert_allclose(value(mp), expected, rtol=1e-6, err_msg=str(mp))
    for mp in (3, 4, 6, 14, 16, 24, 26):
        np.testing.assert_allclose(value(mp), [3.5e5 - 2343.6 * 23.15, 3.5e5], rtol=1e-5, err_msg=str(mp))


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp", [7, 8, 9, 18, 26, 38])
def test_other_condensate_pays_and_gives_back_its_heat(mp):
    """Rain that froze after the parent lifted it is paid from the ice it became: the cell's water and
    enthalpy both change by what left as rain, mean sizes stay, and vapour pays nothing."""
    _skip_strict()
    from test_partial_nest_fall import falling_band
    from woof.core.constants import CP
    from woof.core.partial_nest_balance import FOLLOWS, ICE, heat_of_fusion
    nest = falling_band(mp, mp, balance_water=True)
    b, p, row = nest.balance, nest.parent, nest.species.index
    at, mass, t0 = _level(nest)
    names = b.liquid + b.ice
    p.qr[at], p.qc[at] = 1e-4, 5e-5
    before = {n: _host(getattr(p, n)[at]) for n in nest.species}
    ice = sum(before[n] for n in b.ice)
    owed = 1.5e-4 + 0.25 * ice.min()                     # all liquid and some of the ice
    b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
    b.by_parent[row("qr")] = -owed * p.qr.dtype.type(1.0) * ((p.c1h[nest.k] * (p.mub2d + p.mup) + p.c2h[nest.k])
                                                          * abs(p.dnw[nest.k]))[b.window]
    b.settle()
    after = {n: _host(getattr(p, n)[at]) for n in nest.species}
    _, _, t1 = _level(nest)
    np.testing.assert_allclose(sum(before[n] - after[n] for n in names), owed, rtol=1e-4)
    np.testing.assert_array_equal(after["qv"], before["qv"])
    assert not after["qr"].any() and not after["qc"].any() and not _host(b.debt()).any()
    taken = sum(before[n] - after[n] for n in b.ice)
    np.testing.assert_allclose(taken, owed - 1.5e-4, rtol=2e-3)
    import cupy as cp
    fusion = _host(cp.broadcast_to(cp.asarray(heat_of_fusion(mp, cp.asarray(t0, dtype=p.qr.dtype))), t0.shape))
    np.testing.assert_allclose(CP * (t0 - t1), fusion * taken, atol=CP * 2e-4)      # float32 theta
    for owner, followers in FOLLOWS.items():
        for n in followers:
            if n in nest.species and owner in b.ice and before[owner].min() > 0.0:
                np.testing.assert_allclose(after[n] / after[owner], before[n] / before[owner], rtol=1e-5, err_msg=n)
            elif n in nest.species and owner in b.liquid:
                assert not after[n].any(), n
    report = b.receipt()
    area = float(nest.pcfg.dx) * float(nest.pcfg.dy) / 9.81
    np.testing.assert_allclose(sum(report["interface_water_paid_by"][n] for n in b.ice), (taken * mass).sum() * area, rtol=2e-3)
    np.testing.assert_allclose(report["interface_largest_temperature_change"], np.abs(t1 - t0).max(), atol=2e-4)


@requires_gpu
@pytest.mark.gpu
def test_liquid_pays_liquid_before_ice_does():
    _skip_strict()
    from test_partial_nest_fall import falling_band
    nest = falling_band(26, 26, balance_water=True)
    b, p = nest.balance, nest.parent
    at, mass, t0 = _level(nest)
    p.qr[at], p.qc[at], p.nr[at], p.nc[at] = 1e-4, 1e-3, 1e3, 1e8
    ice = {n: _host(getattr(p, n)[at]) for n in b.ice}
    b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
    b.by_band[nest.species.index("qr")] = 6e-4 * float(mass.mean())
    b.settle()
    paid = 6e-4 * mass.mean() / mass - 1e-4
    np.testing.assert_allclose(_host(p.qc[at]), 1e-3 - paid, rtol=1e-3)
    np.testing.assert_allclose(_host(p.nc[at]) / _host(p.qc[at]), 1e11, rtol=1e-5)
    assert not _host(p.nr[at]).any()
    for n in b.ice:
        np.testing.assert_array_equal(_host(getattr(p, n)[at]), ice[n], err_msg=n)
    np.testing.assert_array_equal(_level(nest)[2], t0)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("cell", ["trace", "none", "full"])
@pytest.mark.parametrize("number", [-1.0, 0.0, 1.0])
def test_a_growing_mass_gets_no_impossible_number(cell, number):
    """A mean size from a trace of ice, or from face fluxes that nearly cancel (1e15 per kg, which
    stopped a P3 storm), means nothing. The cell's mean size stays between its own and the band's."""
    _skip_strict()
    from test_partial_nest_fall import falling_band
    nest = falling_band(8, 8, balance_water=True)
    b, p, c = nest.balance, nest.parent, nest.child
    at, mass, _ = _level(nest)
    q, n = {"trace": (1e-18, 1e3), "none": (0.0, 0.0), "full": (1e-4, 2e5)}[cell]
    p.qi[at], p.ni[at] = q, n
    c.qi[nest.k - 1], c.ni[nest.k - 1] = 2e-4, 1e6                       # 5e9 per kg of ice; the full cell 2e9
    b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
    b.by_parent[nest.species.index("qi")] = 1e-4 * float(mass.mean())
    b.by_parent[nest.species.index("ni")] = number * 1e9 * float(mass.mean())
    b.settle()
    size = _host(p.ni[at]) / _host(p.qi[at])
    assert _host(p.qi[at]).min() > 0.99 * (q + 1e-4 * mass.mean() / mass.max())
    low = 2e9 if cell == "full" else 5e9
    assert size.min() >= low * (1 - 1e-4) and size.max() <= 5e9 * (1 + 1e-4)


def _with_numbers():
    from woof.core.partial_nest_balance import FOLLOWS
    from woof.core.partial_nest_fall import CARRIED, FALLING, NUMBER_OF
    for mp in sorted(FALLING):
        names = {*NUMBER_OF[mp].values(), *CARRIED.get(mp, ()), *(("nc",) if mp in (14, 16, 26) else ())}
        for owner in FOLLOWS:
            if names & set(FOLLOWS[owner]):
                yield mp, owner


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp,owner", list(_with_numbers()))
@pytest.mark.parametrize("cell", ["none", "trace", "small", "full"])
def test_nearly_cancelling_fluxes_make_no_impossible_number(mp, owner, cell):
    """Every scheme with numbers: the mass's face fluxes cancel to 1e-12 kg/kg, its numbers' do not."""
    _skip_strict()
    from test_partial_nest_fall import falling_band
    from woof.core.partial_nest_balance import FOLLOWS
    if mp == 9:                                          # its fallout is refused, the balance is not
        nest = falling_band(mp, mp, balance_water=True, carry_fallout=False)
    else:
        nest = falling_band(mp, mp, balance_water=True)
    b, p, c, row = nest.balance, nest.parent, nest.child, nest.species.index
    at, mass, _ = _level(nest)
    names = [n for n in FOLLOWS[owner] if n in nest.species]
    assert names
    q = {"none": 0.0, "trace": 1e-20, "small": 1e-8, "full": 1e-4}[cell]
    getattr(p, owner)[at], getattr(c, owner)[nest.k - 1] = q, 2e-4
    for n in names:                                      # per kg: 1e3 in the band, 5e2 in the cell
        getattr(p, n)[at], getattr(c, n)[nest.k - 1] = (5e2 if cell != "small" else 1e6) * q, 0.2
    m = float(mass.mean())
    for sign in (1.0, -1.0):
        b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
        b.by_parent[row(owner)], b.by_band[row(owner)] = 1e-3 * m, (1e-3 - 1e-9) * m
        for n in names:
            b.by_parent[row(n)] = sign * 1e9 * m
        b.settle()
        held = _host(getattr(p, owner)[at])
        assert (held > 0.0).all()
        for n in names:
            value = _host(getattr(p, n)[at])
            assert np.isfinite(value).all() and (value >= 0.0).all(), n
            most = 1e3 * held + (1e6 * q if cell == "small" else 0.0)    # a trace's own size does not spread
            assert (value <= most * (1 + 1e-4)).all(), (n, sign, value.max(), held.max())
            assert (value >= 5e2 * held * (1 - 1e-3)).all(), (n, sign, value.min(), held.min())


@requires_gpu
@pytest.mark.gpu
def test_ice_without_rime_does_not_get_the_bands():
    """Zero rime is a value: a parent's cell of unrimed ice that gains 1% from a rimed band stays unrimed but for that."""
    _skip_strict()
    from test_partial_nest_fall import falling_band
    from woof.core.partial_nest_fall import FALLING
    if 50 not in FALLING:
        pytest.skip("bands do not take P3 on this branch")
    nest = falling_band(50, 50, balance_water=True)
    b, p, c = nest.balance, nest.parent, nest.child
    at, mass, _ = _level(nest)
    p.qi[at], p.ni[at], p.qir[at], p.qib[at] = 1e-3, 1e5, 0.0, 0.0
    c.qi[nest.k - 1], c.ni[nest.k - 1], c.qir[nest.k - 1], c.qib[nest.k - 1] = 1e-3, 1e5, 1e-3, 2e-6
    b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
    for name, moved in {"qi": 1e-5, "ni": 1e3, "qir": 1e-5, "qib": 2e-8}.items():
        b.by_parent[nest.species.index(name)] = moved * float(mass.mean())
    b.settle()
    np.testing.assert_allclose(_host(p.qir[at]), 1e-5 * mass.mean() / mass, rtol=1e-2)
    np.testing.assert_allclose(_host(p.qib[at]), 2e-8 * mass.mean() / mass, rtol=1e-2)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp,owner", list(_with_numbers()))
@pytest.mark.parametrize("trace", [0.0, 3e-9])
def test_a_mass_that_came_back_to_empty_cells_brings_its_number(mp, owner, trace):
    """Cloud lifted out and evaporated since in the cell and the band: the faces still know its size.
    A trace of tiny particles that stayed (1e6 per kg) does not decide it."""
    _skip_strict()
    from test_partial_nest_fall import falling_band
    from woof.core.partial_nest_balance import FOLLOWS
    nest = falling_band(mp, mp, balance_water=True, **({"carry_fallout": False} if mp == 9 else {}))
    b, p, c, row = nest.balance, nest.parent, nest.child, nest.species.index
    at, mass, _ = _level(nest)
    m = float(mass.mean())
    b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
    getattr(p, owner)[at], getattr(c, owner)[nest.k - 1] = 0.0, trace
    b.by_parent[row(owner)], b.by_band[row(owner)] = 2e-6 * m, -1e-6 * m
    names = [n for n in FOLLOWS[owner] if n in nest.species]
    for n in names:
        getattr(p, n)[at], getattr(c, n)[nest.k - 1] = 0.0, 1e6 * trace
        b.by_parent[row(n)], b.by_band[row(n)] = 5e2 * 2e-6 * m, -1e3 * 1e-6 * m
    b.settle()
    held = _host(getattr(p, owner)[at])
    assert held.min() > 2.5e-6
    for n in names:
        size = _host(getattr(p, n)[at]) / held
        assert size.min() >= 5e2 * (1 - 1e-3) and size.max() <= 1e3 * (1 + 1e-3), (n, size.min(), size.max())


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp", [8, 14, 18, 26, 52])
def test_mean_sizes_stay_real_whatever_the_fluxes(mp):
    """Masses from 1e-14 to 1e-2 kg/kg and fluxes of any size and sign, every condensate at once (so
    they also pay for one another): no mean size leaves the range of those that were there."""
    _skip_strict()
    import cupy as cp
    from test_partial_nest_fall import falling_band
    from woof.core.partial_nest_balance import FOLLOWS
    from woof.core.partial_nest_fall import FALLING
    if mp not in FALLING:
        pytest.skip("bands do not take P3 on this branch")
    nest = falling_band(mp, mp, balance_water=True)
    b, p, c, row, top = nest.balance, nest.parent, nest.child, nest.species.index, nest.k - 1
    at, mass, _ = _level(nest)
    pairs = [(o, n) for o in FOLLOWS for n in FOLLOWS[o] if n in nest.species]
    rng, m, (low, high) = np.random.default_rng(1), float(mass.mean()), (1e3, 1e5)

    def some(shape):
        return np.where(rng.random(shape) < 0.2, 0.0, 10.0 ** rng.uniform(-14, -2, shape))

    def put(field, where, value):
        field[where] = cp.asarray(value, dtype=field.dtype)

    for _ in range(60):
        b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
        b.debt()[...] = 0.0
        for q in b.liquid + b.ice:
            put(getattr(p, q), at, some(mass.shape))
            put(getattr(c, q), top, some(getattr(c, q)[top].shape))
            flux = rng.choice([-1.0, 1.0], mass.shape) * some(mass.shape) * m
            put(b.by_parent, row(q), flux)
            put(b.by_band, row(q), np.where(rng.random(mass.shape) < 0.5, some(mass.shape) * m,
                                            flux * (1 + rng.uniform(-1e-6, 1e-6, mass.shape))))
        real, moved = {}, {}
        for o, n in pairs:
            for field, where in ((p, at), (c, top)):
                q = _host(getattr(field, o)[where])
                put(getattr(field, n), where, q * 10.0 ** rng.uniform(np.log10(low), np.log10(high), q.shape))
            for flux in (b.by_parent, b.by_band):
                put(flux, row(n), rng.choice([-1.0, 1.0], mass.shape) * 10.0 ** rng.uniform(-8, 12, mass.shape) * m)
            ny, nx = mass.shape
            band = _host(getattr(c, o)[top][b.fine]).reshape(ny, b.ratio, nx, b.ratio).mean(axis=(1, 3))
            real[o] = (_host(getattr(p, o)[at]) > 1.1e-6) | (band > 1.1e-6)
            moved[n] = _host(getattr(p, n)[at]) + sum(
                np.abs(_host(flux[row(n)])) for flux in (b.by_parent, b.by_band)) / mass
        b.settle()
        for o, n in pairs:
            q, value = _host(getattr(p, o)[at]), _host(getattr(p, n)[at])
            assert np.isfinite(value).all() and (value >= 0.0).all(), n
            # Without a cell to compare with, the faces' word is taken: never more than went through them.
            most = np.where(real[o], high * q, np.maximum(high * q, moved[n]))
            assert (value <= most * (1 + 1e-3) + 1e-25).all(), (n, (value / np.maximum(q, 1e-30)).max())
            wet = (q > 1e-6) & real[o]
            assert (value[wet] >= low * q[wet] * (1 - 1e-3)).all(), (n, (value[wet] / q[wet]).min())


@requires_gpu
@pytest.mark.gpu
def test_what_no_condensate_can_pay_stays_owed():
    _skip_strict()
    from test_partial_nest_fall import falling_band
    nest = falling_band(8, 8, balance_water=True)
    b, p = nest.balance, nest.parent
    at, mass, _ = _level(nest)
    held = sum(_host(getattr(p, n)[at]) for n in b.liquid + b.ice)
    vapour = _host(p.qv[at])
    b.by_parent[...], b.by_band[...], b.measured = 0.0, 0.0, True
    b.by_band[nest.species.index("qr")] = 1e-2 * float(mass.mean())
    b.settle()
    owed = 1e-2 * mass.mean() - held * mass
    np.testing.assert_allclose(-_host(b.debt()).sum(axis=0), owed, rtol=1e-4)
    np.testing.assert_array_equal(_host(p.qv[at]), vapour)
    assert not any(_host(getattr(p, n)[at]).any() for n in b.liquid + b.ice + ("ni", "nr"))
    p.qg[at] = 2e-2                                      # graupel of a later step pays the rain
    b.by_band[...], b.measured = 0.0, True
    b.settle()
    assert not _host(b.debt()).any()
    np.testing.assert_allclose(_host(p.qg[at]) * mass, 2e-2 * mass - owed, rtol=1e-3)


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
