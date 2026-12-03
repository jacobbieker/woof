"""Chem kept out of resolved buildings (obstacle_opt = 2) and chem's
vertical mixing under the LES closure (docs/dev/URBAN-AEROSOL-PLAN.md P2).

woof.core.obstacle_scalars returns each solid cell's chem to the open air
beside it at the end of every chem step.  These tests hold the return lists,
the configuration door, the move's mass conservation, positivity and
determinism on whatever GPU backend is active, and the synthetic street
canyon (woof.verify.cases.obstacle_canyon.run_tracer) end to end.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import ConfigurationRefused, RunConfig, validate_run_config
from woof.core import obstacle_scalars as osc


def _block(nz=6, ny=5, nx=7):
    """A 3 x 3 x 3 block on the ground in the middle of the domain."""
    solid = np.zeros((nz, ny, nx), bool)
    solid[0:3, 1:4, 2:5] = True
    return solid


def _flat(k, j, i, ny, nx):
    return (k * ny + j) * nx + i


def test_every_solid_cell_returns_to_open_cells_beside_it():
    solid = _block()
    nz, ny, nx = solid.shape
    walls = osc.build(solid, periodic_x=False, periodic_y=False)
    assert walls.count == 27
    flat = solid.ravel()
    used = walls.recv[walls.recv >= 0]
    assert not flat[used].any()                        # receivers are air
    assert not flat[walls.receiver].any()
    # A facade cell gives to its open face neighbours only.
    corner = list(walls.donor).index(_flat(0, 1, 2, ny, nx))
    assert sorted(walls.recv[corner][walls.recv[corner] >= 0]) == sorted([
        _flat(0, 1, 1, ny, nx), _flat(0, 0, 2, ny, nx)])
    # The block's enclosed centre column (k = 0 on the ground and k = 1)
    # goes to the roof air above it.
    for k in (0, 1):
        centre = list(walls.donor).index(_flat(k, 2, 3, ny, nx))
        assert list(walls.recv[centre]) == [-1, -1, -1, -1, _flat(3, 2, 3, ny, nx), -1]
    assert walls.receipt["enclosed_to_roof"] == 2
    # inbound is the transpose of recv: every (donor, receiver) pair once.
    pairs = {(int(d), int(r)) for d in range(walls.count)
             for r in walls.recv[d] if r >= 0}
    back = {(int(d), int(walls.receiver[r])) for r in range(walls.receiver.size)
            for d in walls.inbound[r] if d < walls.count}
    assert pairs == back


def test_periodic_axes_wrap_and_open_axes_do_not():
    solid = np.zeros((3, 2, 4), bool)
    solid[0, :, 0] = True
    wrap = osc.build(solid, periodic_x=True, periodic_y=True)
    edge = osc.build(solid, periodic_x=False, periodic_y=True)
    d = list(wrap.donor).index(_flat(0, 0, 0, 2, 4))
    assert wrap.recv[d, 0] == _flat(0, 0, 3, 2, 4)       # west wraps to i = 3
    assert edge.recv[d, 0] == -1


def test_every_direction_wraps_on_periodic_axes():
    solid = np.zeros((3, 3, 4), bool)
    solid[0, 0, 0] = True
    walls = osc.build(solid, periodic_x=True, periodic_y=True)
    want = [_flat(0, 0, 3, 3, 4), _flat(0, 0, 1, 3, 4), _flat(0, 2, 0, 3, 4),
            _flat(0, 1, 0, 3, 4), _flat(1, 0, 0, 3, 4), -1]
    assert list(walls.recv[0]) == want                  # below is the ground


def test_an_enclosed_cell_under_an_overhang_goes_to_the_first_open_cell_above():
    solid = np.zeros((6, 5, 5), bool)
    solid[0:2, 1:4, 1:4] = True                          # a block ...
    solid[3:5, 1:4, 1:4] = True                          # ... a gap, a slab
    walls = osc.build(solid, periodic_x=False, periodic_y=False)
    d = list(walls.donor).index(_flat(0, 2, 2, 5, 5))
    assert list(walls.recv[d]) == [-1, -1, -1, -1, _flat(2, 2, 2, 5, 5), -1]
    top = list(walls.donor).index(_flat(4, 2, 2, 5, 5))
    assert walls.recv[top, 4] == _flat(5, 2, 2, 5, 5)


def test_a_building_to_the_model_top_is_refused():
    solid = np.zeros((2, 5, 5), bool)
    solid[:, 1:4, 1:4] = True       # the core column is enclosed to the top
    with pytest.raises(ValueError, match="reaches the model top"):
        osc.build(solid, periodic_x=False, periodic_y=False)


def _cfg(**kw):
    base = dict(nx=20, ny=4, nz=20, dx=2.0, dy=2.0, ztop=200.0, dt=0.1,
                run_seconds=1.0, km_opt=3, bl_pbl_physics=0,
                sf_sfclay_physics=0, isfflx=0, moist=False, mp_physics=0,
                obstacle_file="buildings.nc")
    base.update(kw)
    return RunConfig(**base)


def test_option_2_needs_chem_and_option_3_does_not_exist():
    validate_run_config(_cfg(obstacle_opt=2, chem_sets="tracer_test"))
    with pytest.raises(ConfigurationRefused, match="chem_sets is empty"):
        validate_run_config(_cfg(obstacle_opt=2))
    with pytest.raises(ConfigurationRefused, match="must be 0"):
        validate_run_config(_cfg(obstacle_opt=3))
    validate_run_config(_cfg(obstacle_opt=2, chem_sets="tracer_test",
                             obstacle_heat_opt=1,
                             obstacle_wall_temperature=300.0,
                             obstacle_roof_temperature=300.0))


def test_vertmx_runs_under_the_les_closure_with_wrfs_zero_exch_h(monkeypatch):
    """bl_pbl_physics = 0 is refused on a mesoscale grid and admitted under
    diff_opt = 2, km_opt 2/3, where vertmx gets exch_h = 0 as in WRF
    (ekmfull = max(1e-6, exch_h), dry_dep_driver.F:714)."""
    from woof.core import chem_vertmx as vm
    assert "PBL scheme" in vm.refusal(_cfg(km_opt=1))
    assert "PBL scheme" in vm.refusal(_cfg(km_opt=3, diff_opt=1))
    assert vm.refusal(_cfg(km_opt=3)) is None
    assert vm.refusal(_cfg(km_opt=2)) is None
    assert "PBL scheme" in vm.refusal(_cfg(km_opt=3, chem_mix2_off=True))
    assert vm.refusal(_cfg(km_opt=1, bl_pbl_physics=1)) is None
    assert "exch_h" in vm.requires(_cfg(km_opt=1, bl_pbl_physics=1))
    assert "exch_h" not in vm.requires(_cfg(km_opt=3))
    seen = {}
    zero = np.zeros((2, 3, 4), np.float32)
    monkeypatch.setattr(vm, "_les_exch_h", lambda ctx: zero)
    monkeypatch.setattr(vm, "launch_vertmx",
                        lambda *a, **k: seen.setdefault("exch_h", a[5]))
    row = SimpleNamespace(name="p", phase="gas", drydep=None, processes=(),
                          floor=1e-16)
    met = {n: np.ones((2, 3, 4), np.float32) for n in vm.REQUIRES if n != "exch_h"}
    ctx = SimpleNamespace(
        cfg=_cfg(km_opt=3), physics_fields={}, diag={"vertmx_deposited": [None]},
        table=SimpleNamespace(rows_for=lambda key: [row], sets=()),
        met=lambda n: met[n], has=lambda n: n in met,
        field=lambda r: None, ddvel=[None], row_index=lambda r: 0,
        state=SimpleNamespace())
    vm.step(ctx, 1.0, 5)
    assert seen["exch_h"] is zero


def _fake_state(cp, rng, solid):
    nz, ny, nx = solid.shape
    f = np.float32
    state = SimpleNamespace(
        p=cp.zeros((nz, ny, nx), cp.float32),
        mub2d=cp.asarray((9e4 + 1e3 * rng.random((ny, nx))).astype(f)),
        mup=cp.asarray((50 * rng.standard_normal((ny, nx))).astype(f)),
        c1h=cp.asarray(np.linspace(1.0, 0.2, nz).astype(f)),
        c2h=cp.asarray(np.linspace(0.0, 50.0, nz).astype(f)),
        dnw=cp.asarray(np.full(nz, -1.0 / nz, f)),
        msft=cp.asarray((1.0 + 0.01 * rng.random((ny, nx))).astype(f)),
        has_msf=True)
    walls = osc.build(solid, periodic_x=True, periodic_y=True)
    state._obstacle_scalars = walls.upload()
    return state, walls


@requires_gpu
def test_the_return_conserves_mass_keeps_solids_empty_and_is_deterministic():
    """Conservation is measured by the chem ledger's own kernel
    (chem_driver._masses), not by the weight under test."""
    import cupy as cp
    from woof.core.chem_driver import _masses
    rng = np.random.default_rng(5)
    solid = _block(nz=8, ny=6, nx=9)
    state, walls = _fake_state(cp, rng, solid)
    cfg = SimpleNamespace(dx=2.0, dy=2.0)
    rows = [SimpleNamespace(name=f"r{n}", units="kg kg-1") for n in range(3)]
    fields = [cp.asarray((10.0 ** rng.uniform(-3, 2, solid.shape)).astype(np.float32))
              for _ in rows]
    before = [cp.asnumpy(q).astype(np.float64) for q in fields]
    mass0 = cp.asnumpy(_masses(state, cfg, rows, tuple(fields), state.mup))
    copy = [q.copy() for q in fields]
    osc.apply(state, fields)
    osc.apply(state, copy)
    mass1 = cp.asnumpy(_masses(state, cfg, rows, tuple(fields), state.mup))
    np.testing.assert_allclose(mass1, mass0, rtol=2e-7)
    far = np.ones(solid.size, bool)
    far[walls.receiver] = False
    far[walls.donor] = False
    far = far.reshape(solid.shape)
    for q0, q, c in zip(before, fields, copy):
        after = cp.asnumpy(q)
        assert np.array_equal(after.view(np.uint32), cp.asnumpy(c).view(np.uint32))
        assert np.all(after[solid] == 0) and np.all(after >= q0 * ~solid)
        # Cells touching no building are untouched, bit for bit.
        assert np.array_equal(after[far], q0[far].astype(np.float32))
    # One donor alone: every receiver gains the same mixing ratio.
    m = cp.asnumpy(osc.cell_mass(state, cp.arange(solid.size)))
    lone = np.zeros(solid.shape, np.float32)
    lone[0, 1, 2] = 4.0
    q = cp.asarray(lone)
    osc.apply(state, [q])
    got = cp.asnumpy(q).ravel()
    src = _flat(0, 1, 2, *solid.shape[1:])
    d = list(walls.donor).index(src)
    recv = walls.recv[d][walls.recv[d] >= 0]
    np.testing.assert_allclose(got[recv], got[recv][0], rtol=1e-6)
    np.testing.assert_allclose((got[recv] * m[recv]).sum(), 4.0 * m[src], rtol=1e-6)


@requires_gpu
def test_street_canyon_tracers_leave_the_buildings_and_conserve_mass():
    from woof.verify.cases.obstacle_canyon import run_tracer
    on = run_tracer(minutes=0.5, scalars=True)
    assert not on["nan"]
    assert on["walls"]["solid_cells"] > 0
    assert max(on["solid_max"].values()) == 0.0
    assert abs(on["passive_1_change"]) < 1e-5
    assert abs(on["passive_2_change"]) < 1e-4
    assert on["lowest"] >= 0.0
    assert on["ledger_closure"] < 1e-5
    # passive_1 started at 1 inside the buildings too; the return put that
    # into the air, so the open-air mean rose above 1.
    assert on["open_mean"]["passive_1"] > 1.0
    off = run_tracer(minutes=0.5, scalars=False)
    assert off["solid_max"]["passive_1"] > 0.5
