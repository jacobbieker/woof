"""An atmosphere of one potential temperature keeps it in the lateral relaxation zone.

The defect: ``relax_bdytend`` adds mass to the columns of the relaxation zone, and the omega recurrence
of ``advance_mu_t`` brings that mass in through the model top, where the theta flux is set to zero.  The
top layer passed the mass down and received no heat for it.  The default forms carry full theta, so the
top layer lost or gained ``300 K`` more per unit of mass than WRF's ``theta - 300``: up to 0.18 K in
the first hour of a real 3 km forecast over the Cascades, 0.02 K over Texas.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.wrf_exact import ENABLED as WRF_EXACT


def _isentropic(nx=30, ny=28, nz=30, msf=False, **over):
    import cupy as cp

    from woof.config import RunConfig
    from woof.core import constants as c
    from woof.core.grid import BaseState, finalize_vertical_coord, make_vertical_coord
    from woof.core.state import init_at_rest
    from woof.ingest.lateral_bc import attach_lateral_boundaries, build_state_lateral_boundaries

    ptop = 5000.0
    cfg = RunConfig(**{**dict(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=18.0, run_seconds=0.0,
                              hybrid_opt=2, etac=0.2, time_step_sound=4, epssm=0.5, emdiv=0.01, smdiv=0.1, top_lid=False,
                              damp_opt=3, zdamp=5000.0, dampcoef=0.2, terrain_opt=1, hypsometric_opt=1,
                              specified=True, spec_bdy_width=5, spec_zone=1, relax_zone=4), **over})
    coord = make_vertical_coord(nz, hybrid_opt=2, etac=0.2, eta_levels=np.linspace(1.0, 0.0, nz + 1) ** 1.6)
    finalize_vertical_coord(coord, ptop)

    def state(extra):
        mub = np.full((ny, nx), 95000.0)
        level = lambda a: a[:, None, None]
        pb = level(coord.c3h) * mub + level(coord.c4h) + ptop
        alb = c.RD * 300.0 / c.P0 * (pb / c.P0) ** (-c.CV / c.CP)
        phb = np.zeros((nz + 1, ny, nx))
        for k in range(nz):
            phb[k + 1] = phb[k] - coord.dnw[k] * (coord.c1h[k] * mub + coord.c2h[k]) * alb[k]
        s = init_at_rest(cfg, coord, BaseState(mub=mub, p_top=ptop, pb=pb, alb=alb, thb=np.full_like(pb, 300.0),
                                               phb=phb, terrain_z=np.zeros((ny, nx))))
        if msf:
            x = np.arange(nx + 1) / nx
            m = lambda v, n: np.broadcast_to(1.0 + 0.08 * v, (n, v.size)).copy()
            s.set_map_coriolis(msft=m(0.5 * (x[1:] + x[:-1]), ny), msfu=m(x, ny), msfv=m(0.5 * (x[1:] + x[:-1]), ny + 1),
                               f=np.zeros((ny, nx)), e=np.zeros((ny, nx)), sina=np.zeros((ny, nx)), cosa=np.ones((ny, nx)))
        s.u[...] = 45.0
        s.v[...] = -15.0
        s.mup[...] = extra
        full = level(coord.c3h) * (mub + extra) + level(coord.c4h) + ptop
        alt = c.RD * 300.0 / c.P0 * (full / c.P0) ** (-c.CV / c.CP)
        ph = np.zeros((nz + 1, ny, nx))
        for k in range(nz):
            ph[k + 1] = ph[k] - coord.dnw[k] * (coord.c1h[k] * (mub + extra) + coord.c2h[k]) * alt[k]
        s.php[...] = cp.asarray((ph - phb).astype(np.float32))
        return s

    from woof.core.diagnostics import update_diagnostics
    model, file = state(40.0), state(0.0)
    for s in (model, file):
        update_diagnostics(s, cfg.hypsometric_opt)
    attach_lateral_boundaries(model, build_state_lateral_boundaries([file, file], [0.0, 3600.0]))
    return model, cfg


@requires_gpu
@pytest.mark.skipif(WRF_EXACT, reason="strict mode keeps WRF's words")
@pytest.mark.parametrize("over", [dict(), dict(msf=True), dict(epssm=0.1, time_step_sound=6)])
def test_one_potential_temperature_stays_one_in_the_relaxation_zone(over):
    from woof.core import dycore

    state, cfg = _isentropic(**over)
    for _ in range(10):
        dycore.step(state, cfg)
    off = np.abs(state.thp.get())
    assert off[-1].max() < 5e-3, f"top layer {off[-1].max():.3g} K from 300 K at {np.unravel_index(off[-1].argmax(), off[-1].shape)}"
    assert off.max() < 5e-3


@requires_gpu
@pytest.mark.skipif(WRF_EXACT, reason="strict mode keeps WRF's words")
def test_the_key_restores_the_earlier_form_and_wrf_471_never_reads_it():
    """``lbc_relaxed_mass_heat`` (finding FQ43): off, the mass comes without its heat, as before the key."""
    from woof.core import dycore

    def run(**over):
        state, cfg = _isentropic(msf=True, **over)
        for _ in range(3):
            dycore.step(state, cfg)
        return state.thp.get()

    on, off = run(lbc_relaxed_mass_heat=True), run(lbc_relaxed_mass_heat=False)
    assert np.abs(on).max() < 5e-3 < 1e-2 < np.abs(off).max()
    np.testing.assert_array_equal(run(mu_relax_generation="wrf_471", lbc_relaxed_mass_heat=True),
                                  run(mu_relax_generation="wrf_471", lbc_relaxed_mass_heat=False))


@requires_gpu
@pytest.mark.skipif(WRF_EXACT, reason="strict mode keeps WRF's words")
def test_a_step_that_keeps_the_mass_still_takes_no_heat_for_it():
    """``step(acoustic=False)`` never adds the held mass, so its heat stays out too."""
    from woof.core import dycore

    def run(heat):
        state, cfg = _isentropic(lbc_relaxed_mass_heat=heat)
        dycore.step(state, cfg, acoustic=False)
        return state.thp.get()

    np.testing.assert_array_equal(run(True), run(False))


@requires_gpu
@pytest.mark.parametrize("members", (1, 3))
@pytest.mark.parametrize("ny,nx,spec,relax", ((13, 17, 1, 4), (7, 17, 1, 4), (13, 8, 1, 4), (14, 15, 2, 6)))
def test_each_cell_of_the_ring_takes_its_heat_once(members, ny, nx, spec, relax):
    """``carry_held_mass_heat``: 300 c1h m / msft on the relaxation ring of every member, nothing elsewhere."""
    import cupy as cp

    from woof.ingest.lateral_bc import carry_held_mass_heat

    nz, rng = 5, np.random.default_rng(8)
    real = lambda *shape: rng.uniform(0.5, 1.5, shape).astype(np.float32)
    before, relaxed, msft = real(members, nz, ny, nx), real(members, ny, nx), real(ny, nx)
    c1h = real(members, nz)
    edge = np.minimum(np.minimum(np.arange(ny), np.arange(ny)[::-1])[:, None],
                      np.minimum(np.arange(nx), np.arange(nx)[::-1]))
    ring = (edge >= spec) & (edge < relax)
    after = cp.asarray(before)
    carry_held_mass_heat(after, cp.asarray(relaxed), cp.asarray(c1h), cp.asarray(msft), spec, relax)
    want = np.where(ring, before + 300.0 * c1h[:, :, None, None] * relaxed[:, None] / msft, before)
    np.testing.assert_allclose(after.get(), want, rtol=3e-7)
    np.testing.assert_array_equal(after.get()[..., ~ring], before[..., ~ring])
