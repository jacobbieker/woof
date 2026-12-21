"""woof.hex.var.fulltl: ``linearisation="full"``, the derivative of the nonlinear H(add_incr(x, dx)).

It has no MPAS-JEDI counterpart (UFO holds parts of its operators fixed), so its gates are central
differences of the nonlinear operator, with their second-order convergence, and dot products.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from woof.hex.var import envar, fgat, fourd, fulltl
from woof.hex.var import geovals as gvm
from woof.hex.var import varchange as vc
from woof.hex.var.geometry import HexVarGeometry
from woof.hex.var.hybrid import TimeDuplicatedB
from woof.hex.var.interp import BarycentricInterpolator
from woof.hex.var.obs import HexObsTerm
from woof.hex.var.threedvar import HexThreeDVar, add_increment_state
from woof.hex.var.ufo import OperatorRefusal
from tests.test_hex_var_h6 import T0, TSTEP, WINDOW, _model_state, _scaled_b, _slot_states, setup  # noqa: F401

SIZE = {vc.T: 1.0, vc.SH: 1e-4, vc.UZ: 2.0, vc.UM: 2.0, vc.PS: 150.0}


def _dx(geom, seed):
    rng = np.random.default_rng(seed)
    return {v: s * rng.standard_normal(geom.n_cells if v in vc.SURFACE else (geom.n_cells, geom.n_levels))
            for v, s in SIZE.items()}


def _by_space(term, y):
    return {n: y[a:b][term.mask[a:b]] for n, a, b in zip(term.names, term.offsets[:-1], term.offsets[1:])}


def _hofx(geom, states, dx, h, about, spaces):
    moved = [add_increment_state(geom, s, {k: h * v for k, v in dx.items()}) for s in states]
    return HexObsTerm(geom, about(moved), spaces).hofx


@pytest.fixture(scope="module")
def trajectory(setup):  # noqa: F811
    _h2a, geom, state, spaces, slots = setup
    return [_model_state(s) for s in _slot_states(state, slots.n)]


@pytest.mark.parametrize("kind", ["3dvar", "3dfgat", "4dfgat"])
def test_it_is_the_derivative_of_the_nonlinear_operator(setup, trajectory, kind):  # noqa: F811
    _h2a, geom, _state, spaces, slots = setup
    states = trajectory[:1] if kind == "3dvar" else trajectory
    linear = slots.midpoint if kind == "3dfgat" else None

    def about(s):
        return s[0] if kind == "3dvar" else fgat.Trajectory(slots, s, linear)

    full = HexObsTerm(geom, about(states), spaces, linearisation="full")
    held = HexObsTerm(geom, about(states), spaces)
    dx = _dx(geom, 1)
    want = _by_space(full, full.tl(dx))
    was = _by_space(full, held.tl(dx))
    errors = {}
    for h in (1e-2, 1e-3, 1e-4):
        fd = (_hofx(geom, states, dx, h, about, spaces) - _hofx(geom, states, dx, -h, about, spaces)) / (2 * h)
        for n, v in _by_space(full, fd).items():
            assert v.size, n
            errors.setdefault(n, []).append(float(np.linalg.norm(v - want[n]) / np.linalg.norm(v)))
    for n, e in errors.items():
        assert e[-1] < 1e-6, (n, e)
        assert e[1] < 0.05 * e[0] or e[1] < 1e-9, (n, e)       # second order (100 a decade), with slack
    # the held form is not that derivative where UFO holds something fixed
    for n in ("sondes", "gnssro", "sfc_uv", "sfc[4]"):
        gap = np.linalg.norm(was[n] - want[n]) / np.linalg.norm(want[n])
        assert gap > 1e-4, (n, gap)


def test_dot_products(setup, trajectory):  # noqa: F811
    h2a, geom, _state, spaces, slots = setup
    rng = np.random.default_rng(2)
    terms = [HexObsTerm(geom, trajectory[0], spaces, linearisation="full"),
             HexObsTerm(geom, fgat.Trajectory(slots, trajectory, slots.midpoint), spaces, linearisation="full")]
    for t in terms:
        for seed in range(3):
            x, y = _dx(geom, 10 + seed), rng.standard_normal(t.d.size)
            assert h2a._dot_ok(float(np.dot(t.tl(x), y)), h2a._dot(x, t.ad(y))) < h2a.DOT_TOL
    # each slot its own increment (4DEnVar), the pressure from the balance
    keys = vc.slot_keys(vc.ANALYSIS_VARIABLES, slots.n)
    t = HexObsTerm(geom, envar.EnVarTrajectory(slots, trajectory), spaces, analysis_variables=keys,
                   linearisation="full")
    x = vc.join_slots([_dx(geom, 20 + k) for k in range(slots.n)])
    y = rng.standard_normal(t.d.size)
    assert h2a._dot_ok(float(np.dot(t.tl(x), y)), h2a._dot(x, t.ad(y))) < h2a.DOT_TOL


def test_a_model_that_carries_pressure_gives_it(setup, trajectory):  # noqa: F811
    h2a, geom, _state, spaces, slots = setup

    class Pressure:
        """Every slot's increment with its pressure, from the same balance add_incr uses."""

        def __init__(self, s):
            self.s = s
            self.b = vc.HydrostaticBalance(geom.zgrid, s[vc.T], s[vc.QV], s[vc.PS], s[vc.P])

        def tl(self, g):
            return {**g, vc.P: self.b.tl(g[vc.T], vc.q_to_w_tl(g[vc.SH], self.s[vc.SH]), g[vc.PS])[0]}

        def ad(self, a):
            zero = np.zeros_like(a[vc.T])
            dt, dqv, dps = self.b.ad(a[vc.P], zero, zero)
            return {vc.T: a[vc.T] + dt, vc.SH: a[vc.SH] + vc.q_to_w_ad(dqv, self.s[vc.SH]), vc.UZ: a[vc.UZ],
                    vc.UM: a[vc.UM], vc.PS: a[vc.PS] + dps}

    class Same:
        def tl(self, g):
            return g
        ad = tl

    t = fourd.HexFourDObsTerm(geom, slots, trajectory, spaces, start=Same(),
                              at_slots=[Pressure(s) for s in trajectory],
                              slot_variables=(*vc.ANALYSIS_VARIABLES, vc.P), linearisation="full")
    ref = fourd.HexFourDObsTerm(geom, slots, trajectory, spaces, linearisation="full")
    # an increment the full form would not read is refused, not dropped
    for name in ("eastward_wind_at_10m", vc.QV):
        with pytest.raises(fourd.FourDRefusal, match="would be lost"):
            fourd.HexFourDObsTerm(geom, slots, trajectory, spaces, start=Same(), at_slots=[Same()] * slots.n,
                                  slot_variables=(*vc.ANALYSIS_VARIABLES, name), linearisation="full")
    x, y = _dx(geom, 3), np.random.default_rng(4).standard_normal(t.d.size)
    np.testing.assert_allclose(t.tl(x), ref.tl(x), rtol=1e-12, atol=1e-12 * np.abs(ref.tl(x)).max())
    assert h2a._dot_ok(float(np.dot(t.tl(x), y)), h2a._dot(x, t.ad(y))) < h2a.DOT_TOL


def test_every_geoval_and_the_humidity_cut():
    from woof.hex.graded_mesh import graded_sphere_mesh

    mesh = graded_sphere_mesh(level=2, dtype=np.float64)
    nlev = vc.SH_CUT_LEVEL + 9
    n = mesh.arrays["latCell"].size
    zgrid = np.broadcast_to(np.linspace(0.0, 25000.0, nlev + 1), (n, nlev + 1)).copy()
    geom = HexVarGeometry.from_mesh(mesh, zgrid=zgrid)
    rng = np.random.default_rng(0)
    p = 101325.0 * np.exp(-geom.zmid / 7600.0)
    s = _model_state({vc.T: np.maximum(290.0 - 0.0065 * geom.zmid, 216.0), vc.P: p, vc.PS: p[:, 0] * 1.05,
                      vc.SH: np.where(geom.zmid < 600.0, -1e-3, 0.01 * np.exp(-geom.zmid / 6000.0) + 1e-3), vc.UZ: 9.0 + rng.standard_normal(p.shape),
                      vc.UM: rng.standard_normal(p.shape), "eastward_wind_at_10m": np.full(n, 5.0),
                      "northward_wind_at_10m": np.full(n, 1.0)})
    names = (vc.P, vc.T, vc.SH, vc.QV, vc.UZ, vc.UM, vc.PS, gvm.TV, gvm.FACT10, gvm.GEOMZ, gvm.SFC_GEOMZ,
             "eastward_wind_at_10m")
    at = BarycentricInterpolator.build(geom, rng.uniform(-80, 80, 40), rng.uniform(0, 360, 40))
    ok = at.valid
    assert ok.sum() > 30
    lgv = fulltl.FullLinearGetValues(geom, s, at, names)
    assert lgv.cut.any() and not lgv.cut.all()
    dx = _dx(geom, 5)
    h = 1e-3
    up, down = (gvm.get_values(geom, add_increment_state(geom, s, {k: f * h * v for k, v in dx.items()}), at, names)
                for f in (1, -1))
    tl = lgv.tl(dx)
    for g in names:
        fd = (up[g][ok] - down[g][ok]) / (2 * h)
        assert tl[g].shape == up[g].shape, g
        # differencing loses about eps |g| / h
        assert np.abs(tl[g][ok] - fd).max() <= 1e-6 * np.abs(fd).max() + 1e-12 * np.abs(up[g][ok]).max() / h, g
    y = {g: rng.standard_normal(v.shape) for g, v in tl.items()}
    lhs = sum(float(np.sum(tl[g][ok] * y[g][ok])) for g in names)
    back = lgv.ad(y, vc.ANALYSIS_VARIABLES)
    rhs = sum(float(np.sum(dx[k] * back[k])) for k in back)
    assert abs(lhs - rhs) <= 1e-13 * max(abs(lhs), abs(rhs), 1.0)
    with pytest.raises(gvm.GeoVaLsRefusal):
        fulltl.FullLinearGetValues(geom, s, at, ("not_a_field",))


def test_the_drivers_take_it(setup, trajectory):  # noqa: F811
    _h2a, geom, _state, spaces, slots = setup
    # fit each analysis to observations its own background can reach
    truth = [add_increment_state(geom, s, _dx(geom, 7)) for s in trajectory]
    made = HexObsTerm(geom, fgat.Trajectory(slots, truth, None), spaces)
    near = []
    for c, sp in zip(spaces, made.spaces):
        h = np.where(sp.hofx < 1e30, sp.hofx, np.nan)
        value = dict(c.obs.groups["ObsValue"], **{v: h[:, j] for j, v in enumerate(c.simulated)})
        near.append(dataclasses.replace(c, obs=dataclasses.replace(c.obs, groups={**c.obs.groups, "ObsValue": value})))
    for kind in fgat.KINDS:
        var = fgat.HexFGAT(geom, trajectory, _scaled_b(), near, slots=slots, kind=kind, linearisation="full")
        r = var.run((5,), tolerance=1e-8)
        assert r.loops[0].solve.cost[-1] < r.loops[0].evaluation.j, kind
        held = fgat.HexFGAT(geom, trajectory, _scaled_b(), near, slots=slots, kind=kind).run((5,), tolerance=1e-8)
        assert held.loops[0].evaluation.j == r.loops[0].evaluation.j                 # one nonlinear cost,
        assert abs(held.loops[0].solve.cost[-1] / r.loops[0].solve.cost[-1] - 1) > 1e-6, kind   # two quadratic ones
    one, held = (HexThreeDVar(geom, trajectory[0], _scaled_b(), near, linearisation=name).run((5,), tolerance=1e-8)
                 for name in ("full", "ufo"))
    assert one.final.j < one.loops[0].evaluation.j
    assert abs(held.loops[0].solve.cost[-1] / one.loops[0].solve.cost[-1] - 1) > 1e-6
    # 4DEnVar hands it to the same term
    seen = envar.HexEnVar4D(geom, trajectory, TimeDuplicatedB(_scaled_b(), slots.n), near, slots=slots,
                            linearisation="full")
    assert isinstance(seen._obs(seen.xb)[0].spaces[0].lin, fulltl.FullVertInterp)


def test_refusals(setup, trajectory):  # noqa: F811
    _h2a, geom, _state, spaces, _slots = setup
    with pytest.raises(OperatorRefusal, match="linearisation"):
        HexObsTerm(geom, trajectory[0], spaces, linearisation="exact")

    with pytest.raises(OperatorRefusal, match="mode exact"):
        HexObsTerm(geom, trajectory[0], spaces, mode="exact", linearisation="full")

    class Unknown:
        pass

    with pytest.raises(OperatorRefusal, match="Unknown has no full linear form"):
        fulltl.full_operator(Unknown())
