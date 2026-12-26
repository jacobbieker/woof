"""woof.hex.var.fourd: the 4D-Var observation term on hex, H'_k M'_k at every slot.

MPAS-JEDI has no tangent-linear MPAS, so only the identity model has an external reference (its
``4dfgat`` ctest, through :class:`~woof.hex.var.fgat.HexFGAT`'s term, tests/test_hex_var_h6.py).
Other models are gated by dot products and against each slot's own 3D-Var term.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from woof.hex.var import fgat, fourd
from woof.hex.var import varchange as vc
from woof.hex.var.obs import HexObsTerm
from tests.test_hex_var_h6 import T0, WINDOW, _rel, _slot_states, setup  # noqa: F401  (a fixture)


class Coupled:
    """A linear model that mixes cells, levels and variables, so a wrong slot or order shows."""

    def __init__(self, geom, seed=0):
        self.nbr = geom["cellsOnEdge"]
        self.c = 0.05 + 0.01 * np.random.default_rng(seed).random(4)

    def step(self, g):
        a, b = self.nbr[:, 0], self.nbr[:, 1]
        out = {}
        for i, (k, v) in enumerate(g.items()):
            f = self.c[i % 4] * (v[b] - v[a])
            o = v.copy()
            np.add.at(o, a, f)
            np.add.at(o, b, -f)
            out[k] = o
        out["x"] = out["x"] + self.c[0] * g["y"]
        out["y"] = out["y"] - self.c[1] * np.roll(g["x"], 1, axis=1)
        return out

    def step_ad(self, g):
        g = {k: v.copy() for k, v in g.items()}
        x = g["x"] - self.c[1] * np.roll(g["y"], -1, axis=1)
        y = g["y"] + self.c[0] * g["x"]
        a, b = self.nbr[:, 0], self.nbr[:, 1]
        out = {}
        for i, (k, v) in enumerate(g.items()):
            f = self.c[i % 4] * (v[a] - v[b])
            o = v.copy()
            np.add.at(o, b, f)
            np.add.at(o, a, -f)
            out[k] = o
        out["x"] = out["x"] + (x - g["x"])
        out["y"] = out["y"] + (y - g["y"])
        return out

    def tl(self, g0, nslots):
        out = [dict(g0)]
        for _ in range(nslots - 1):
            out.append(self.step(out[-1]))
        return out

    def ad(self, forcings):
        a = None
        for f in reversed(list(forcings)):
            a = None if a is None else self.step_ad(a)
            if f:
                a = dict(f) if a is None else {k: a[k] + f[k] for k in a}
        return a or {}


class ToModel:
    """x = T + 200 sh, y = u - v, z = v, s = ps."""

    def tl(self, d):
        return {"x": d[vc.T] + 200.0 * d[vc.SH], "y": d[vc.UZ] - d[vc.UM], "z": d[vc.UM], "s": d[vc.PS]}

    def ad(self, a):
        return {vc.T: a["x"], vc.SH: 200.0 * a["x"], vc.UZ: a["y"], vc.UM: a["z"] - a["y"], vc.PS: a["s"]}


class ToAnalysis:
    """A slot's change, different in every slot, giving pressure as well."""

    def __init__(self, k):
        self.a = 1.0 + 0.1 * k

    def tl(self, g):
        return {vc.T: self.a * g["x"], vc.SH: 1e-3 * g["x"], vc.UZ: g["y"] + g["z"], vc.UM: g["z"],
                vc.PS: g["s"], vc.P: self.a * g["s"][:, None] + g["x"]}

    def ad(self, a):
        return {"x": self.a * a[vc.T] + 1e-3 * a[vc.SH] + a[vc.P], "y": a[vc.UZ], "z": a[vc.UZ] + a[vc.UM],
                "s": a[vc.PS] + self.a * a[vc.P].sum(axis=1)}


def test_the_identity_is_the_4dfgat_term(setup):  # noqa: F811
    h2a, geom, state, spaces, slots = setup
    states = _slot_states(state, slots.n)
    ref = HexObsTerm(geom, fgat.Trajectory(slots, states, None), spaces)
    t = fourd.HexFourDObsTerm(geom, slots, states, spaces)
    for a in ("d", "err", "err_obs", "mask", "hofx"):
        assert np.array_equal(getattr(t, a), getattr(ref, a)), a
    assert t.names == ref.names and t.jo_nonlinear() == ref.jo_nonlinear()
    rng = np.random.default_rng(1)
    x, y = h2a._increment(geom, rng), rng.standard_normal(ref.d.size)
    assert np.array_equal(t.tl(x), ref.tl(x))
    ad, want = t.ad(y), ref.ad(y)
    for k in want:   # the same sums, slot by slot instead of obs space by obs space
        assert _rel(ad[k], want[k]) < 1e-13, k


def _term(setup, **kw):  # noqa: F811
    _h2a, geom, state, spaces, slots = setup
    return fourd.HexFourDObsTerm(
        geom, slots, _slot_states(state, slots.n), spaces, model=Coupled(geom), start=ToModel(),
        at_slots=[ToAnalysis(k) for k in range(slots.n)],
        slot_variables=(*vc.ANALYSIS_VARIABLES, vc.P), **kw)


def test_dot_product_through_a_coupled_model(setup):  # noqa: F811
    h2a, geom, _state, _spaces, _slots = setup
    t = _term(setup)
    rng = np.random.default_rng(3)
    for _ in range(3):
        x, y = h2a._increment(geom, rng), rng.standard_normal(t.d.size)
        assert h2a._dot_ok(float(np.dot(t.tl(x), y)), h2a._dot(x, t.ad(y))) < h2a.DOT_TOL


def test_each_observation_sees_its_slots_increment(setup):  # noqa: F811
    h2a, geom, state, spaces, slots = setup
    t = _term(setup)
    x = h2a._increment(geom, np.random.default_rng(6))
    got = t.tl(x)
    gs = Coupled(geom).tl(ToModel().tl(x), slots.n)
    states = _slot_states(state, slots.n)
    for k in range(slots.n):
        one = HexObsTerm(geom, states[k], spaces, analysis_variables=t.slot_variables).tl(ToAnalysis(k).tl(gs[k]))
        for sp, a, b in zip(spaces, t.offsets[:-1], t.offsets[1:]):
            rows = np.repeat(slots.slot_of(sp.obs.times) == k, len(sp.simulated))
            assert np.array_equal(got[a:b][rows], one[a:b][rows]), (k, sp.obs.name)


def test_an_unobserved_slot_needs_no_transfer(setup):  # noqa: F811
    h2a, geom, state, spaces, slots = setup

    class Never:
        def tl(self, g):
            raise AssertionError("an unobserved slot was transferred")
        ad = tl

    obs = [dataclasses.replace(c, obs=dataclasses.replace(c.obs, times=np.full(c.obs.n_locs, slots.times[3])))
           for c in spaces]
    t = fourd.HexFourDObsTerm(geom, slots, _slot_states(state, slots.n), obs, model=Coupled(geom), start=ToModel(),
                              at_slots=[ToAnalysis(k) if k == 3 else Never() for k in range(slots.n)],
                              slot_variables=(*vc.ANALYSIS_VARIABLES, vc.P))
    assert t.observed == [3]
    rng = np.random.default_rng(8)
    x, y = h2a._increment(geom, rng), rng.standard_normal(t.d.size)
    assert h2a._dot_ok(float(np.dot(t.tl(x), y)), h2a._dot(x, t.ad(y))) < h2a.DOT_TOL
    late = [dataclasses.replace(c, obs=dataclasses.replace(c.obs, times=np.full(c.obs.n_locs, T0 + WINDOW + 9)))
            for c in spaces]
    none = fourd.HexFourDObsTerm(geom, slots, _slot_states(state, slots.n), late, model=Coupled(geom),
                                 start=ToModel(), at_slots=[Never()] * slots.n)
    assert not none.mask.any() and not none.tl(x).any()
    assert all(not v.any() for v in none.ad(y).values())


def test_refusals(setup):  # noqa: F811
    _h2a, geom, state, spaces, slots = setup
    states = _slot_states(state, slots.n)
    with pytest.raises(fourd.FourDRefusal, match="both transfers"):
        fourd.HexFourDObsTerm(geom, slots, states, spaces, start=ToModel())
    with pytest.raises(fourd.FourDRefusal, match="slot transfers"):
        fourd.HexFourDObsTerm(geom, slots, states, spaces, start=ToModel(), at_slots=[ToAnalysis(0)])
    with pytest.raises(fourd.FourDRefusal, match="needs them"):
        fourd.HexFourDObsTerm(geom, slots, states, spaces, slot_variables=(vc.T,))
    with pytest.raises(fgat.FgatRefusal, match="trajectory states"):
        fourd.HexFourDObsTerm(geom, slots, states[:-1], spaces)

    class Short:
        def tl(self, g0, nslots):
            return [g0]

    change = [ToAnalysis(k) for k in range(slots.n)]
    for names in (None, (*vc.ANALYSIS_VARIABLES, vc.P, vc.RHO)):   # an undeclared field, a missing one
        t = fourd.HexFourDObsTerm(geom, slots, states, spaces, start=ToModel(), at_slots=change, slot_variables=names)
        with pytest.raises(fourd.FourDRefusal, match="not the slot variables"):
            t.tl({})
    t = fourd.HexFourDObsTerm(geom, slots, states, spaces, model=Short())
    with pytest.raises(fourd.FourDRefusal, match="gave 1 slots"):
        t.tl({})
