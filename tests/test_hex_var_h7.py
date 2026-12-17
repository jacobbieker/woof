"""woof.hex.var (H7): ensemble covariances for hex 3DEnVar.

OOPS's ``EnsembleCovariance`` (:class:`~woof.hex.var.ensemble.EnsembleB`) and WOOF-RDA's
``HybridEnsembleB`` (:class:`~woof.hex.var.ensemble.RdaEnsembleB`, the production ensemble B) on the
synthetic H2a mesh.  The ``RdaEnsembleB`` checks need WOOF-RDA; its device checks a GPU backend
(CUDA, or Metal through woof's CuPy facade).  The MPAS-JEDI parity lanes need the ``bump`` opt-in
for the localisation and are in tests/test_hex_var_h7_bump.py.
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import requires_gpu

from woof.hex.var import ensemble as ens
from woof.hex.var import varchange as vc

NMEM = 6


def _dot(a, b) -> float:
    return sum(float(np.dot(np.ravel(a[k]), np.ravel(b[k]))) for k in a)


@pytest.fixture(scope="module")
def setup():
    import tests.test_hex_var_h2a as h2a
    import tests.test_hex_var_h6 as h6

    geom = h2a.geom.__wrapped__()
    state = h6._model_state(h2a.state.__wrapped__(geom))
    spaces = h2a.spaces.__wrapped__()
    rng = np.random.default_rng(17)
    scale = {vc.T: 0.8, vc.SH: 4e-4, vc.UZ: 2.0, vc.UM: 2.0, vc.PS: 150.0}
    members = []
    for _ in range(NMEM):
        m = {}
        for v, s in scale.items():
            shape = state[v].shape
            # smooth in the horizontal: a few low-order patterns of latitude and longitude
            lat, lon = geom["latCell"], geom["lonCell"]
            pat = sum(rng.standard_normal() * np.cos(k * lat) * np.sin(k * lon + rng.uniform(0, 6.3))
                      for k in (1, 2, 3))
            f = pat if len(shape) == 1 else pat[:, None] * (1.0 + 0.2 * rng.standard_normal(shape[1]))[None, :]
            m[v] = state[v] + s * f
        members.append(m)
    return h2a, geom, state, spaces, members


def test_perturbations_follow_ens_mean():
    rng = np.random.default_rng(0)
    mem = [{vc.T: rng.standard_normal((5, 3)), vc.PS: rng.standard_normal(5)} for _ in range(3)]
    p = ens.perturbations(mem, (vc.T, vc.PS))
    mean = ((mem[0][vc.T] + mem[1][vc.T]) + mem[2][vc.T]) * (1.0 / 3.0)
    assert np.array_equal(p[1][vc.T], mem[1][vc.T] - mean)
    assert np.abs(sum(q[vc.PS] for q in p)).max() < 1e-14
    with pytest.raises(ens.EnsembleRefusal):
        ens.perturbations(mem[:1], (vc.T,))


class _ToyLoc:
    """A symmetric positive localisation coupling the variables, as ``duplicated`` does:
    L x = G (sum_v x_v) for every variable, G a Gaussian in cell distance (surface fields on the
    lowest level)."""

    def __init__(self, geom, length=0.5):
        xyz = ens.unit_xyz(geom["latCell"], geom["lonCell"])
        d2 = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)
        self.g = np.exp(-0.5 * d2 / length ** 2)
        self.variables = vc.ANALYSIS_VARIABLES

    def multiply(self, dx):
        nlev = dx[vc.T].shape[1]
        s = np.zeros((self.g.shape[0], nlev))
        for v in self.variables:
            a = np.asarray(dx[v])
            if a.ndim == 1:
                s[:, 0] += a
            else:
                s += a
        y = self.g @ s
        return {v: (y[:, 0].copy() if np.ndim(dx[v]) == 1 else y.copy()) for v in self.variables}


@pytest.mark.parametrize("localised", [False, True])
def test_ensemble_b_is_a_symmetric_covariance(setup, localised):
    h2a, geom, _state, _spaces, members = setup
    B = ens.EnsembleB(members, _ToyLoc(geom) if localised else None)
    rng = np.random.default_rng(4)
    x, y = h2a._increment(geom, rng), h2a._increment(geom, rng)
    bx, by = B.multiply(x), B.multiply(y)
    assert abs(_dot(bx, y) - _dot(x, by)) <= 1e-12 * abs(_dot(bx, y))
    assert _dot(bx, x) > 0.0
    if not localised:
        # the raw ensemble covariance: X X^T / (N - 1)
        p = ens.perturbations(members)
        w = [_dot(x, q) for q in p]
        for v in vc.ANALYSIS_VARIABLES:
            ref = sum(wi * q[v] for wi, q in zip(w, p)) / (NMEM - 1)
            assert np.allclose(bx[v], ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())
    # B^-1 is OOPS's GMRESR on B (10 iterations, tolerance 1e-3): B B^-1 b is close to b
    z = B.inverse_multiply(bx)
    r = B.multiply(z)
    assert np.sqrt(_dot({k: r[k] - bx[k] for k in r}, {k: r[k] - bx[k] for k in r})) < 0.1 * np.sqrt(_dot(bx, bx))


def test_ensemble_b_refuses():
    with pytest.raises(ens.EnsembleRefusal):
        ens.EnsembleB([{v: np.zeros(3) for v in vc.ANALYSIS_VARIABLES}])

    class Loc:
        variables = (vc.T,)

    with pytest.raises(ens.EnsembleRefusal, match="localisation covers"):
        ens.EnsembleB([{v: np.zeros(3) for v in vc.ANALYSIS_VARIABLES}] * 2, Loc())


def test_3denvar_reduces_the_cost(setup):
    from woof.hex.var.threedvar import HexThreeDVar

    _h2a, geom, state, spaces, members = setup
    B = ens.EnsembleB(members, _ToyLoc(geom))
    res = HexThreeDVar(geom, state, B, spaces).run((5, 5), tolerance=1e-10)
    assert res.final.j < res.loops[0].evaluation.j
    for lp in res.loops:
        assert lp.solve.cost[-1] <= lp.solve.cost[0]


# ---------------------------------------------------------------------------------------------
# WOOF-RDA's HybridEnsembleB (the production ensemble B)
# ---------------------------------------------------------------------------------------------
def _rda(setup, **kw):
    pytest.importorskip("woof_rda.engines.global_4dvar.balanced_hybrid_b")
    _h2a, geom, _state, _spaces, members = setup
    xyz = ens.unit_xyz(geom["latCell"], geom["lonCell"])
    return ens.RdaEnsembleB(xyz, members, n_loc_nodes=80, L_h_km=2500.0, L_v_levels=3.0, **kw)


def test_rda_ensemble_b_is_hybrid_ensemble_b(setup):
    h2a, geom = setup[0], setup[1]
    B = _rda(setup, device=False)
    rng = np.random.default_rng(8)
    x = h2a._increment(geom, rng)
    v = rng.standard_normal(B.control_size)
    sv, stx = B.sqrt(v), B.sqrt_ad(x)
    # S^T is S's adjoint
    assert abs(_dot(sv, x) - float(np.dot(v, stx))) <= 1e-12 * abs(float(np.dot(v, stx)))
    # and both are HybridEnsembleB's own, through the variable and layout map
    ref = B.hb.forward(v)
    assert np.array_equal(sv[vc.T], ref["T"].T) and np.array_equal(sv[vc.PS], ref["p_sfc"])
    assert np.array_equal(sv[vc.SH], ref["qv"].T)
    assert np.array_equal(stx, B.hb.adjoint({ens.RDA_KEYS[k]: (a if k in vc.SURFACE else a.T) for k, a in x.items()}))
    bx = B.multiply(x)
    y = h2a._increment(geom, rng)
    assert abs(_dot(bx, y) - _dot(x, B.multiply(y))) <= 1e-12 * abs(_dot(bx, y))


def test_rda_ensemble_b_refuses(setup):
    pytest.importorskip("woof_rda.engines.global_4dvar.balanced_hybrid_b")
    _h2a, geom, _state, _spaces, members = setup
    xyz = ens.unit_xyz(geom["latCell"], geom["lonCell"])
    with pytest.raises(ens.EnsembleRefusal, match="covers exactly"):
        ens.RdaEnsembleB(xyz, members, variables=(vc.T, vc.PS), device=False)
    with pytest.raises(ens.EnsembleRefusal, match="2 members"):
        ens.RdaEnsembleB(xyz, members[:1], device=False)


def test_3denvar_with_rda_ensemble_b(setup):
    from woof.hex.var.threedvar import HexThreeDVar

    _h2a, geom, state, spaces, _members = setup
    res = HexThreeDVar(geom, state, _rda(setup, device=False), spaces).run((5, 5), tolerance=1e-10)
    assert res.final.j < res.loops[0].evaluation.j


@requires_gpu
def test_rda_ensemble_b_on_the_device(setup):
    """S and S^T through CuPy (CUDA, or Metal through the facade) in float32 against RDA's
    binary64, and the device pair's own adjointness."""
    h2a, geom = setup[0], setup[1]
    host, dev = _rda(setup, device=False), _rda(setup)
    rng = np.random.default_rng(9)
    x = h2a._increment(geom, rng)
    v = rng.standard_normal(host.control_size)
    sv, ref = dev.sqrt(v), host.sqrt(v)
    for k in ref:
        assert np.abs(sv[k] - ref[k]).max() <= 1e-5 * np.abs(ref[k]).max(), k
    stx, ref_t = dev.sqrt_ad(x), host.sqrt_ad(x)
    assert np.abs(stx - ref_t).max() <= 1e-5 * np.abs(ref_t).max()
    assert abs(_dot(sv, x) - float(np.dot(v, stx))) <= 1e-5 * abs(float(np.dot(v, ref_t)))


@requires_gpu
def test_3denvar_with_rda_ensemble_b_on_the_device(setup):
    """The production path: 3DEnVar with S and S^T on the GPU (float32) ends where the binary64
    host run does, to float32 rounding."""
    from woof.hex.var.threedvar import HexThreeDVar

    _h2a, geom, state, spaces, _members = setup
    ref = HexThreeDVar(geom, state, _rda(setup, device=False), spaces).run((5, 5), tolerance=1e-10)
    got = HexThreeDVar(geom, state, _rda(setup), spaces).run((5, 5), tolerance=1e-10)
    assert got.final.j == pytest.approx(ref.final.j, rel=1e-4)
    for v in got.loops[0].dx:
        a, b = got.loops[0].dx[v], ref.loops[0].dx[v]
        assert np.abs(a - b).max() <= 1e-3 * np.abs(b).max(), v


# ---------------------------------------------------------------------------------------------
# H7b: 4DEnVar (a time-slot axis on the ensemble B, per-slot increments and backgrounds)
# ---------------------------------------------------------------------------------------------
NSLOT = 3


@pytest.fixture(scope="module")
def setup4d(setup):
    import dataclasses

    import tests.test_hex_var_h6 as h6
    from woof.hex.var.fgat import Slots

    h2a, geom, state, spaces, members = setup
    rng = np.random.default_rng(23)
    t0, window = h6.T0, 21600
    timed = []
    for c in spaces:
        n = c.obs.n_locs
        timed.append(dataclasses.replace(c, obs=dataclasses.replace(c.obs, times=t0 + rng.integers(1, window + 1, n))))
    slots = Slots.make(t0, t0 + window, window // (NSLOT - 1))
    states = [h6._model_state(s) for s in h6._slot_states(state, NSLOT)]
    members4d = [[{v: m[v] * (1.0 + 0.01 * k) + 0.001 * k for v in m} for k in range(NSLOT)] for m in members]
    return h2a, geom, states, timed, members4d, slots


def _increment4d(h2a, geom, rng):
    return vc.join_slots([h2a._increment(geom, rng) for _ in range(NSLOT)])


def test_slot_keys_round_trip():
    parts = [{vc.T: np.full(2, k), vc.PS: np.full(1, -k)} for k in range(12)]
    d = vc.join_slots(parts)
    assert vc.slot_keys((vc.T, vc.PS), 2) == ("air_temperature@0", "air_pressure_at_surface@0",
                                              "air_temperature@1", "air_pressure_at_surface@1")
    back = vc.split_slots(d, 12)
    assert all(np.array_equal(back[k][v], parts[k][v]) for k in range(12) for v in parts[k])
    assert vc.is_surface("air_pressure_at_surface@3") and not vc.is_surface("air_temperature@3")
    assert vc.slot_of(d, 1).keys() == {vc.T, vc.PS}


@pytest.mark.parametrize("localised", [False, True])
def test_4d_ensemble_b(setup4d, localised):
    h2a, geom, _states, _spaces, members4d, _slots = setup4d
    loc = _ToyLoc(geom) if localised else None
    B = ens.EnsembleB(members4d, loc)
    assert B.n_slots == NSLOT and B.variables == vc.slot_keys(vc.ANALYSIS_VARIABLES, NSLOT)
    rng = np.random.default_rng(31)
    x, y = _increment4d(h2a, geom, rng), _increment4d(h2a, geom, rng)
    bx, by = B.multiply(x), B.multiply(y)
    assert abs(_dot(bx, y) - _dot(x, by)) <= 1e-12 * abs(_dot(bx, y))
    assert _dot(bx, x) > 0.0
    # (B dx)_t = 1/(N-1) sum_m x'_{m,t} o L(sum_s x'_{m,s} o dx_s), perturbations from each slot's mean
    perts = [ens.perturbations([m[k] for m in members4d]) for k in range(NSLOT)]
    xs = vc.split_slots(x, NSLOT)
    for k in range(NSLOT):
        want = {v: 0.0 for v in vc.ANALYSIS_VARIABLES}
        for j in range(len(members4d)):
            s = {v: sum(perts[t][j][v] * xs[t][v] for t in range(NSLOT)) for v in vc.ANALYSIS_VARIABLES}
            if loc is not None:
                s = loc.multiply(s)
                for v in vc.ANALYSIS_VARIABLES:
                    want[v] = want[v] + s[v] * perts[k][j][v]
            else:
                w = sum(float(np.dot(np.ravel(s[v]), np.ones(np.size(s[v])))) for v in s)
                for v in vc.ANALYSIS_VARIABLES:
                    want[v] = want[v] + w * perts[k][j][v]
        for v in vc.ANALYSIS_VARIABLES:
            ref = want[v] / (NMEM - 1)
            got = bx[vc.slot_key(v, k)]
            assert np.allclose(got, ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max()), (k, v)


def test_4d_ensemble_b_refuses(setup4d):
    _h2a, _geom, _states, _spaces, members4d, _slots = setup4d
    with pytest.raises(ens.EnsembleRefusal, match="mix"):
        ens.EnsembleB([members4d[0], members4d[1][0]])
    with pytest.raises(ens.EnsembleRefusal, match="same"):
        ens.EnsembleB([members4d[0], members4d[1][:2]])


def test_4denvar_obs_see_their_slot_increment(setup4d):
    """Each observation's linear H sees its own slot's dx, about its own slot's state, and the
    4D adjoint is the transpose."""
    from woof.hex.var.envar import EnVarTrajectory
    from woof.hex.var.obs import HexObsTerm

    h2a, geom, states, spaces, _members4d, slots = setup4d
    keys = vc.slot_keys(vc.ANALYSIS_VARIABLES, NSLOT)
    t = HexObsTerm(geom, EnVarTrajectory(slots, states), spaces, analysis_variables=keys)
    rng = np.random.default_rng(37)
    x = _increment4d(h2a, geom, rng)
    tl = t.tl(x)
    for k in range(NSLOT):
        ref = HexObsTerm(geom, states[k], spaces)
        rtl = ref.tl(vc.slot_of(x, k))
        for sp, a, b in zip(spaces, t.offsets[:-1], t.offsets[1:]):
            rows = np.repeat(slots.slot_of(sp.obs.times) == k, len(sp.simulated))
            assert np.array_equal(tl[a:b][rows], rtl[a:b][rows]), (k, sp.obs.name)
    for _ in range(3):
        x = _increment4d(h2a, geom, rng)
        y = rng.standard_normal(t.d.size)
        ad = t.ad(y)
        assert set(ad) == set(keys)
        assert h2a._dot_ok(float(np.dot(t.tl(x), y)), h2a._dot(x, ad)) < h2a.DOT_TOL


def test_4denvar_reduces_the_cost_and_updates_every_slot(setup4d):
    from woof.hex.var.envar import EnVarRefusal, HexEnVar4D

    _h2a, geom, states, spaces, members4d, slots = setup4d
    B = ens.EnsembleB(members4d, _ToyLoc(geom))
    var = HexEnVar4D(geom, states, B, spaces, slots=slots)
    res = var.run((5, 5), tolerance=1e-10)
    assert res.final.j < res.loops[0].evaluation.j
    xa, xb = var.slot_states(res.state), var.slot_states(var.xb)
    for k in range(NSLOT):
        assert np.abs(xa[k][vc.T] - xb[k][vc.T]).max() > 0.0, k
    with pytest.raises(EnVarRefusal):
        HexEnVar4D(geom, states[:2], B, spaces, slots=slots)


def test_4d_rda_ensemble_b(setup4d):
    pytest.importorskip("woof_rda.engines.global_4dvar.balanced_hybrid_b")
    h2a, geom, _states, _spaces, members4d, _slots = setup4d
    xyz = ens.unit_xyz(geom["latCell"], geom["lonCell"])
    B = ens.RdaEnsembleB(xyz, members4d, n_loc_nodes=80, L_h_km=2500.0, L_v_levels=3.0, device=False)
    assert B.variables == vc.slot_keys(vc.ANALYSIS_VARIABLES, NSLOT)
    rng = np.random.default_rng(41)
    x = _increment4d(h2a, geom, rng)
    v = rng.standard_normal(B.control_size)
    sv, stx = B.sqrt(v), B.sqrt_ad(x)
    assert abs(_dot(sv, x) - float(np.dot(v, stx))) <= 1e-12 * abs(float(np.dot(v, stx)))
    # one control vector for the window; each slot's increment from that slot's perturbations
    for k in range(NSLOT):
        one = ens.RdaEnsembleB(xyz, [m[k] for m in members4d], n_loc_nodes=80, L_h_km=2500.0, L_v_levels=3.0,
                               device=False)
        ref = one.sqrt(v)
        for name in vc.ANALYSIS_VARIABLES:
            assert np.allclose(sv[vc.slot_key(name, k)], ref[name], rtol=1e-12, atol=1e-14), (k, name)


@requires_gpu
def test_4d_rda_ensemble_b_on_the_device(setup4d):
    pytest.importorskip("woof_rda.engines.global_4dvar.balanced_hybrid_b")
    h2a, geom, _states, _spaces, members4d, _slots = setup4d
    xyz = ens.unit_xyz(geom["latCell"], geom["lonCell"])
    kw = dict(n_loc_nodes=80, L_h_km=2500.0, L_v_levels=3.0)
    host, dev = ens.RdaEnsembleB(xyz, members4d, device=False, **kw), ens.RdaEnsembleB(xyz, members4d, **kw)
    rng = np.random.default_rng(43)
    x = _increment4d(h2a, geom, rng)
    v = rng.standard_normal(host.control_size)
    sv, ref = dev.sqrt(v), host.sqrt(v)
    for k in ref:
        assert np.abs(sv[k] - ref[k]).max() <= 1e-5 * np.abs(ref[k]).max(), k
    stx, ref_t = dev.sqrt_ad(x), host.sqrt_ad(x)
    assert np.abs(stx - ref_t).max() <= 1e-5 * np.abs(ref_t).max()
<<<<<<< HEAD


# ---------------------------------------------------------------------------------------------
# H7c: hybrid covariances (static + ensemble)
# ---------------------------------------------------------------------------------------------
class _Diag:
    """A diagonal static B (variance per variable)."""

    def __init__(self, variables=vc.ANALYSIS_VARIABLES, scale=None):
        self.variables = tuple(variables)
        self.scale = scale or {vc.T: 0.5, vc.SH: 1e-7, vc.UZ: 2.0, vc.UM: 2.0, vc.PS: 1e4}

    def multiply(self, dx):
        return {v: np.asarray(dx[v]) * self.scale[vc.base_name(v)] for v in self.variables}

    def inverse_multiply(self, dx):
        return {v: np.asarray(dx[v]) / self.scale[vc.base_name(v)] for v in self.variables}


def test_hybrid_b_is_the_weighted_sum(setup):
    from woof.hex.var.hybrid import HybridB, HybridRefusal

    h2a, geom, _state, _spaces, members = setup
    Bs, Be = _Diag(), ens.EnsembleB(members, _ToyLoc(geom))
    B = HybridB([(0.3, Bs), (0.7, Be)])
    rng = np.random.default_rng(51)
    x, y = h2a._increment(geom, rng), h2a._increment(geom, rng)
    bx, sx, ex = B.multiply(x), Bs.multiply(x), Be.multiply(x)
    for v in vc.ANALYSIS_VARIABLES:
        assert np.array_equal(bx[v], (np.zeros_like(sx[v]) + sx[v] * 0.3) + ex[v] * 0.7), v
    assert abs(_dot(bx, y) - _dot(x, B.multiply(y))) <= 1e-12 * abs(_dot(bx, y))
    with pytest.raises(HybridRefusal, match="covers"):
        HybridB([(0.5, Bs), (0.5, _Diag((vc.T,)))])
    with pytest.raises(HybridRefusal, match="non-negative"):
        HybridB([(-0.5, Bs)])


class _OuterNicas:
    """A NicasB-shaped static B: a StdDev outer block around a toy central correlation."""

    def __init__(self, geom):
        from woof.hex.var.bmatrix import StdDevBlock

        rng = np.random.default_rng(53)
        n = geom.n_cells
        sd = {v: 1.0 + rng.random(n if v in vc.SURFACE else (n, 12)) for v in vc.ANALYSIS_VARIABLES}
        self.outer = [StdDevBlock(sd)]
        self.nicas = _ToyLoc(geom)
        self.variables = vc.ANALYSIS_VARIABLES

    def multiply(self, dx):
        x = self.outer[0].multiply_ad(dx)
        return self.outer[0].multiply(self.nicas.multiply(x))


def test_time_duplicated_b(setup4d):
    from woof.hex.var.hybrid import HybridRefusal, TimeDuplicatedB

    h2a, geom, _states, _spaces, _members4d, _slots = setup4d
    S = _OuterNicas(geom)
    B = TimeDuplicatedB(S, NSLOT)
    assert B.variables == vc.slot_keys(vc.ANALYSIS_VARIABLES, NSLOT)
    rng = np.random.default_rng(57)
    x, y = _increment4d(h2a, geom, rng), _increment4d(h2a, geom, rng)
    bx = B.multiply(x)
    # every slot: O C (sum_s O^T x_s)
    xs = vc.split_slots(x, NSLOT)
    sd = S.outer[0].stddev
    want = S.outer[0].multiply(S.nicas.multiply({v: sum(xs[k][v] * sd[v] for k in range(NSLOT))
                                                 for v in vc.ANALYSIS_VARIABLES}))
    for k in range(NSLOT):
        for v in vc.ANALYSIS_VARIABLES:
            assert np.allclose(bx[vc.slot_key(v, k)], want[v], rtol=1e-12, atol=1e-12 * np.abs(want[v]).max())
    assert abs(_dot(bx, y) - _dot(x, B.multiply(y))) <= 1e-12 * abs(_dot(bx, y))
    # a B without outer blocks is the central block itself
    d = TimeDuplicatedB(_Diag(), NSLOT).multiply(x)
    assert np.array_equal(d[vc.slot_key(vc.T, 2)], ((xs[0][vc.T] + xs[1][vc.T]) + xs[2][vc.T]) * 0.5)
    with pytest.raises(HybridRefusal, match="3D"):
        TimeDuplicatedB(B, 2)


def test_3d_and_4d_hybrid_reduce_the_cost(setup, setup4d):
    from woof.hex.var.envar import HexEnVar4D
    from woof.hex.var.hybrid import HybridB, TimeDuplicatedB
    from woof.hex.var.threedvar import HexThreeDVar

    _h2a, geom, state, spaces, members = setup
    B = HybridB([(0.5, _Diag()), (0.5, ens.EnsembleB(members, _ToyLoc(geom)))])
    res = HexThreeDVar(geom, state, B, spaces).run((5, 5), tolerance=1e-10)
    assert res.final.j < res.loops[0].evaluation.j
    _h2a, geom, states, spaces4, members4d, slots = setup4d
    B4 = HybridB([(0.5, TimeDuplicatedB(_OuterNicas(geom), NSLOT)), (0.5, ens.EnsembleB(members4d, _ToyLoc(geom)))])
    res4 = HexEnVar4D(geom, states, B4, spaces4, slots=slots).run((5, 5), tolerance=1e-10)
    assert res4.final.j < res4.loops[0].evaluation.j


def test_rda_hybrid_b(setup4d):
    """The production hybrid: (1 - beta) static + beta RdaEnsembleB, the static duplicated in time
    for a 4D ensemble."""
    pytest.importorskip("woof_rda.engines.global_4dvar.balanced_hybrid_b")
    from woof.hex.var.hybrid import HybridRefusal, TimeDuplicatedB, rda_hybrid_b

    h2a, geom, _states, _spaces, members4d, _slots = setup4d
    xyz = ens.unit_xyz(geom["latCell"], geom["lonCell"])
    Be = ens.RdaEnsembleB(xyz, members4d, n_loc_nodes=80, L_h_km=2500.0, L_v_levels=3.0, device=False)
    B = rda_hybrid_b(_Diag(), Be, beta_ens=0.25)
    assert B.weights == (0.75, 0.25) and isinstance(B.components[0][1], TimeDuplicatedB)
    rng = np.random.default_rng(59)
    x, y = _increment4d(h2a, geom, rng), _increment4d(h2a, geom, rng)
    assert abs(_dot(B.multiply(x), y) - _dot(x, B.multiply(y))) <= 1e-12 * abs(_dot(B.multiply(x), y))
    with pytest.raises(HybridRefusal, match="beta_ens"):
        rda_hybrid_b(_Diag(), Be, beta_ens=1.5)
=======
>>>>>>> origin/main
