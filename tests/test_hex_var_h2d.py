"""woof.hex.var (H2d): ``RdaSurface``, WOOF-RDA's global surface observation operator in hex 3-D-Var (opt-in).

Synthetic mesh, CPU.  The operator is RDA's, not MPAS-JEDI's, so the gate is parity with RDA's own
``_CompiledSurfaceOp``: obs at cell centres, so the hex interpolation is the cell value, and RDA's
k-NN with ``k_nn=1`` is too.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from woof.hex.var import geovals as gvm
from woof.hex.var import ufo
from woof.hex.var import varchange as vc
from woof.hex.var.geometry import HexVarGeometry
from woof.hex.var.interp import MISSING
from woof.hex.var.ioda import ObsSpace
from woof.hex.var.obs import HexObsTerm, ObsSpaceConfig

NLEV = 5
SIM = ["stationPressure", "airTemperature", "specificHumidity", "windEastward", "windNorthward"]
RDA_OF = {"stationPressure": "p_sfc", "airTemperature": "T", "specificHumidity": "qv",
          "windEastward": "u", "windNorthward": "v"}
STATE_OF = {"p_sfc": vc.PS, "T": vc.T, "qv": vc.SH, "u": vc.UZ, "v": vc.UM}
TOL = 1e-12


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


@pytest.fixture(scope="module")
def geom() -> HexVarGeometry:
    from woof.hex.graded_mesh import graded_sphere_mesh

    mesh = graded_sphere_mesh(level=2, dtype=np.float64)
    lat, lon = mesh.arrays["latCell"], mesh.arrays["lonCell"]
    terrain = 1500.0 * np.maximum(0.0, np.cos(3 * lat) * np.sin(2 * lon))
    eta = np.linspace(0.0, 1.0, NLEV + 1) ** 1.3
    zgrid = terrain[:, None] + eta[None, :] * (20000.0 - terrain[:, None])
    return HexVarGeometry.from_mesh(mesh, zgrid=zgrid)


def _state(geom, rich: bool) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    zmid, lat = geom.zmid, geom["latCell"][:, None]
    p = 101325.0 * np.exp(-zmid / 7600.0) * (1.0 + 0.01 * np.cos(lat))
    t = np.maximum(288.0 - 0.0065 * zmid, 216.0) + 5.0 * np.cos(lat)
    sh = 0.012 * np.exp(-zmid / 2200.0) * (1.0 + 0.3 * rng.random(zmid.shape))
    u, v = 10.0 * rng.standard_normal(zmid.shape), 10.0 * rng.standard_normal(zmid.shape)
    s = {vc.T: t, vc.SH: sh, vc.P: p, vc.UZ: u, vc.UM: v, vc.PS: p[:, 0] * 1.003}
    if rich:
        s["eastward_wind_at_10m"] = 0.7 * u[:, 0] + 0.1
        s["northward_wind_at_10m"] = 0.7 * v[:, 0] - 0.1
        s["air_temperature_at_2m"] = t[:, 0] + rng.uniform(-6.0, 6.0, t.shape[0])
        s[gvm.Q2] = sh[:, 0] * rng.uniform(0.7, 1.3, t.shape[0])
        s[gvm.XLAND] = rng.integers(1, 3, t.shape[0]).astype(np.float64)
    return s


def _obs(geom, state, idx=None, n=40, seed=3, tight=False) -> ObsSpace:
    """Surface obs near the background: at the cells ``idx`` (centres) or at random places."""

    rng = np.random.default_rng(seed)
    if idx is None:
        lat, lon = rng.uniform(-80.0, 80.0, n), rng.uniform(0.0, 360.0, n)
        cells = np.argmin(((np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
                                      np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
                                      np.sin(np.radians(lat))], 1)[:, None, :]
                            - _xyz(geom)[None]) ** 2).sum(-1), axis=1)
    else:
        cells = np.asarray(idx)
        n = cells.size
        lat, lon = np.degrees(geom["latCell"][cells]), np.degrees(geom["lonCell"][cells])
    elev = geom.zgrid[cells, 0] + rng.uniform(-200.0, 400.0, n)
    center = {"stationPressure": state[vc.PS][cells] * 0.99, "airTemperature": state[vc.T][cells, 0],
              "specificHumidity": state[vc.SH][cells, 0], "windEastward": state[vc.UZ][cells, 0],
              "windNorthward": state[vc.UM][cells, 0]}
    sig = {"stationPressure": 100.0, "airTemperature": 1.0, "specificHumidity": 5e-4, "windEastward": 2.0,
           "windNorthward": 2.0}
    value = {v: center[v] + sig[v] * rng.standard_normal(n) * (6.0 if tight else 1.0) for v in SIM}
    error = {v: np.full(n, sig[v]) for v in SIM}
    return ObsSpace(name="sfc", groups={"MetaData": {"latitude": lat, "longitude": lon, "stationElevation": elev},
                                        "ObsValue": value, "ObsError": error}, n_locs_file=n,
                    keep=np.ones(n, dtype=bool))


def _xyz(geom):
    la, lo = geom["latCell"], geom["lonCell"]
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)


def _increment(geom, seed):
    rng = np.random.default_rng(seed)
    return {k: rng.standard_normal(geom.n_cells if k in vc.SURFACE else (geom.n_cells, NLEV))
            for k in vc.ANALYSIS_VARIABLES}


# ---------------------------------------------------------------------------------------------
# (a) parity with RDA's operator
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rich", [True, False])
@pytest.mark.parametrize("sigma", [8.0, 3.0, 0.0])
def test_parity_with_rda(geom, rich, sigma):
    pytest.importorskip("woof_rda")
    from woof_rda.engines.global_4dvar.global_obs_ops import SurfaceObsSet, _CompiledSurfaceOp
    from woof_rda.engines.global_4dvar.gfs17_window_adapter import latlon_to_unit_xyz

    state = _state(geom, rich)
    cells = np.random.default_rng(1).choice(geom.n_cells, 30, replace=False)
    obs = _obs(geom, state, cells, tight=True)
    n, nv = cells.size, len(SIM)
    cfg = ObsSpaceConfig(obs, SIM, {"name": "RdaSurface", "gross check sigma": sigma})
    term = HexObsTerm(geom, state, [cfg])
    s = term.spaces[0]

    var_name = np.repeat([RDA_OF[v] for v in SIM], n)
    lat, lon = (np.degrees(geom[k][cells]) for k in ("latCell", "lonCell"))
    sset = SurfaceObsSet(lat_deg=np.tile(lat, nv), lon_deg=np.tile(lon, nv),
                         elev_m=np.tile(obs.get("MetaData", "stationElevation"), nv), var_name=var_name,
                         obs_val=np.concatenate([obs.get("ObsValue", v) for v in SIM]),
                         sigma=np.concatenate([obs.get("ObsError", v) for v in SIM]), gross_check_sigma=sigma)
    xyz = latlon_to_unit_xyz(np.degrees(geom["latCell"]), np.degrees(geom["lonCell"]))
    kw = {}
    if rich:
        kw = dict(u10_bg=state["eastward_wind_at_10m"], v10_bg=state["northward_wind_at_10m"],
                  t2_bg=state["air_temperature_at_2m"], q2_bg=vc.w_to_q(state[gvm.Q2]), xland_bg=state[gvm.XLAND])
    rda = _CompiledSurfaceOp(xyz, geom.zgrid[:, 0], state[vc.T][:, 0], state[vc.SH][:, 0], state[vc.PS], sset,
                             k_nn=1, u0_bg=state[vc.UZ][:, 0], v0_bg=state[vc.UM][:, 0], **kw)
    phys = {"p_sfc": state[vc.PS], "T": state[vc.T].T, "qv": state[vc.SH].T, "u": state[vc.UZ].T, "v": state[vc.UM].T}

    # H(x) and the gross-check mask
    ref = rda.forward(phys).reshape(nv, n).T
    ok = rda.qc_mask.reshape(nv, n).T > 0
    got = s.hofx
    assert (got != MISSING).tolist() == ok.tolist()
    assert (not ok.all()) if sigma == 3.0 else True
    if sigma == 0.0:
        assert ok.all()
    assert _rel(got[ok], ref[ok]) < TOL
    print(f"rich={rich} sigma={sigma}: H(x) {_rel(got[ok], ref[ok]):.2e}")

    # the TL and the adjoint
    dx = _increment(geom, 7)
    dphys = {RDA_OF[v]: dx[STATE_OF[RDA_OF[v]]] for v in SIM}
    dphys = {k: (a if a.ndim == 1 else a.T) for k, a in dphys.items()}
    tl_ref = rda.forward(dphys, linear=True).reshape(nv, n).T
    tl = s.lin.tl(s.lgv.tl(dx))
    assert _rel(tl, tl_ref) < TOL
    y = np.random.default_rng(9).standard_normal((n, nv))
    ad_ref = rda.adjoint(y.T.ravel(), (NLEV, geom.n_cells))
    ad = s.lgv.ad(s.lin.ad(y), vc.ANALYSIS_VARIABLES)
    worst = 0.0
    for k, name in ((k, STATE_OF[k]) for k in ad_ref):
        a = ad[name]
        b = ad_ref[k] if ad_ref[k].ndim == 1 else ad_ref[k].T
        worst = max(worst, _rel(a, b))
        assert _rel(a, b) < TOL
        if a.ndim == 2:
            assert not a[:, 1:].any()           # only the lowest level gets increments
    print(f"  TL {_rel(tl, tl_ref):.2e} AD {worst:.2e}")


# ---------------------------------------------------------------------------------------------
# (b) dot product through the obs term
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rich", [True, False])
def test_obs_term_dot(geom, rich):
    pytest.importorskip("woof_rda")
    state = _state(geom, rich)
    cfg = ObsSpaceConfig(_obs(geom, state, n=60), SIM, {"name": "RdaSurface"})
    cfg2 = ObsSpaceConfig(_obs(geom, state, n=25, seed=5), ["stationPressure", "windEastward"],
                          {"name": "RdaSurface", "variables": ["stationPressure", "windEastward"]})
    term = HexObsTerm(geom, state, [cfg, cfg2])
    assert term.mask.any()
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(3):
        dx = _increment(geom, int(rng.integers(1000)))
        dy = rng.standard_normal(term.d.size)
        y, x = term.tl(dx), term.ad(dy)
        lhs, rhs = float(np.sum(y * dy)), sum(float(np.sum(dx[k] * x[k])) for k in x)
        worst = max(worst, abs(lhs - rhs) / max(abs(lhs), abs(rhs)))
    assert worst < TOL
    print(f"dot {worst:.2e}")


def test_optional_geovals_are_used_when_present(geom):
    pytest.importorskip("woof_rda")
    obs = _obs(geom, _state(geom, True), n=30)
    cfg = ObsSpaceConfig(obs, SIM, {"name": "RdaSurface", "gross check sigma": 0})
    plain = HexObsTerm(geom, _state(geom, False), [cfg]).spaces[0]
    rich = HexObsTerm(geom, _state(geom, True), [cfg]).spaces[0]
    assert gvm.Q2 not in plain.geovals and gvm.Q2 in rich.geovals
    # the pressure row does not use them; the temperature, humidity and wind rows do
    assert np.array_equal(plain.hofx[:, 0], rich.hofx[:, 0])
    for j in (1, 2, 3, 4):
        assert not np.allclose(plain.hofx[:, j], rich.hofx[:, j])


# ---------------------------------------------------------------------------------------------
# (c) refusals
# ---------------------------------------------------------------------------------------------
def test_refusals(geom, monkeypatch):
    pytest.importorskip("woof_rda")
    with pytest.raises(ufo.OperatorRefusal, match="simulates"):
        ufo.make_operator({"name": "RdaSurface"}, ["airTemperature", "relativeHumidity"])
    with pytest.raises(ufo.OperatorRefusal, match="not ported"):
        ufo.make_operator({"name": "NoSuchOperator"}, SIM)
    assert ufo.make_operator({"name": "RdaSurface"}, SIM).gross_check_sigma == 8.0
    for mod in [m for m in sys.modules if m == "woof_rda" or m.startswith("woof_rda.")]:
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(ufo.OperatorRefusal, match=r"recast-woof\[rda\]"):
        ufo.make_operator({"name": "RdaSurface"}, SIM)


# ---------------------------------------------------------------------------------------------
# (d) a short 3D-Var run lowers Jo
# ---------------------------------------------------------------------------------------------
def test_three_d_var_lowers_jo(geom):
    pytest.importorskip("woof_rda")
    import tests.test_hex_var_h6 as h6
    from woof.hex.var.threedvar import HexThreeDVar

    state = h6._model_state(_state(geom, True))
    obs = _obs(geom, state, n=40)
    cfg = ObsSpaceConfig(obs, SIM, {"name": "RdaSurface"})
    res = HexThreeDVar(geom, state, h6._scaled_b(), [cfg]).run((4,), tolerance=1e-8)
    jo0, jo1 = sum(res.loops[0].evaluation.jo.values()), sum(res.final.jo.values())
    assert jo1 < jo0
    print(f"Jo {jo0:.4f} -> {jo1:.4f}")
