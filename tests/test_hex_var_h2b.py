"""woof.hex.var.wrfda_columns (H2b): WRFDA's innovation/QC and operators on hex columns.

Synthetic gates, run everywhere:

* the dot test of the hex term, ``<H'x, y> = <x, H'^T y>`` to 1e-13, over the types WRFDA's reader fills;
* a hex column copied from a WRF column: the innovations, QC flags, errors and H'x are word-equal to the
  WRF route's (``innovations`` + ``FlatObsTerm`` on a structured tile);
* the reader through the provider (``read_obs_ascii`` with the hex ``llxy``), refusals and the
  limited-area/no-stencil masking.
"""
from __future__ import annotations

import numpy as np
import pytest

import _var_wrfda_synthetic as syn
from woof.da.var import innov_wrfda as iw
from woof.da.var import obs_wrfda as ow
from woof.da.var import obsop_wrfda as oo
from woof.hex.var import varchange as vc
from woof.hex.var import wrfda_columns as wc
from woof.hex.var.geometry import HexVarGeometry
from woof.hex.var.interp import BarycentricInterpolator

M = ow.MISSING_R
DOT_TOL = 1e-13
NLEV = 16


def _rel(lhs: float, rhs: float) -> float:
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)


@pytest.fixture(scope="module")
def geom() -> HexVarGeometry:
    from woof.hex.graded_mesh import graded_sphere_mesh

    mesh = graded_sphere_mesh(level=3, dtype=np.float64)
    lat, lon = mesh.arrays["latCell"], mesh.arrays["lonCell"]
    terrain = 800.0 * np.maximum(0.0, np.cos(3 * lat) * np.sin(2 * lon))
    eta = np.linspace(0.0, 1.0, NLEV + 1) ** 1.3
    zgrid = terrain[:, None] + eta[None, :] * (22000.0 - terrain[:, None])
    return HexVarGeometry.from_mesh(mesh, zgrid=zgrid)


@pytest.fixture(scope="module")
def state(geom):
    rng = np.random.default_rng(5)
    z = geom.zmid
    p = 101325.0 * np.exp(-z / 7600.0)
    t = np.maximum(288.0 - 0.0065 * z, 216.0) + 0.5 * rng.standard_normal(z.shape)
    sh = 0.012 * np.exp(-z / 2200.0) * (1.0 + 0.2 * rng.random(z.shape))
    return {vc.T: t, vc.SH: sh, vc.P: p, vc.UZ: 8.0 * rng.standard_normal(z.shape),
            vc.UM: 8.0 * rng.standard_normal(z.shape), vc.PS: 101325.0 * np.exp(-geom.zgrid[:, 0] / 7600.0),
            "surface_roughness_length": np.full(z.shape[0], 0.1), "landmask": np.zeros(z.shape[0])}


def _reports(rng, n, levels):
    out = []
    for _ in range(n):
        ps = list(levels)
        out.append(dict(i=1, j=1, dx=0.0, dy=0.0, lat=float(rng.uniform(-80, 80)), lon=float(rng.uniform(-180, 180)),
                        h=[M] * len(ps), p=ps, fields={v: [(0.5, 0, 1.5)] * len(ps) for v in ("u", "v", "t", "q")}))
    return out


def _with_lon(t, reports):
    t.info["lon"] = np.array([r["lon"] for r in reports])
    t.info["lat"] = np.array([r["lat"] for r in reports])
    return t


def _types(rng, xcol=None):
    sound = _reports(rng, 9, (70000.0, 50000.0, 30000.0, 12000.0))
    pilot = _reports(rng, 5, (60000.0, 40000.0))
    amv = _reports(rng, 4, (50000.0, 25000.0))
    types = {"sound": _with_lon(syn.obs_type("sound", sound), sound),
             "pilot": _with_lon(syn.obs_type("pilot", pilot), pilot),
             "geoamv": _with_lon(syn.obs_type("geoamv", amv), amv)}
    qs = [dict(i=1, j=1, dx=0.0, dy=0.0, lat=float(rng.uniform(-60, 60)), lon=float(rng.uniform(0, 300)), h=[10.0],
               fields={v: [(1.0, 0, 1.0)] for v in ("u", "v")}) for _ in range(4)]
    types["qscat"] = _with_lon(syn.obs_type("qscat", qs), qs)
    sf = [dict(i=1, j=1, dx=0.0, dy=0.0, lat=float(rng.uniform(-60, 60)), lon=float(rng.uniform(0, 300)), elv=h0, h=[h0],
               fields={"u": [(2.0, 0, 1.0)], "v": [(1.0, 0, 1.0)], "t": [(285.0, 0, 2.0)],
                       "p": [(99000.0, 0, 100.0)], "q": [(0.005, 0, 0.001)]}) for h0 in (5.0, 60.0, 300.0, 20.0)]
    types["synop"] = _with_lon(syn.obs_type("synop", sf), sf)
    gp = [dict(i=1, j=1, dx=0.0, dy=0.0, lat=float(rng.uniform(-60, 60)), lon=float(rng.uniform(0, 300)), elv=e,
               fields={"tpw": [(0.0, 0, 0.2)]}) for e in (3.0, 400.0)]
    types["gpspw"] = _with_lon(syn.obs_type("gpspw", gp), gp)
    gr = [dict(i=1, j=1, dx=0.0, dy=0.0, lat=float(rng.uniform(-60, 60)), lon=float(rng.uniform(0, 300)),
               h=[1500.0, 4000.0, 9000.0, 15000.0], fields={"ref": [(0.0, 0, 5.0)] * 4}) for _ in range(3)]
    types["gpsref"] = _with_lon(syn.obs_type("gpsref", gr), gr)
    st = [dict(i=1, j=1, dx=0.0, dy=0.0, lat=float(rng.uniform(-60, 60)), lon=float(rng.uniform(0, 300)),
               p=[70000.0, 45000.0, 20000.0], fields={"thickness": [(0.0, 0, 10.0)] * 3}) for _ in range(2)]
    types["satem"] = _with_lon(syn.obs_type("satem", st), st)
    types["satem"].extra["ref_p"] = np.array([101000.0, 101000.0])
    return types


def _term(geom, state, types, **kw):
    prov = wc.HexColumnProvider(geom)
    obs = prov.adopt(syn.obs(types))
    return prov, wc.HexWrfdaObsTerm(prov, obs, state, options=iw.Options(check_max_iv=False), ptop=500.0, **kw)


def _random_x(geom, rng):
    shape = (geom.n_cells, geom.n_levels)
    x = {k: rng.standard_normal(shape) for k in (vc.T, vc.SH, vc.UZ, vc.UM, vc.P)}
    x[vc.PS] = rng.standard_normal(geom.n_cells)
    return x


def _dot(a, b):
    return sum(float(np.sum(a[k] * b[k])) for k in a)


def test_dot_test_all_types(geom, state):
    rng = np.random.default_rng(1)
    _, term = _term(geom, state, _types(rng))
    kinds = {n for n, _, _, _ in term.term.slots}
    assert kinds >= {"sound", "pilot", "geoamv", "qscat", "synop", "gpspw", "gpsref", "satem"}
    assert term.mask.sum() > 20
    for seed in (2, 3):
        x = _random_x(geom, np.random.default_rng(seed))
        y = np.random.default_rng(seed + 10).standard_normal(term.size)
        lhs = float(np.dot(term.tl(x), y))
        rhs = _dot(x, term.ad(y))
        assert _rel(lhs, rhs) <= DOT_TOL, (lhs, rhs)


def test_dot_test_through_a_balance(geom, state):
    class Stub:
        def tl(self, x):
            return {"pressure_p": 3.0 * x[vc.T] + 0.5 * x[vc.SH]}

        def ad(self, dm):
            g = dm["pressure_p"]
            return {vc.T: 3.0 * g, vc.SH: 0.5 * g}

    rng = np.random.default_rng(4)
    _, term = _term(geom, state, _types(rng), balance=Stub())
    x = _random_x(geom, rng)
    x.pop(vc.P)
    y = rng.standard_normal(term.size)
    assert _rel(float(np.dot(term.tl(x), y)), _dot(x, term.ad(y))) <= DOT_TOL
    with pytest.raises(wc.HexColumnsRefusal):
        _term(geom, state, _types(rng))[1].tl(x)
    with pytest.raises(wc.HexColumnsRefusal, match="one path"):
        term.tl({**x, vc.P: x[vc.T]})


def test_stencil_less_reports_drop_out(geom, state):
    rng = np.random.default_rng(6)
    types = _types(rng)
    prov, term = _term(geom, state, {"sound": types["sound"]})
    n = prov.n_records
    ip = prov.interp
    bad = np.zeros(n, dtype=bool)
    bad[[1, 4]] = True
    ip2 = BarycentricInterpolator(index=ip.index, weight=ip.weight, valid=~bad, n_cells=ip.n_cells)
    obs = syn.obs({"sound": _types(np.random.default_rng(6))["sound"]})
    prov2 = wc.HexColumnProvider(geom)
    prov2.adopt(obs)
    prov2.set_interpolator(ip2)
    t2 = wc.HexWrfdaObsTerm(prov2, obs, state, options=iw.Options(check_max_iv=False))
    st = t2.iv.types["sound"]
    rec = (st.info["i"] - 1) // 2
    lv = np.repeat(~np.isin(rec, [1, 4]), st.info["levels"])
    assert np.all(st.fields["t"].qc[~lv] == ow.MISSING_DATA) and np.all(st.fields["t"].inv[~lv] == 0.0)
    assert not t2.mask[~np.tile(lv, 4)].any()
    x = _random_x(geom, rng)
    y = rng.standard_normal(t2.size)
    assert _rel(float(np.dot(t2.tl(x), y)), _dot(x, t2.ad(y))) <= DOT_TOL
    assert not t2.tl(x)[~np.tile(lv, 4)].any()


def test_refusals(geom, state):
    prov = wc.HexColumnProvider(geom)
    obs = prov.adopt(syn.obs({"synop": _types(np.random.default_rng(0))["synop"]}))
    s = dict(state)
    s.pop("surface_roughness_length")
    with pytest.raises(wc.HexColumnsRefusal, match="roughness"):
        wc.HexWrfdaObsTerm(prov, obs, s)
    prov = wc.HexColumnProvider(geom)
    obs = prov.adopt(syn.obs({"satem": _types(np.random.default_rng(0))["satem"]}))
    with pytest.raises(wc.HexColumnsRefusal, match="ptop"):
        wc.HexWrfdaObsTerm(prov, obs, state)
    with pytest.raises(wc.HexColumnsRefusal, match="pseudo"):
        wc.HexWrfdaObsTerm(prov, obs, state, ptop=500.0, use=["pseudo"])


# --------------------------------------------------------------------------- the WRF-column gate
def _copied_column_case():
    """A hex mesh whose every column is one WRF column; the WRF tile holds the same column everywhere."""
    from woof.hex.graded_mesh import graded_sphere_mesh

    xb = syn.background()
    i0, j0 = 2, 3
    col = {k: xb[k][i0, j0].copy() for k in ("u", "v", "t", "q", "p", "h", "hf")}
    mesh = graded_sphere_mesh(level=2, dtype=np.float64)
    n = mesh.arrays["latCell"].shape[0]
    zgrid = np.tile(col["hf"], (n, 1))
    geom = HexVarGeometry.from_mesh(mesh, zgrid=zgrid)
    state = {vc.T: np.tile(col["t"], (n, 1)), vc.SH: np.tile(col["q"], (n, 1)), vc.P: np.tile(col["p"], (n, 1)),
             vc.UZ: np.tile(col["u"], (n, 1)), vc.UM: np.tile(col["v"], (n, 1)),
             vc.PS: np.full(n, float(xb["psfc"][i0, j0])), "surface_roughness_length": np.full(n, 0.1),
             "landmask": np.zeros(n)}
    # the WRF tile: every column is the copied one, derived fields by the same expressions
    nx, ny, nz = xb["u"].shape
    wxb = {k: np.broadcast_to(col[k], (nx, ny, nz)).copy() for k in ("u", "v", "t", "q", "p", "h")}
    wxb["hf"] = np.broadcast_to(col["hf"], (nx, ny, nz + 1)).copy()
    wxb.update(wc.derived_fields(wxb["p"], wxb["t"], wxb["q"], wxb["hf"]))
    wxb.update(psfc=np.full((nx, ny), float(xb["psfc"][i0, j0])), terr=np.full((nx, ny), col["hf"][0]),
               rough=np.full((nx, ny), 0.1), landmask=np.zeros((nx, ny)), ptop=500.0)
    return geom, state, wxb, col


def _gate_types(col, n=3):
    """The same reports for both routes (WRF: node (2, 2) with dx = dy = 0; hex: located later)."""
    p = [0.5 * (col["p"][k] + col["p"][k + 1]) for k in (0, 3, 17, 30)]
    reps = []
    for r in range(n):
        reps.append(dict(i=2, j=2, dx=0.0, dy=0.0, lat=10.0 * r, lon=20.0 * r, h=[M] * len(p), p=p,
                         fields={v: [(0.3 * r + 0.1, 0, 1.0 + r)] * len(p) for v in ("u", "v", "t", "q")}))
    sf = [dict(i=2, j=2, dx=0.0, dy=0.0, lat=5.0, lon=50.0, elv=col["hf"][0] + dz, h=[col["hf"][0] + dz],
               fields={"u": [(2.0, 0, 1.0)], "v": [(1.0, 0, 1.0)], "t": [(285.0, 0, 2.0)],
                       "p": [(99000.0, 0, 100.0)], "q": [(0.005, 0, 0.001)]}) for dz in (30.0, -20.0)]
    gp = [dict(i=2, j=2, dx=0.0, dy=0.0, lat=-5.0, lon=70.0, elv=col["hf"][0] + dz, fields={"tpw": [(60.0, 0, 0.2)]})
          for dz in (-25.0, 500.0)]
    gr = [dict(i=2, j=2, dx=0.0, dy=0.0, lat=-15.0, lon=90.0, h=[col["h"][k] + 15.0 for k in (2, 9, 20, 33)],
               fields={"ref": [(300.0, 0, 5.0)] * 4})]
    st = [dict(i=2, j=2, dx=0.0, dy=0.0, lat=25.0, lon=110.0, p=[col["p"][k] for k in (4, 12, 25)],
               fields={"thickness": [(0.0, 0, 10.0)] * 3})]
    types = {"sound": reps, "pilot": reps, "geoamv": reps, "synop": sf, "qscat": [
        dict(i=2, j=2, dx=0.0, dy=0.0, lat=30.0, lon=130.0, h=[col["h"][0] + 10.0], fields={"u": [(1.0, 0, 1.0)], "v": [(1.0, 0, 1.0)]})],
        "gpspw": gp, "gpsref": gr, "satem": st}
    return types


def _build(types):
    out = {n: _with_lon(syn.obs_type(n, r), r) for n, r in types.items()}
    out["satem"].extra["ref_p"] = np.array([101000.0])
    return out


@pytest.mark.parametrize("check_max_iv", [False, True])
def test_hex_column_copied_from_wrf_column_is_word_equal(check_max_iv):
    geom, state, wxb, col = _copied_column_case()
    spec = _gate_types(col)
    opts = iw.Options(check_max_iv=check_max_iv)
    wrf_obs = syn.obs(_build(spec))
    for t in wrf_obs.types.values():                 # the WRF route's node (2, 2): i, j are 1-based, 0 offsets
        t.info["i"] = np.full(t.nlocal, 3)
        t.info["j"] = np.full(t.nlocal, 4)
    iv_w = iw.innovations(wrf_obs, wxb, options=opts)
    wrf_term = oo.FlatObsTerm(iv_w, wxb)

    prov = wc.HexColumnProvider(geom)
    obs = prov.adopt(syn.obs(_build(spec)))
    # every cell holds the column, so the stencil (any three cells, weights 1, 0, 0) is exact
    n = prov.n_records
    prov.set_interpolator(BarycentricInterpolator(index=np.zeros((n, 3), dtype=np.int64),
                                                  weight=np.tile([1.0, 0.0, 0.0], (n, 1)), valid=np.ones(n, dtype=bool),
                                                  n_cells=geom.n_cells))
    hex_term = wc.HexWrfdaObsTerm(prov, obs, state, options=opts, ptop=500.0, balance=None)

    assert set(iv_w.types) == set(hex_term.iv.types) >= {"sound", "synop", "gpspw", "gpsref", "satem"}
    for name, tw in iv_w.types.items():
        th = hex_term.iv.types[name]
        for v, f in tw.fields.items():
            h = th.fields[v]
            assert np.array_equal(f.inv, h.inv), (name, v, "innovation")
            assert np.array_equal(f.qc, h.qc), (name, v, "qc")
            assert np.array_equal(f.error, h.error), (name, v, "error")
    assert np.array_equal(wrf_term.d, hex_term.d) and np.array_equal(wrf_term.mask, hex_term.mask)
    assert hex_term.mask.sum() > 30

    # H'x on the same increment
    rng = np.random.default_rng(9)
    nz = col["p"].size
    dcol = {k: rng.standard_normal(nz) for k in ("u", "v", "t", "q", "p")}
    dps = float(rng.standard_normal())
    x_hex = {vc.UZ: np.tile(dcol["u"], (geom.n_cells, 1)), vc.UM: np.tile(dcol["v"], (geom.n_cells, 1)),
             vc.T: np.tile(dcol["t"], (geom.n_cells, 1)), vc.SH: np.tile(dcol["q"], (geom.n_cells, 1)),
             vc.P: np.tile(dcol["p"], (geom.n_cells, 1)), vc.PS: np.full(geom.n_cells, dps)}
    nx, ny, _ = wxb["u"].shape
    x_wrf = {k: np.broadcast_to(v, (nx, ny, nz)).copy() for k, v in dcol.items()}
    x_wrf["psfc"] = np.full((nx, ny), dps)
    x_wrf["rho"] = wxb["rho"] * (x_wrf["p"] / wxb["p"] - x_wrf["t"] / wxb["t"])
    assert np.array_equal(wrf_term.tl(x_wrf), hex_term.tl(x_hex))
    assert wrf_term.jo_split() is not None and [g[0] for g in wrf_term.jo_split()] == [g[0] for g in hex_term.jo_split()]


def test_reader_through_the_provider(tmp_path, geom, state):
    """``read_obs_ascii`` with the hex ``llxy``: reports land on the virtual tile, the reader's time-window
    rule still applies and winds are earth-relative."""
    import test_var_obs_wrfda as tw

    d = "2008-02-05_11:30:00"
    reports = [
        (tw._info("FM-35 TEMP", d, "R1", 3, 41.0, -96.0, 250.0, "72004"), tw._srfc(),
         [tw._each(98000.0, 5.0, 180.0, 250.0, 285.0, 280.0, 80.0),
          tw._each(85000.0, 15.0, 225.0, 1500.0, 275.0, 270.0, 60.0),
          tw._each(50000.0, 30.0, 250.0, 5600.0, 255.0, 240.0, 30.0)]),
        (tw._info("FM-35 TEMP", "2008-02-05_13:00:00", "R2", 1, 10.0, 20.0, 0.0, "72005"), tw._srfc(),
         [tw._each(98000.0, 5.0, 180.0, 250.0, 285.0, 280.0, 80.0)]),
        (tw._info("FM-35 TEMP", d, "R3", 2, -30.0, 120.0, 100.0, "72006"), tw._srfc(),
         [tw._each(90000.0, 10.0, 270.0, 1000.0, 280.0, 270.0, 70.0),
          tw._each(60000.0, 20.0, 90.0, 4000.0, 265.0, 250.0, 50.0)]),
    ]
    prov = wc.HexColumnProvider(geom)
    obs = prov.read_obs_ascii(tw._write(tmp_path, reports), **tw.WINDOW)
    t = obs.types["sound"]
    assert t.nlocal == 2 and prov.n_records == 2          # the report at the window's end never gets located
    assert list(t.info["i"]) == [1, 3] and list(t.info["j"]) == [1, 1]
    assert not t.info["dx"].any() and not t.info["dy"].any() and np.all(t.info["dxm"] == 1.0)
    # FM-35 speed 10 from the west (270): u = +10 earth-relative, no rotation
    u = np.round(t.fields["u"].inv, 9)
    assert 10.0 in u and -20.0 in u
    term = wc.HexWrfdaObsTerm(prov, obs, state, options=iw.Options(check_max_iv=False), ptop=500.0)
    assert term.size > 0 and term.mask.any()
    x = _random_x(geom, np.random.default_rng(1))
    y = np.random.default_rng(2).standard_normal(term.size)
    assert _rel(float(np.dot(term.tl(x), y)), _dot(x, term.ad(y))) <= DOT_TOL
