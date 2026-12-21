"""woof.hex.var (H2a): barycentric interpolation, GeoVaLs, IODA, UFO operators and the obs term.

The synthetic tests run everywhere.  The MPAS-JEDI 4.0.1 parity tests run when
``WOOF_MPASJEDI_H2A_DATA`` names a directory holding ``x1.2562.invariant.nc``, the background
``mpasout.2018-04-15_00.00.00.nc``, the ctest IODA files under ``obs/``
(``{sondes,aircraft,sfc}_obs_2018041500_m.nc4``, ``gnssro_obs_2018041500_s.nc4``), the dump
``tools/mpasjedi_oracle/dump_h2a.sh`` writes under ``h2a/`` and, optionally, the 3dvar ctest's
``run1/geoval_out_0000.nc`` (pb: /mnt/NVME1/woof-work/mpasjedi/dumps/h2a plus the ctest Data files).
"""
from __future__ import annotations

import os
import platform
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import geovals as gvm
from woof.hex.var import ufo
from woof.hex.var import varchange as vc
from woof.hex.var.geometry import HexVarGeometry
from woof.hex.var.interp import MISSING, BarycentricInterpolator
from woof.hex.var.ioda import ObsSpace
from woof.hex.var.obs import HexObsTerm, ObsSpaceConfig

DOT_TOL = 1e-13
HOFX_TOL = 1e-12
NLEV = 12


def _dot(a, b) -> float:
    if isinstance(a, dict):
        return sum(float(np.sum(a[k] * b[k])) for k in a)
    return float(np.sum(a * b))


def _dot_ok(lhs: float, rhs: float) -> float:
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs))


# ---------------------------------------------------------------------------------------------
# synthetic mesh, state and obs spaces
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def geom() -> HexVarGeometry:
    from woof.hex.graded_mesh import graded_sphere_mesh

    mesh = graded_sphere_mesh(level=3, dtype=np.float64)
    lat, lon = mesh.arrays["latCell"], mesh.arrays["lonCell"]
    terrain = 1500.0 * np.maximum(0.0, np.cos(3 * lat) * np.sin(2 * lon))
    eta = np.linspace(0.0, 1.0, NLEV + 1) ** 1.3
    zgrid = terrain[:, None] + eta[None, :] * (22000.0 - terrain[:, None])
    return HexVarGeometry.from_mesh(mesh, zgrid=zgrid)


@pytest.fixture(scope="module")
def state(geom) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    zmid = geom.zmid
    lat = geom["latCell"][:, None]
    p = 101325.0 * np.exp(-zmid / 7600.0) * (1.0 + 0.01 * np.cos(lat))
    t = np.maximum(288.0 - 0.0065 * zmid, 216.0) + 5.0 * np.cos(lat)
    sh = 0.012 * np.exp(-zmid / 2200.0) * (1.0 + 0.3 * rng.random(zmid.shape))
    u = 10.0 * rng.standard_normal(zmid.shape)
    v = 10.0 * rng.standard_normal(zmid.shape)
    return {vc.T: t, vc.SH: sh, vc.P: p, vc.UZ: u, vc.UM: v, vc.PS: p[:, 0] * 1.003,
            "eastward_wind_at_10m": 0.7 * u[:, 0], "northward_wind_at_10m": 0.7 * v[:, 0]}


def _space(name: str, n: int, rng, variables, *, pressure=False, height=None, extra=None) -> ObsSpace:
    lat = rng.uniform(-80.0, 80.0, n)
    lon = rng.uniform(-180.0, 360.0, n)
    meta = {"latitude": lat, "longitude": lon}
    if pressure:
        meta["pressure"] = rng.uniform(15000.0, 104000.0, n)
    if height is not None:
        meta["height"] = rng.uniform(*height, n)
    meta.update(extra or {})
    value = {v: rng.standard_normal(n) for v in variables}
    error = {v: rng.uniform(0.5, 2.0, n) for v in variables}
    return ObsSpace(name=name, groups={"MetaData": meta, "ObsValue": value, "ObsError": error}, n_locs_file=n,
                    keep=np.ones(n, dtype=bool))


@pytest.fixture(scope="module")
def spaces() -> list[ObsSpaceConfig]:
    rng = np.random.default_rng(3)
    son = ["airTemperature", "windEastward", "windNorthward", "specificHumidity"]
    sfc = _space("sfc", 60, rng, ["airTemperature", "specificHumidity", "stationPressure"], height=(0.0, 1200.0),
                 extra={"stationElevation": rng.uniform(0.0, 1200.0, 60)})
    sfc.groups["ObsValue"]["stationPressure"] = rng.uniform(85000.0, 103000.0, 60)
    sfc_uv = _space("sfc_uv", 50, rng, ["windEastward", "windNorthward"], height=(5.0, 1500.0))
    return [
        ObsSpaceConfig(_space("sondes", 80, rng, son, pressure=True), son, {"name": "VertInterp"}),
        ObsSpaceConfig(_space("gnssro", 30, rng, ["atmosphericRefractivity"], height=(500.0, 15000.0)),
                       ["atmosphericRefractivity"], {"name": "GnssroRefNCEP", "obs options": {"use_compress": 0}}),
        ObsSpaceConfig(sfc_uv, ["windEastward", "windNorthward"],
                       {"name": "VertInterp", "vertical coordinate": "height_above_mean_sea_level",
                        "observation vertical coordinate": "height", "interpolation method": "linear",
                        "hofx scaling field": "wind_reduction_factor_at_10m", "hofx scaling field group": "GeoVaLs"}),
        ObsSpaceConfig(sfc, ["airTemperature", "specificHumidity", "stationPressure"], {"name": "Identity"}),
        ObsSpaceConfig(sfc, ["stationPressure"], {"name": "SfcCorrected", "correction scheme to use": "UKMO"},
                       linear_operator={"name": "Identity"}),
    ]


def _increment(geom, rng) -> dict[str, np.ndarray]:
    return {n: rng.standard_normal(geom.n_cells if n in vc.SURFACE else (geom.n_cells, NLEV))
            for n in vc.ANALYSIS_VARIABLES}


# ---------------------------------------------------------------------------------------------
# pieces
# ---------------------------------------------------------------------------------------------
def _weights_reference(obl, vec):
    """utils/vert_interp.F90 vert_interp_weights, one location, 1-based -> 0-based."""

    nlev = len(vec)
    if obl == MISSING:
        return -1, MISSING
    inc = vec[0] < vec[-1]
    if (obl < vec[0]) if inc else (obl > vec[0]):
        return 0, 1.0
    if (obl > vec[-1]) if inc else (obl < vec[-1]):
        return nlev - 2, 0.0
    wi = 0
    for k in range(nlev - 1):
        if (vec[k] <= obl <= vec[k + 1]) if inc else (vec[k + 1] <= obl <= vec[k]):
            wi = k
    return wi, (vec[wi + 1] - obl) / (vec[wi + 1] - vec[wi])


def test_vert_interp_weights_match_the_fortran_loop():
    rng = np.random.default_rng(0)
    vec = np.sort(rng.uniform(0.0, 10.0, (200, 7)), axis=1)
    vec[100:] = vec[100:, ::-1]
    vec[5, 2:4] = vec[5, 2]                                         # a repeated level: last k wins
    obl = rng.uniform(-1.0, 11.0, 200)
    obl[5] = vec[5, 2]
    obl[7] = vec[7, 3]                                              # on a level
    obl[9] = MISSING
    wi, wf = ufo.vert_interp_weights(obl, vec)
    for i in range(200):
        assert (wi[i], wf[i]) == _weights_reference(obl[i], vec[i]), i
    f = rng.standard_normal((200, 7))
    out = ufo.vert_interp_apply(f, wi, wf)
    assert out[9] == MISSING
    r = np.arange(200)
    ok = wi >= 0
    np.testing.assert_array_equal(out[ok], (f[r, wi] * wf + f[r, wi + 1] * (1.0 - wf))[ok])


def test_geometric2geop():
    # normal gravity at the surface over standard gravity, then the 1/r^2 decrease with height
    z = ufo.geometric2geop(np.array([0.0, 45.0, 90.0, 0.0]), np.array([10000.0, 10000.0, 0.0, 1e-3]))
    assert z[2] == 0.0 and z[1] > z[0]
    np.testing.assert_allclose(z[3] / 1e-3, ufo.GRAV_EQUATOR / ufo.GRAV, rtol=1e-9)
    np.testing.assert_allclose(z[0], 1e4 * ufo.GRAV_EQUATOR / ufo.GRAV * (1 - 1e4 / ufo.SEMI_MAJOR), rtol=1e-3)


def test_interpolator_weights_and_adjoint(geom):
    rng = np.random.default_rng(1)
    lat, lon = rng.uniform(-89.0, 89.0, 400), rng.uniform(-400.0, 400.0, 400)
    it = BarycentricInterpolator.build(geom, lat, lon)
    assert it.valid.all()
    np.testing.assert_allclose(it.weight.sum(axis=1), 1.0, atol=1e-14)
    assert np.all(np.diff(it.weight, axis=1) <= 0.0)                # largest first
    f = rng.standard_normal((geom.n_cells, 5))
    y = rng.standard_normal((400, 5))
    assert _dot_ok(_dot(it.apply(f), y), _dot(f, it.apply_ad(y))) < DOT_TOL
    # at a cell centre the stencil is that cell
    cells = rng.choice(geom.n_cells, 50, replace=False)
    at = BarycentricInterpolator.build(geom, np.degrees(geom["latCell"][cells]), np.degrees(geom["lonCell"][cells]))
    np.testing.assert_allclose(at.apply(f), f[cells], rtol=1e-9, atol=1e-9)


def test_geovals_tangent_linear_is_exact_on_linear_pieces(geom, state):
    rng = np.random.default_rng(2)
    it = BarycentricInterpolator.build(geom, rng.uniform(-60, 60, 40), rng.uniform(0, 360, 40))
    names = [vc.T, vc.UZ, vc.PS, gvm.TV, gvm.GEOMZ, vc.P]
    lgv = gvm.LinearGetValues(geom, state, it, names)
    dx = _increment(geom, rng)
    dgv = lgv.tl(dx)
    for g in (vc.T, vc.UZ, vc.PS):
        eps = 1.0
        plus = dict(state)
        plus[g] = state[g] + eps * dx[g]
        np.testing.assert_allclose((gvm.get_values(geom, plus, it, [g])[g] - gvm.get_values(geom, state, it, [g])[g]) / eps,
                                   dgv[g], rtol=1e-7, atol=1e-9)
    assert not dgv[gvm.GEOMZ].any() and not dgv[vc.P].any()       # geometry, and no air_pressure increment
    dy = {g: rng.standard_normal(v.shape) for g, v in dgv.items()}
    back = lgv.ad(dy, vc.ANALYSIS_VARIABLES)
    assert _dot_ok(_dot(dgv, dy), sum(float(np.sum(dx[k] * back[k])) for k in back)) < DOT_TOL


def test_obs_term_dot(geom, state, spaces):
    term = HexObsTerm(geom, state, spaces)
    assert term.mask.any() and term.d.shape == term.err.shape == term.mask.shape
    rng = np.random.default_rng(5)
    for _ in range(3):
        dx = _increment(geom, rng)
        dy = rng.standard_normal(term.d.size)
        y = term.tl(dx)
        x = term.ad(dy)
        lhs = float(np.sum(y * dy))
        rhs = sum(float(np.sum(dx[k] * x[k])) for k in x)
        assert _dot_ok(lhs, rhs) < DOT_TOL
    split = term.jo_split()
    assert [g for g, _ in split] == ["sondes", "gnssro", "sfc_uv", "sfc", "sfc"]
    idx = np.concatenate([i for _, vs in split for _, i in vs])
    np.testing.assert_array_equal(np.sort(idx), np.arange(term.d.size))


def test_operator_tangent_linears(geom, state, spaces):
    """VertInterp and Identity are linear in the GeoVaLs, so their tangent linears are their
    finite differences."""

    rng = np.random.default_rng(6)
    for cfg in (spaces[0], spaces[2], spaces[3]):
        op = ufo.make_operator(cfg.operator, cfg.simulated)
        it = BarycentricInterpolator.build(geom, cfg.obs.get_f64("MetaData", "latitude"),
                                           cfg.obs.get_f64("MetaData", "longitude"))
        gv = gvm.get_values(geom, state, it, op.geovars)
        op.set_trajectory(gv, cfg.obs)
        dgv = {g: (rng.standard_normal(gv[g].shape) * (1e-4 * np.abs(gv[g]) + 1e-6)
                   if g in op.linear_geovars and g != vc.P else np.zeros_like(gv[g])) for g in gv}
        eps = 1e-4 if isinstance(op, ufo.GnssroRefNCEP) else 1.0
        plus = {g: gv[g] + eps * dgv[g] for g in gv}
        minus = {g: gv[g] - eps * dgv[g] for g in gv}
        fd = (op.simulate(plus, cfg.obs) - op.simulate(minus, cfg.obs)) / (2 * eps)
        tl = op.tl({g: dgv[g] for g in op.linear_geovars})
        np.testing.assert_allclose(tl, fd, rtol=1e-9, atol=1e-9 * np.abs(fd).max())


def test_gnssro_linear_is_ufos_jacobian(geom, state, spaces):
    """GnssroRefNCEP's linear operator is UFO's: the refractivity's gradient in (T, q, p) at the
    trajectory's (T, q, extrapolated p), applied to the interpolated (dT, dq, dp): the
    extrapolation's own dependence on T, q and p is left out."""

    cfg = spaces[1]
    op = ufo.make_operator(cfg.operator, cfg.simulated)
    it = BarycentricInterpolator.build(geom, cfg.obs.get_f64("MetaData", "latitude"), cfg.obs.get_f64("MetaData", "longitude"))
    gv = gvm.get_values(geom, state, it, op.geovars)
    op.set_trajectory(gv, cfg.obs)
    wi, wf = op._wi, op._wf
    t, q = (ufo.vert_interp_apply(gv[k], wi, wf) for k in (op.T, op.Q))
    r = np.arange(len(wi))
    tv = lambda t, q: t * (1.0 + (ufo.RV_OVER_RD - 1.0) * q / (1.0 - q))  # noqa: E731
    obs_h = ufo.geometric2geop(cfg.obs.get_f64("MetaData", "latitude"), cfg.obs.get_f64("MetaData", "height"))
    zw = gv[op.Z][r, wi]
    p = gv[op.P][r, wi] / np.exp(2.0 * ufo.GRAV * (obs_h - zw) / (ufo.RD * (tv(t, q) + tv(gv[op.T][r, wi], gv[op.Q][r, wi]))))

    def refr(t, q, p):
        d = ufo.RD_OVER_RV + (1 - ufo.RD_OVER_RV) * q
        return op.n_a * p / t + op.n_b * p * q / (t * t * d) + op.n_c * p * q / (t * d)

    rng = np.random.default_rng(8)
    for k, scale in ((op.T, 1e-3), (op.Q, 1e-7), (op.P, 1e-1)):
        dgv = {g: np.zeros_like(gv[g]) for g in op.linear_geovars}
        dgv[k] = scale * rng.standard_normal(gv[k].shape)
        dv = ufo.vert_interp_apply(dgv[k], wi, wf)
        args = {op.T: t, op.Q: q, op.P: p}
        plus, minus = dict(args), dict(args)
        plus[k], minus[k] = args[k] + dv, args[k] - dv
        fd = (refr(plus[op.T], plus[op.Q], plus[op.P]) - refr(minus[op.T], minus[op.Q], minus[op.P])) / 2
        np.testing.assert_allclose(op.tl(dgv)[:, 0], fd, rtol=1e-6, atol=1e-6 * np.abs(fd).max())


def test_sfc_corrected_modes(geom, state, spaces):
    cfg = spaces[4]
    it = BarycentricInterpolator.build(geom, cfg.obs.get_f64("MetaData", "latitude"), cfg.obs.get_f64("MetaData", "longitude"))
    h = {}
    for mode in ufo.MODES:
        op = ufo.make_operator(cfg.operator, cfg.simulated, mode=mode)
        h[mode] = op.simulate(gvm.get_values(geom, state, it, op.geovars), cfg.obs)[:, 0]
    np.testing.assert_array_equal(h["exact"], h["exact"].astype(np.float32).astype(np.float64))
    np.testing.assert_allclose(h["exact"], h["correct"], rtol=2e-7)
    assert np.all(np.abs(h["correct"] - np.asarray(cfg.obs.get_f64("ObsValue", "stationPressure"))) < 2e4)


def test_refusals(geom, state, spaces):
    with pytest.raises(ufo.OperatorRefusal):
        ufo.make_operator({"name": "CRTM"}, ["brightnessTemperature"])
    with pytest.raises(ufo.OperatorRefusal):
        ufo.make_operator({"name": "VertInterp", "interpolation method": "nearest-neighbor"}, ["airTemperature"])
    with pytest.raises(ufo.OperatorRefusal):
        ufo.make_operator({"name": "VertInterp", "bogus": 1}, ["airTemperature"])
    with pytest.raises(ufo.OperatorRefusal):
        ufo.make_operator({"name": "SfcCorrected", "correction scheme to use": "WRFDA"}, ["stationPressure"])
    sfc = spaces[4]
    with pytest.raises(ufo.OperatorRefusal, match="no linear operator"):
        HexObsTerm(geom, state, [ObsSpaceConfig(sfc.obs, sfc.simulated, sfc.operator)])
    with pytest.raises(ufo.OperatorRefusal, match="out of bounds"):
        HexObsTerm(geom, state, [spaces[2]], mode="exact")
    with pytest.raises(gvm.GeoVaLsRefusal):
        gvm.model_to_geovars(geom, state, ["mole_fraction_of_ozone_in_air"])


def test_review_contracts(tmp_path, geom, state, spaces):
    # a missing coordinate gets no stencil; a missing height or scale gives a missing H(x)
    it = BarycentricInterpolator.build(geom, np.array([10.0, MISSING, np.nan]), np.array([MISSING, 20.0, 5.0]))
    assert not it.valid.any()
    cfg = spaces[1]
    obs = ObsSpace(cfg.obs.name, {g: dict(v) for g, v in cfg.obs.groups.items()}, cfg.obs.n_locs_file, cfg.obs.keep)
    obs.groups["MetaData"]["height"] = obs.groups["MetaData"]["height"].copy()
    obs.groups["MetaData"]["height"][0] = MISSING
    term = HexObsTerm(geom, state, [ObsSpaceConfig(obs, cfg.simulated, cfg.operator)])
    assert term.spaces[0].hofx[0, 0] == MISSING and not term.mask[0] and term.mask[1:].any()
    op = ufo.make_operator(spaces[2].operator, spaces[2].simulated)
    z = np.array([[3000.0, 1000.0, 10.0]] * 3)
    gv = {"height_above_mean_sea_level": z, "eastward_wind": np.ones((3, 3)), "northward_wind": np.ones((3, 3)),
          "wind_reduction_factor_at_10m": np.array([[0.7], [MISSING], [0.7]])}
    hobs = ObsSpace("uv", {"MetaData": {"height": np.array([100.0, 100.0, MISSING])}}, 3, np.ones(3, dtype=bool))
    h = op.simulate(gv, hobs)
    np.testing.assert_array_equal(h[:, 0], [0.7, MISSING, MISSING])
    # the options block is not consumed
    block = {"name": "GnssroRefNCEP", "obs options": {"use_compress": 1}}
    assert ufo.make_operator(block, ["x"]).n_a == ufo.make_operator(block, ["x"]).n_a == 0.776890
    # virtual temperature with only one of T and q in the increment
    it = BarycentricInterpolator.build(geom, np.array([5.0]), np.array([7.0]))
    lgv = gvm.LinearGetValues(geom, state, it, [gvm.TV])
    rng = np.random.default_rng(4)
    dt = rng.standard_normal((geom.n_cells, NLEV))
    zero = np.zeros_like(dt)
    np.testing.assert_array_equal(lgv.tl({vc.T: dt})[gvm.TV], lgv.tl({vc.T: dt, vc.SH: zero})[gvm.TV])
    assert vc.T in lgv.ad({gvm.TV: np.ones((1, NLEV))}, [vc.T])
    # a binary64 _FillValue reads as missing
    from netCDF4 import Dataset

    from woof.hex.var import ioda
    path = tmp_path / "obs.nc4"
    with Dataset(path, "w") as ds:
        ds.createDimension("Location", 2)
        meta, val = ds.createGroup("MetaData"), ds.createGroup("ObsValue")
        t = meta.createVariable("dateTime", "i8", ("Location",))
        t.units = "seconds since 1970-01-01T00:00:00Z"
        t[:] = [10, 20]
        v = val.createVariable("x", "f8", ("Location",), fill_value=-9999.0)
        v[:] = [1.0, -9999.0]
    o = ioda.read_obs_space(path, "1970-01-01T00:00:00Z", "1970-01-01T00:01:00Z")
    np.testing.assert_array_equal(o.get_f64("ObsValue", "x"), [1.0, MISSING])


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1 parity (x1.2562, tools/mpasjedi_oracle/dump_h2a.sh)
# ---------------------------------------------------------------------------------------------
ORACLE = os.environ.get("WOOF_MPASJEDI_H2A_DATA")
oracle = pytest.mark.skipif(not ORACLE, reason="WOOF_MPASJEDI_H2A_DATA is not set (MPAS-JEDI H2a dumps)")
WINDOW = ("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z")
SONDE = ["airTemperature", "windEastward", "windNorthward", "specificHumidity"]
#: hofx3d_h2a.yaml: (GOMsaver tag, obs space name, IODA file, simulated variables, operator)
SPACES = [
    ("sondes", "Radiosonde", "sondes_obs_2018041500_m.nc4", SONDE, {"name": "VertInterp"}),
    ("aircraft", "Aircraft", "aircraft_obs_2018041500_m.nc4", SONDE, {"name": "VertInterp"}),
    ("gnssroref", "GnssroRefNCEP", "gnssro_obs_2018041500_s.nc4", ["atmosphericRefractivity"],
     {"name": "GnssroRefNCEP", "obs options": {"use_compress": 0}}),
    ("sfc", "SfcCorrected", "sfc_obs_2018041500_m.nc4", ["stationPressure"],
     {"name": "SfcCorrected", "correction scheme to use": "UKMO"}),
    ("sfc_uv", "Surface U,V", "sfc_obs_2018041500_m.nc4", ["windEastward", "windNorthward"],
     {"name": "VertInterp", "vertical coordinate": "height_above_mean_sea_level", "observation vertical coordinate": "height",
      "interpolation method": "linear", "hofx scaling field": "wind_reduction_factor_at_10m",
      "hofx scaling field group": "GeoVaLs"}),
    ("sfc_identity", "Surface T,Q,Ps Identity", "sfc_obs_2018041500_m.nc4",
     ["airTemperature", "specificHumidity", "stationPressure"], {"name": "Identity"}),
]
MPAS_FIELDS = ["theta", "qv", "pressure_p", "pressure_base", "rho", "surface_pressure", "uReconstructZonal",
               "uReconstructMeridional", "u10", "v10"]
#: libmvec (glibc on x86-64) gives UFO's vectorised profile log; elsewhere exact mode is a few ULP off
WORD_EXACT = platform.system() == "Linux" and ufo._libmvec_log() is not None


def _read_geovals_f64(path: Path) -> dict[str, np.ndarray]:
    raw, pos, out = path.read_bytes(), 0, {}
    while pos < len(raw):
        nl = raw.index(b"\n", pos)
        name, nlev, nloc = raw[pos:nl].decode().split()
        size = 8 * int(nlev) * int(nloc)
        out[name] = np.frombuffer(raw[nl + 1:nl + 1 + size], dtype="<f8").reshape(int(nloc), int(nlev))
        pos = nl + 1 + size
    return out


def _read_obsvec_f64(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    a = raw.index(b"\n")
    b = raw.index(b"\n", a + 1)
    nloc, nvar = map(int, raw[:a].split())
    return np.frombuffer(raw[b + 1:], dtype="<f8").reshape(nloc, nvar)


@pytest.fixture(scope="module")
def x1():
    from woof.hex.var import increment_io as io
    from woof.hex.var import ioda

    root = Path(ORACLE)
    geom = HexVarGeometry.from_mpas_file(root / "x1.2562.invariant.nc")
    state = gvm.state_from_mpas(io.read_fields(root / "mpasout.2018-04-15_00.00.00.nc", MPAS_FIELDS))
    obs = {tag: ioda.read_obs_space(root / "obs" / fn, *WINDOW, name=name) for tag, name, fn, _, _ in SPACES}
    return root, geom, state, obs


def _close(a, ref, scale) -> float:
    return float(np.max(np.abs(a - ref) / np.maximum(np.abs(ref), scale)))


@oracle
def test_oracle_stencils(x1):
    """The (lat, lon, indices, weights) ``containingTriangleAndBarycentricCoords`` logged, pre-sort."""

    root, geom, _, obs = x1
    rec = np.fromfile(root / "h2a/f64/bary.f64", dtype="<f8").reshape(-1, 9)
    it = BarycentricInterpolator.build(geom, rec[:, 0], rec[:, 1], mode="exact")
    assert rec[:, 8].all() and it.valid.all()
    idx = rec[:, 2:5].astype(np.int64)
    w = rec[:, 5:8]
    order = np.argsort(-w, axis=1, kind="stable")
    np.testing.assert_array_equal(it.index, np.take_along_axis(idx, order, axis=1))
    dw = np.abs(it.weight - np.take_along_axis(w, order, axis=1)).max()
    assert dw == 0.0 if platform.system() == "Linux" else dw < 1e-13


@oracle
@pytest.mark.parametrize("tag", [s[0] for s in SPACES])
def test_oracle_geovals(x1, tag):
    """GeoVaLs against the GOMsaver's binary64 dump and its binary32 file."""

    from netCDF4 import Dataset

    root, geom, state, obs = x1
    ref = _read_geovals_f64(root / f"h2a/f64/geovals_{tag}.nc.f64")
    o = obs[tag]
    it = BarycentricInterpolator.build(geom, o.get_f64("MetaData", "latitude"), o.get_f64("MetaData", "longitude"),
                                       mode="exact")
    mine = gvm.get_values(geom, state, it, ref)
    with Dataset(root / f"h2a/os/geovals_{tag}_0000.nc") as ds:
        ds.set_auto_mask(False)
        f32 = {k: ds[k][:] for k in ds.variables}
    for k, r in ref.items():
        assert mine[k].shape == r.shape, k
        assert _close(mine[k], r, np.abs(r).max() * 1e-3) < HOFX_TOL, k
        np.testing.assert_array_equal(mine[k].astype(np.float32), f32[k].reshape(r.shape), err_msg=k)


@oracle
@pytest.mark.parametrize("mode", ufo.MODES)
def test_oracle_hofx(x1, mode):
    """H(x) against ``ioda::ObsVector::save``'s binary64 dump, obsout's binary32 and the ctest's
    ``H(x)`` Min/Max/RMS lines (17 digits)."""

    from netCDF4 import Dataset

    root, geom, state, obs = x1
    stats = {}
    for line in (root / "h2a/h2a_hofx3d.run.ref").read_text().splitlines():
        if " nobs= " in line:
            name, rest = line.split(" nobs= ")
            stats[name] = rest
    for tag, name, _, sim, operator in SPACES:
        o = obs[tag]
        term = HexObsTerm(geom, state, [ObsSpaceConfig(o, sim, operator, None if tag != "sfc" else {"name": "Identity"})],
                          mode=mode) if tag != "sfc_uv" or mode == "correct" else None
        if term is None:   # exact mode refuses VertInterp's linear operator with a GeoVaL scaling field
            op = ufo.make_operator(operator, sim, mode=mode)
            it = BarycentricInterpolator.build(geom, o.get_f64("MetaData", "latitude"), o.get_f64("MetaData", "longitude"),
                                               mode=mode)
            h = op.simulate(gvm.get_values(geom, state, it, op.geovars), o)
        else:
            h = term.spaces[0].hofx
        ref = _read_obsvec_f64(root / f"h2a/f64/obsvec_{name.replace(',', '_').replace(' ', '_')}_hofx.f64")
        present = ref != MISSING
        np.testing.assert_array_equal(present, h != MISSING)
        if mode == "correct" and tag == "sfc":
            assert _close(h[present], ref[present], 0.0) < 2e-7      # binary64 against UFO's binary32
            continue
        scale = np.sqrt(np.mean(ref[present] ** 2))
        assert _close(h[present], ref[present], scale) < HOFX_TOL, tag
        if mode != "exact":
            continue
        if WORD_EXACT:
            np.testing.assert_array_equal(h, ref, err_msg=tag)
        with Dataset(root / f"h2a/os/obsout_{tag}.nc4") as ds:
            ds.set_auto_mask(False)
            for j, v in enumerate(sim):
                f = ds["hofx"][v][:]
                np.testing.assert_array_equal(np.where(h[:, j] == MISSING, f, h[:, j].astype(np.float32)), f)
        vals = h[present]
        sq = np.where(present, h * h, 0.0)
        term = np.zeros(h.shape[0])
        for j in range(h.shape[1]):                       # ioda dotProductImpl: per location, then over locations
            term = term + sq[:, j]
        rms = np.sqrt(np.cumsum(term)[-1] / vals.size)
        line = f"{vals.size} Min={vals.min():.16e}, Max={vals.max():.16e}, RMS={rms:.16e}"
        if WORD_EXACT:
            assert line == stats[name], (tag, line, stats[name])


@oracle
def test_oracle_3dvar_geovals(x1):
    """The 3dvar ctest's background GeoVaLs (``geoval_out_0000.nc``, Surface U,V), binary32 word for word."""

    from netCDF4 import Dataset

    root, geom, state, obs = x1
    path = root / "run1/geoval_out_0000.nc"
    if not path.exists():
        pytest.skip("no run1/geoval_out_0000.nc (3dvar ctest output)")
    o = obs["sfc_uv"]
    it = BarycentricInterpolator.build(geom, o.get_f64("MetaData", "latitude"), o.get_f64("MetaData", "longitude"),
                                       mode="exact")
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        ref = {k: ds[k][:] for k in ds.variables}
    mine = gvm.get_values(geom, state, it, ref)
    for k, r in ref.items():
        np.testing.assert_array_equal(mine[k].astype(np.float32), r, err_msg=k)


@oracle
def test_oracle_obs_term_dot(x1):
    root, geom, state, obs = x1
    cfg = [ObsSpaceConfig(obs[tag], sim, op, {"name": "Identity"} if tag == "sfc" else None)
           for tag, _, _, sim, op in SPACES]
    term = HexObsTerm(geom, state, cfg)
    rng = np.random.default_rng(9)
    dx = {n: rng.standard_normal(geom.n_cells if n in vc.SURFACE else (geom.n_cells, geom.n_levels))
          for n in vc.ANALYSIS_VARIABLES}
    dy = rng.standard_normal(term.d.size)
    x = term.ad(dy)
    assert _dot_ok(float(np.sum(term.tl(dx) * dy)), sum(float(np.sum(dx[k] * x[k])) for k in x)) < DOT_TOL


def test_repeated_space_names_keep_every_jo(geom, state, spaces):
    # two obs spaces named sfc: jo_nonlinear keyed by name dropped one (torch-hex TH35-TH40)
    term = HexObsTerm(geom, state, spaces)
    assert term.names == ["sondes", "gnssro", "sfc_uv", "sfc[3]", "sfc[4]"]
    jo = term.jo_nonlinear()
    assert list(jo) == term.names
    assert jo["sfc[3]"] == term.spaces[3].jo_nonlinear() and jo["sfc[4]"] == term.spaces[4].jo_nonlinear()
    # err_obs: the obs errors before any Huber reweighting, as each space's (torch-hex TH40a)
    np.testing.assert_array_equal(term.err_obs, np.concatenate([s.err_obs for s in term.spaces]))
