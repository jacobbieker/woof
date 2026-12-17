"""woof.hex.var (H2c): UFO quality control in hex 3D-Var, and Huber VarQC (opt-in).

The synthetic tests run everywhere.  The MPAS-JEDI 4.0.1 parity tests (the bump opt-in, as H3's)
run when ``WOOF_ENABLE_BUMP=1`` and ``WOOF_MPASJEDI_H2C_DATA`` names a directory laid out as
``WOOF_MPASJEDI_H3_DATA`` (tests/test_hex_var_h3_bump.py) plus ``obs/satwind_obs_2018041500_m.nc4``
and what ``tools/mpasjedi_oracle/dump_h2c.sh`` writes under ``h2c/`` (``states/``, ``os/`` and
``h2c_3dvar.run``).  On pb: /mnt/NVME1/woof-work/mpasjedi/dumps/h2c.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import filters as fl
from woof.hex.var import varchange as vc
from woof.hex.var.interp import MISSING, MISSING_F32
from woof.hex.var.ioda import ObsSpace
from woof.hex.var.obs import HexObsTerm, ObsSpaceConfig

F32 = np.float32


def _obs(groups: dict, n: int) -> ObsSpace:
    return ObsSpace(name="t", groups=groups, n_locs_file=n, keep=np.ones(n, dtype=bool))


def _data(groups, simulated, n, hofx=None, geovals=None) -> fl.FilterData:
    obs = _obs(groups, n)
    return fl.FilterData(obs, tuple(simulated), fl.QCState.initial(obs, simulated), geovals=geovals, hofx=hofx)


# ---------------------------------------------------------------------------------------------
# filters, one at a time
# ---------------------------------------------------------------------------------------------
def test_preqc_domain_and_stage():
    n = 6
    g = {"ObsValue": {"x": np.arange(n, dtype=np.float32)}, "ObsError": {"x": np.ones(n, np.float32)},
         "PreQC": {"x": np.array([0, 3, 4, fl.MISSING_INT, -1, 2], dtype=np.int32)},
         "MetaData": {"height": np.array([-1, 0, 100, 30000, 30001, MISSING_F32], dtype=np.float32)}}
    d = _data(g, ["x"], n)
    f = fl.ObsFilters([{"filter": "PreQC", "maxvalue": 3},
                       {"filter": "Domain Check", "where": [{"variable": {"name": "MetaData/height"},
                                                              "minvalue": 0, "maxvalue": 30000}]}], ["x"])
    assert [x.stage for x in f.filters] == ["pre", "pre"]
    f.pre(d, 0)
    # PreQC: missing, > 3 and < 0 rejected; Domain Check: bounds inclusive, a missing value is inside
    assert d.qc.flags[:, 0].tolist() == [fl.DOMAIN, 0, fl.PREQC, fl.PREQC, fl.PREQC, 0]
    # without "apply at iterations" a filter runs at iteration 0 only, and flags persist
    d2 = _data(g, ["x"], n)
    f.pre(d2, 1)
    assert d2.qc.flags[:, 0].tolist() == [0] * n


def test_where_tests_combine_one_by_one_and_refusals():
    n = 5
    g = {"ObsValue": {"x": np.zeros(n, np.float32)}, "ObsError": {"x": np.array([1, 1, 1, 1, MISSING], np.float64)},
         "MetaData": {"k": np.array([1, 2, 3, fl.MISSING_INT, 2], dtype=np.int32),
                      "h": np.array([0, 5, 10, 15, 20], dtype=np.float32)}}
    d = _data(g, ["x"], n)
    # a float64 missing error is binary32 missing, not a huge error
    assert d.qc.obserr[4, 0] == MISSING_F32
    # is_not_in drops a missing value (processWhereIsNotIn)
    m = fl.process_where([{"variable": {"name": "MetaData/k"}, "is_not_in": [2]}], d)
    assert m.tolist() == [True, False, True, False, False]
    # under "or" each test of a clause joins on its own: h >= 10 or k in {1}
    m = fl.process_where([{"variable": {"name": "MetaData/k"}, "is_in": [1]},
                          {"variable": {"name": "MetaData/h"}, "minvalue": 10}], d, "or")
    assert m.tolist() == [True, False, True, True, True]
    with pytest.raises(fl.FilterRefusal):
        fl.process_where([{"variable": {"name": "MetaData/h"}, "is_in": [1]}], d)
    with pytest.raises(fl.FilterRefusal):
        fl.make_filter({"filter": "Bounds Check", "maxvalue": 1,
                        "actions": [{"name": "reject"}, {"name": "inflate error", "inflation factor": 2}]}, ("x",))
    with pytest.raises(fl.FilterRefusal):
        fl.make_filter({"filter": "Bounds Check", "maxvalue": 1,
                        "filter variables": [{"name": "x", "channels": "1-3"}]}, ("x",))


def test_background_check_is_binary32_and_rejects_only_passing():
    n = 5
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    err = np.array([1.0, 0.5, 2.0, 1.0, MISSING_F32], dtype=np.float32)
    hofx = np.array([[1.0 + 3.0], [2.0 - 1.6], [3.0 + 5.9], [4.0 + 3.1], [5.0]])
    g = {"ObsValue": {"x": y}, "ObsError": {"x": err}}
    d = _data(g, ["x"], n, hofx=hofx)
    d.qc.flags[3, 0] = fl.PREQC
    fl.make_filter({"filter": "Background Check", "threshold": 3}, ["x"]).run(d)
    # |H(x) - y| > 3 sigma: 3.0 is not > 3; 1.6 > 1.5; 5.9 <= 6; loc 3 was already rejected
    assert d.qc.flags[:, 0].tolist() == [0, fl.FGUESS, 0, fl.PREQC, 0]
    d = _data(g, ["x"], n, hofx=hofx)
    fl.make_filter({"filter": "Background Check", "threshold": 3, "absolute threshold": 2.5}, ["x"]).run(d)
    assert d.qc.flags[:, 0].tolist() == [fl.FGUESS, fl.FGUESS, fl.FGUESS, fl.FGUESS, 0]
    assert fl.make_filter({"filter": "Background Check", "threshold": 3}, ["x"]).stage == "post"
    with pytest.raises(fl.FilterRefusal):
        fl.make_filter({"filter": "Background Check"}, ["x"])


def test_bounds_difference_actions_and_amv_functions():
    n = 4
    u = np.array([3.0, 200.0, -2.0, 10.0], dtype=np.float32)
    v = np.array([4.0, 0.0, 1.0, MISSING_F32], dtype=np.float32)
    g = {"ObsValue": {"windEastward": u, "windNorthward": v},
         "ObsError": {"windEastward": np.full(n, 2.0, np.float32), "windNorthward": np.full(n, 2.0, np.float32)},
         "MetaData": {"pressure": np.array([30000, 50000, 90000, 20000], dtype=np.float32),
                      "stationElevation": np.array([0, 100, 900, MISSING_F32], dtype=np.float32)},
         "ObsType": {"windEastward": np.array([245, 245, 244, 1], dtype=np.int32),
                     "windNorthward": np.array([245, 245, 244, 1], dtype=np.int32)}}
    sim = ["windEastward", "windNorthward"]
    hofx = np.stack([u + 1.0, np.where(v == MISSING_F32, 0.0, v - 1.0)], axis=1).astype(np.float64)
    gv = {"height_above_mean_sea_level_at_surface": np.array([[0.0], [700.0], [300.0], [0.0]])}
    d = _data(g, sim, n, hofx=hofx, geovals=gv)
    vel = fl.obs_function("Velocity", d, {})
    assert vel[0] == F32(5.0) and vel[3] == MISSING_F32
    # one test variable flags every filter variable
    fl.make_filter({"filter": "Bounds Check", "test variables": [{"name": "ObsFunction/Velocity"}],
                    "maxvalue": 130.0}, sim).run(d)
    # (a missing test value is out of bounds: UFO's default "treat missing as out of bounds")
    assert d.qc.flags[:, 0].tolist() == [0, fl.BOUNDS, 0, fl.BOUNDS]
    assert d.qc.flags[:, 1].tolist() == [0, fl.BOUNDS, 0, fl.BOUNDS]
    dc = fl.make_filter({"filter": "Difference Check", "reference": "MetaData/stationElevation",
                         "value": "GeoVaLs/height_above_mean_sea_level_at_surface", "threshold": 500}, sim)
    assert dc.stage == "prior" and dc.geovars() == {"height_above_mean_sea_level_at_surface"}
    dc.run(d)
    # 600 > 500 (already rejected), -600 < -500; a missing reference flags (here already rejected)
    assert d.qc.flags[:, 0].tolist() == [0, fl.BOUNDS, fl.DIFFREF, fl.BOUNDS]
    pa = fl.make_filter({"filter": "Perform Action", "where": [{"variable": {"name": "MetaData/pressure"},
                                                                 "maxvalue": 40000}],
                         "action": {"name": "inflate error", "inflation factor": 1.5}}, sim)
    pa.run(d)
    assert d.qc.obserr[:, 0].tolist() == [3.0, 2.0, 2.0, 2.0]  # only passing observations inflate
    # LNVD, direction difference and WindsSPDBCheck on hand values
    lnvd = fl.obs_function("SatWindsLNVDCheck", d, {})
    assert np.isclose(lnvd[0], np.sqrt(2.0) / np.log(5.0), rtol=1e-6)
    ang = fl.obs_function("WindDirAngleDiff", d, {"minimum_uv": 3.5})
    assert ang[2] == 0.0 and 0.0 < ang[0] < 20.0
    o = {"wndtype": [244, 245], "cgross": [2.5, 1.3], "error_min": [1.4, 1.4], "error_max": [20.0, 20.0],
         "variable": "windEastward"}
    spdb = fl.obs_function("WindsSPDBCheck", d, o)
    # loc 0: speed obs 5 < bg hypot(4, 3) = 5? equal -> no 0.7; threshold cgross * err * |du| / residual
    assert np.isclose(spdb[0], 1.3 * 3.0 * (1.0 / np.sqrt(2.0)), rtol=1e-6)
    assert spdb[1] == F32(1e20) and spdb[3] == F32(1e20)   # rejected; type not listed
    with pytest.raises(fl.FilterRefusal):
        fl.make_filter({"filter": "Thinning"}, sim)
    with pytest.raises(fl.FilterRefusal):
        fl.make_filter({"filter": "Bounds Check", "maxvalue": 1, "bogus": 2}, sim)


def test_roobserror_ncep():
    z = np.array([5000.0, 15000.0, 5000.0], dtype=np.float32)
    lat = np.array([45.0, 5.0, 5.0], dtype=np.float32)
    g = {"ObsValue": {"atmosphericRefractivity": np.ones(3, np.float32)},
         "ObsError": {"atmosphericRefractivity": np.ones(3, np.float32)},
         "MetaData": {"height": z, "latitude": lat}}
    d = _data(g, ["atmosphericRefractivity"], 3)
    d.qc.flags[2, 0] = fl.DOMAIN
    fl.make_filter({"filter": "ROobserror", "errmodel": "NCEP", "variable": "refractivity"},
                   ["atmosphericRefractivity"]).run(d)
    h = np.array([5.0, 15.0])
    ref = [1 / np.exp(-1.321 + 0.341 * h[0] - 0.005 * h[0] ** 2), 1 / np.exp(2.013 - 0.060 * h[1] + 0.0045 * h[1] ** 2)]
    assert np.allclose(d.qc.obserr[:2, 0], ref, rtol=1e-6)
    assert d.qc.obserr[2, 0] == MISSING_F32


# ---------------------------------------------------------------------------------------------
# filters in the obs term and the 3D-Var
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def setup():
    import tests.test_hex_var_h2a as h2a

    geom = h2a.geom.__wrapped__()
    state = h2a.state.__wrapped__(geom)
    spaces = h2a.spaces.__wrapped__()
    return h2a, geom, state, spaces


def test_obs_term_with_filters(setup):
    h2a, geom, state, spaces = setup
    son = spaces[0]
    plain = HexObsTerm(geom, state, [son])
    same = HexObsTerm(geom, state, [ObsSpaceConfig(son.obs, son.simulated, son.operator, filters=[])])
    for a in ("d", "err", "mask"):
        assert np.array_equal(getattr(plain, a), getattr(same, a))  # no filters: H3's words
    flt = [{"filter": "Background Check", "apply at iterations": "0,1", "threshold": 1.0}]
    t = HexObsTerm(geom, state, [ObsSpaceConfig(son.obs, son.simulated, son.operator, filters=flt)])
    qc = t.qc_states[0]
    assert np.array_equal(t.mask, (qc.flags == 0).ravel() & plain.mask)
    assert 0 < (qc.flags == fl.FGUESS).sum() < qc.flags.size
    z = np.abs(plain.d / plain.err)[plain.mask]
    assert (qc.flags == fl.FGUESS).sum() == int((z > 1.0 + 1e-6).sum()) or abs(
        (qc.flags == fl.FGUESS).sum() - (z > 1.0).sum()) <= 2
    # the dot test holds on the filtered term
    rng = np.random.default_rng(1)
    x = h2a._increment(geom, rng)
    y = rng.standard_normal(t.d.size)
    lhs, rhs = float(np.dot(t.tl(x), y)), h2a._dot(x, t.ad(y))
    assert h2a._dot_ok(lhs, rhs) < 1e-13
    # the QC state carries: the next loop starts from these flags and keeps them
    t2 = HexObsTerm(geom, state, [ObsSpaceConfig(son.obs, son.simulated, son.operator, filters=flt)],
                    qc=[qc], iteration=1)
    assert np.array_equal(t2.qc_states[0].flags, qc.flags)


def test_huber_irls_reaches_the_huber_minimum():
    from scipy.optimize import minimize_scalar

    y = np.array([0.1, -0.2, 0.3, 6.0, 0.0])
    sig, b, delta = 0.5, 4.0, 1.5

    def J(x):
        return 0.5 * x * x / b + float(np.sum(fl.huber_rho((y - x) / sig, delta)))

    x = 0.0
    for _ in range(60):
        e = fl.huber_error(np.full(y.size, sig), y - x, delta)
        w = 1.0 / (e * e)
        x = float(np.sum(w * y) / (1.0 / b + np.sum(w)))
    best = minimize_scalar(J, bounds=(-5, 5), method="bounded", options={"xatol": 1e-12}).x
    assert abs(x - best) < 1e-8
    # the reweighted quadratic has the Huber gradient at the state it was built about
    x0 = 0.4
    e = fl.huber_error(np.full(y.size, sig), y - x0, delta)
    g_q = -float(np.sum((y - x0) / (e * e)))
    z = (y - x0) / sig
    g_h = -float(np.sum(np.clip(z, -delta, delta))) / sig
    assert abs(g_q - g_h) < 1e-12
    with pytest.raises(fl.FilterRefusal):
        fl.huber_options({"huber": -1})


def _threedvar(geom, state, spaces):
    from woof.hex.var import bmatrix as bm
    from woof.hex.var.threedvar import HexThreeDVar

    class Scaled:
        variables = vc.ANALYSIS_VARIABLES

        def multiply(self, x):
            return {n: 0.25 * x[n] for n in self.variables}

    n, nlev = geom.n_cells, geom.n_levels
    sd = {v: np.ones(n if v in vc.SURFACE else (n, nlev)) for v in vc.ANALYSIS_VARIABLES}
    sd[vc.PS] = sd[vc.PS] * 100.0
    sd[vc.SH] = sd[vc.SH] * 1e-3
    B = bm.NicasB(Scaled(), [bm.StdDevBlock(sd)])
    s = dict(state)
    s[vc.QV] = vc.q_to_w(s[vc.SH])
    s[vc.TH] = s[vc.T] * (100000.0 / s[vc.P]) ** 0.2857
    s[vc.RHO] = s[vc.P] / (287.0 * s[vc.T])
    return HexThreeDVar(geom, s, B, spaces, mode="correct")


def test_threedvar_carries_qc_and_huber(setup):
    h2a, geom, state, spaces = setup
    son = spaces[0]
    base = _threedvar(geom, state, [son]).run((3, 3), tolerance=1e-8)
    same = _threedvar(geom, state, [ObsSpaceConfig(son.obs, son.simulated, son.operator)]).run((3, 3), tolerance=1e-8)
    assert base.final.j == same.final.j and base.qc == [None]
    flt = [{"filter": "Background Check", "apply at iterations": "0,1,2", "threshold": 1.5}]
    r = _threedvar(geom, state, [ObsSpaceConfig(son.obs, son.simulated, son.operator, filters=flt)]).run(
        (3, 3), tolerance=1e-8)
    n0, n1, nf = (r.loops[0].evaluation.nobs["sondes"], r.loops[1].evaluation.nobs["sondes"], r.final.nobs["sondes"])
    assert n0 < base.loops[0].evaluation.nobs["sondes"] and nf <= n1 <= n0
    assert int((r.qc[0].flags == 0).sum()) == nf
    hub = _threedvar(geom, state, [ObsSpaceConfig(son.obs, son.simulated, son.operator, varqc={"huber": 1.0})]).run(
        (3, 3, 3), tolerance=1e-8)
    js = [lp.evaluation.j for lp in hub.loops[1:]] + [hub.final.j]
    assert hub.loops[0].evaluation.jo["sondes"] < base.loops[0].evaluation.jo["sondes"]
    assert js[-1] <= js[0] * (1 + 1e-9)


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1 parity (bump opt-in)
# ---------------------------------------------------------------------------------------------
H2C_DATA = os.environ.get("WOOF_MPASJEDI_H2C_DATA")


@pytest.fixture(scope="module")
def oracle():
    if not H2C_DATA:
        pytest.skip("WOOF_MPASJEDI_H2C_DATA is not set")
    from woof import optin

    if optin.unavailable_reason("bump") is not None:
        pytest.skip(optin.unavailable_reason("bump"))
    return Path(H2C_DATA)


def _spaces_h2c(data: Path):
    import yaml

    from woof.hex.var import ioda

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "tools/mpasjedi_oracle/h2c/3dvar_h2c.yaml").read_text())
    files = {"Radiosonde": "sondes_obs_2018041500_m.nc4", "GnssroRefNCEP": "gnssro_obs_2018041500_s.nc4",
             "SfcCorrected": "sfc_obs_2018041500_m.nc4", "Satwind": "satwind_obs_2018041500_m.nc4"}
    out = []
    for o in cfg["cost function"]["observations"]["observers"]:
        name = o["obs space"]["name"]
        space = ioda.read_obs_space(data / "obs" / files[name], "2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z",
                                    name=name)
        op = dict(o["obs operator"])
        op.pop("observation alias file", None)
        lin = o.get("linear obs operator")
        if lin:
            lin = dict(lin)
            lin.pop("observation alias file", None)
        out.append(ObsSpaceConfig(space, o["obs space"]["simulated variables"], op, lin,
                                  filters=o.get("obs filters") or []))
    return out


@pytest.fixture(scope="module")
def run_h2c(oracle):
    from woof.hex.var import bmatrix as bm
    from woof.hex.var import increment_io as io
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.threedvar import BACKGROUND_FIELDS, HexThreeDVar

    geom = HexVarGeometry.from_mpas_file(oracle / "x1.2562.invariant.nc")
    bg = io.read_fields(oracle / "mpasout.2018-04-15_00.00.00.nc", BACKGROUND_FIELDS, optional=("u10", "v10"))
    B = bm.NicasB.from_files(oracle / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc",
                             oracle / "bump" / "mpas.stddev.2018-04-15_00.00.00.nc")
    spaces = _spaces_h2c(oracle)
    return spaces, HexThreeDVar(geom, bg, B, spaces, mode="exact").run((10, 10), tolerance=1e-10)


def _jo_log(path: Path) -> list[dict[str, tuple[float, int]]]:
    """Each nonlinear evaluation's Jo lines from the test channel: {obs space: (Jo, nobs)}."""

    num = r"([-+0-9.eE]+)"
    rows = re.findall(r"Nonlinear Jo\((\w+)\) = " + num + r", nobs = (\d+)", path.read_text())
    return [{n: (float(j), int(k)) for n, j, k in rows[i:i + 4]} for i in range(0, len(rows), 4)]


def test_oracle_qc_flags_and_errors(oracle, run_h2c):
    from netCDF4 import Dataset

    spaces, res = run_h2c
    tags = {"Radiosonde": "sondes", "GnssroRefNCEP": "gnssroref", "SfcCorrected": "sfc", "Satwind": "satwind"}
    for sp, qc in zip(spaces, res.qc):
        with Dataset(oracle / "h2c/os" / f"obsout_h2c_3dvar_{tags[sp.obs.name]}.nc4") as ds:
            ds.set_auto_mask(False)
            for j, v in enumerate(sp.simulated):  # obsout holds the window's locations only
                flags = np.asarray(ds["EffectiveQC2"][v][:])
                err = np.asarray(ds["EffectiveError2"][v][:])
                assert np.array_equal(qc.flags[:, j], flags), (sp.obs.name, v)
                assert np.array_equal(np.where(flags == 0, qc.obserr[:, j], 0), np.where(flags == 0, err, 0)), \
                    (sp.obs.name, v)


def test_oracle_costs(oracle, run_h2c):
    _spaces, res = run_h2c
    ref = _jo_log(oracle / "h2c/h2c_3dvar.run.ref")
    ours = [lp.evaluation for lp in res.loops] + [res.final]
    assert len(ref) == len(ours)
    for r, e in zip(ref, ours):
        for name, (jo, nobs) in r.items():
            assert e.nobs[name] == nobs, name
            assert abs(e.jo[name] - jo) <= 1e-10 * max(1.0, abs(jo)), (name, e.jo[name], jo)


def test_oracle_increments_and_analysis(oracle, run_h2c):
    from netCDF4 import Dataset

    from woof.hex.var.increment_io import read_analysis_increment
    from woof.hex.var.threedvar import analysis_fields

    def rel(a, b):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        return float(np.abs(a - b).max() / np.abs(b).max())

    _spaces, res = run_h2c
    states, date = oracle / "h2c" / "states", "2018-04-15_00.00.00"
    for k, lp in enumerate(res.loops):
        ref = read_analysis_increment(states / f"mpas.h2c_3dvar.inc{k + 1}.{date}.nc")
        for n, v in lp.dx.items():
            assert rel(v, ref[n]) <= 1e-10, (k, n)
    with Dataset(states / f"mpas.h2c_3dvar.{date}.nc") as ds:
        for n, v in analysis_fields(res.state).items():
            if n in ds.variables:
                ref = np.asarray(ds.variables[n][0], np.float64)
                assert rel(np.asarray(v).reshape(ref.shape), ref) <= 1e-10, n
