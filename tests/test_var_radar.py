"""WRFDA radar assimilation (``woof.da.var.radar_wrfda``): the ob.radar file and radial velocity.

The synthetic tests need no data.  The oracle tests compare with compiled WRFDA 4.8.1 runs of
``tools/wrfda_oracle/run_radar.sh`` in ``WOOF_WRFDA481_RADAR_DIR`` (skipped without it); the radar files are
``tests/_var_radar_case.py``'s.
"""

from __future__ import annotations

import math
import os
import re
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

from woof.da.var import fgat as fm
from woof.da.var import innov_wrfda as iw
from woof.da.var import obs_wrfda as ow
from woof.da.var import radar_wrfda as rw
from woof.da.var.obs_wrfda import MISSING_DATA, WrfdaObs

W = {"time_window_min": "2008-02-05_11:00:00", "time_window_max": "2008-02-05_13:00:00"}
DATE = "2008-02-05_12:00:00"


class _Proj:
    """x = lon, y = lat (grid coordinates), as :class:`LambertWRFDA`."""

    def __init__(self, nx, ny):
        self.ide, self.jde = nx, ny

    def llxy(self, lat, lon):
        return float(lon), float(lat)


def _xb(seed=0, nx=9, ny=8, nz=12):
    rng = np.random.default_rng(seed)
    h = np.linspace(80.0, 15000.0, nz) + 30.0 * rng.random((nx, ny, 1))
    p = 1.0e5 * np.exp(-h / 7500.0)
    t = 290.0 - 0.0065 * h
    qrn = np.where(rng.random((nx, ny, nz)) < 0.5, 0.0, 2e-3 * rng.random((nx, ny, nz)))
    qrn[:4, :4, :6] = 1.5e-3
    return {"h": h, "p": p, "t": t, "rho": p / (287.0 * t), "q": 5e-3 * np.exp(-h / 2500.0), "qrn": qrn,
            "u": rng.normal(5.0, 3.0, h.shape), "v": rng.normal(-2.0, 3.0, h.shape),
            "w": rng.normal(0.0, 0.5, (nx, ny, nz + 1)), "psac": np.full((nx, ny), 95000.0), "ptop": 5000.0,
            "ds": 3000.0}


def _report(x, y, height, rv, *, qc=None, err=None, rf=None, date=DATE):
    n = len(height)
    return rw.RadarReport(date=date, lat=y, lon=x, height=np.asarray(height, float), rv=np.asarray(rv, float),
                          rv_qc=np.zeros(n, int) if qc is None else np.asarray(qc),
                          rv_error=np.ones(n) if err is None else np.asarray(err, float),
                          rf=np.full(n, 30.0) if rf is None else np.asarray(rf, float),
                          rf_qc=np.zeros(n, int), rf_error=np.full(n, 2.0))


HEIGHTS = (10.0, 500.0, 2500.0, 6000.0, 30000.0)


def _site(reports, name="AAAA"):
    return rw.RadarSite(name=name, lat=4.25, lon=3.5, elv=120.0, date=DATE, reports=reports)


def _case(seed=0):
    xb = _xb(seed)
    nx, ny, _ = xb["t"].shape
    reps = [_report(2.3, 2.6, HEIGHTS, [1.0, 2.0, 3.0, 4.0, 5.0]),
            _report(3.7, 2.2, HEIGHTS, [1.0, -3.0, -888888.0, 4.0, 5.0], err=[1, 0, 1, -888888.0, 1]),
            _report(6.4, 5.5, HEIGHTS[1:3], [2.0, -999.99], rf=[-999.99, 20.0])]
    return [_site(reps)], _Proj(nx, ny), xb


# --------------------------------------------------------------------------- the file
def test_file_round_trip(tmp_path):
    sites, _, _ = _case()
    sites.append(_site([], name="LONGRADARNAME"))
    p = rw.write_ob_radar(tmp_path / "ob.radar", sites)
    lines = p.read_text().splitlines()
    assert int(lines[0][14:17]) == 2
    head = lines[3]
    assert head[7:19].strip() == "AAAA" and float(head[19:27]) == 3.5 and float(head[29:37]) == 4.25
    assert head[49:68] == DATE and int(head[68:74]) == 3
    got = rw.read_ob_radar(p)
    assert [(s.name, s.lat, s.lon, s.elv, len(s.reports)) for s in got] == \
        [("AAAA", 4.25, 3.5, 120.0, 3), ("LONGRADARNAM", 4.25, 3.5, 120.0, 0)]
    for a, b in zip(got[0].reports, sites[0].reports):
        assert (a.lat, a.lon, a.date, a.levels) == (b.lat, b.lon, b.date, b.levels)
        for k in ("height", "rv", "rv_qc", "rv_error", "rf", "rf_qc", "rf_error"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    assert rw.read_ob_radar(rw.write_ob_radar(tmp_path / "empty", [])) == []
    (tmp_path / "short").write_text("\n".join(lines[:9]) + "\n")
    with pytest.raises(ValueError, match="ends early"):
        rw.read_ob_radar(tmp_path / "short")
    (tmp_path / "bad").write_text("nothing here\n")
    with pytest.raises(ValueError, match="no radar count"):
        rw.read_ob_radar(tmp_path / "bad")
    with pytest.raises(ValueError, match="does not fit"):
        rw.write_ob_radar(tmp_path / "x", [_site([_report(1.0, 1.0, [1.0], [1e12])])])


def test_reader_follows_wrfda():
    sites, proj, _ = _case()
    late = _report(3.0, 3.0, [500.0], [1.0], date="2008-02-05_13:00:00")   # the window is [min, max)
    early = _report(3.0, 3.0, [500.0], [1.0], date="2008-02-05_11:00:59")
    out = _report(40.0, 3.0, [500.0], [1.0])
    none = _report(3.0, 3.0, [], [])
    sites[0].reports += [late, early, out, none]
    o = rw.radar_obs(sites, proj, **W)
    t = o.types["radar"]
    assert t.nlocal == 4 and o.ntotal["radar"] == 4 and list(t.info["levels"]) == [5, 5, 2, 1]
    assert (t.info["i"][0], t.info["j"][0]) == (2, 2) and t.info["dx"][0] == pytest.approx(0.3)
    np.testing.assert_array_equal(t.extra["stn_x"], 3.5)
    np.testing.assert_array_equal(t.extra["stn_elv"], 120.0)
    f = t.fields["rv"]
    np.testing.assert_array_equal(f.error[5:10], [1.0, 1.0, 1.0, 1.0, 1.0])   # 0 and missing errors are 1
    assert f.qc[7] == MISSING_DATA and f.qc[6] == 0


# --------------------------------------------------------------------------- innovations
def _vr_by_hand(xb, x, y, height, site):
    """Radial velocity from the formula, bilinear then linear in height."""
    i, j = int(x) - 1, int(y) - 1
    a, b = x - int(x), y - int(y)

    def col(f):
        return (1 - b) * ((1 - a) * f[i, j] + a * f[i + 1, j]) + b * ((1 - a) * f[i, j + 1] + a * f[i + 1, j + 1])

    h = col(xb["h"])
    at = {k: np.interp(height, h, col(xb[k])) for k in ("u", "v", "p", "rho", "qrn")}
    at["w"] = np.interp(height, h, col(0.5 * (xb["w"][..., 1:] + xb["w"][..., :-1])))
    qr = 1000.0 * at["qrn"]
    vt = 5.4 * (1.0e5 / at["p"]) ** 0.4 * qr ** 0.125 * at["rho"] ** 0.125 if qr > 0.01 else 0.0
    dx, dy, dz = xb["ds"] * (x - site.lon), xb["ds"] * (y - site.lat), height - site.elv
    return (at["u"] * dx + at["v"] * dy + (at["w"] - vt) * dz) / math.sqrt(dx * dx + dy * dy + dz * dz), vt


def test_innovations_are_the_formula():
    sites, proj, xb = _case()
    obs = rw.radar_obs(sites, proj, **W)
    t = rw.innovations(obs, xb, options=rw.RadarOptions(check_max_iv=False)).types["radar"]
    f, rows, fell = t.fields["rv"], 0, 0
    for n, r in enumerate(sites[0].reports):
        for k in range(r.levels):
            m = rows + k
            inside = 80.0 < r.height[k] < 15000.0
            assert (t.extra["height_qc"][m] == -6) == (not inside)
            if not inside or r.rv[k] in (-888888.0, -999.99):
                assert f.inv[m] == 0.0 and (f.qc[m] == MISSING_DATA) == (inside or r.rv[k] == -888888.0)
                continue
            vr, vt = _vr_by_hand(xb, r.lon, r.lat, r.height[k], sites[0])
            fell += vt > 0
            assert f.inv[m] == pytest.approx(r.rv[k] - vr, rel=1e-11, abs=1e-12) and f.qc[m] == 0
        rows += r.levels
    assert fell >= 2


def test_max_error_check():
    sites, proj, xb = _case()
    obs = rw.radar_obs(sites, proj, **W)
    free = rw.innovations(obs, xb, options=rw.RadarOptions(check_max_iv=False)).types["radar"].fields["rv"]
    tight = rw.innovations(obs, xb, options=rw.RadarOptions(max_error_rv=1.0)).types["radar"].fields["rv"]
    bad = (np.abs(free.inv) > free.error) & (free.qc >= 0)
    assert bad.any() and not bad.all()
    np.testing.assert_array_equal(tight.qc[bad], rw.FAILS_ERROR_MAX)
    np.testing.assert_array_equal(tight.inv[bad], 0.0)
    np.testing.assert_array_equal(tight.inv[~bad], free.inv[~bad])
    off = rw.innovations(obs, dict(xb, qsn=xb["qrn"], qgr=xb["qrn"]),
                         options=rw.RadarOptions(use_rv=False, use_rhv=True)).types["radar"].fields["rv"]
    assert not off.inv.any() and not (off.qc >= 0).any()
    with pytest.raises(ValueError, match="nothing to assimilate"):
        rw.RadarOptions(use_rv=False)
    # levels outside the model column are not in the term's statistics
    t = rw.innovations(obs, xb)
    outside = t.types["radar"].extra["height_qc"] == -6
    assert outside.any() and not rw.RadarTerm(t, xb).mask[outside].any()


def test_reader_takes_trimmed_level_lines(tmp_path):
    sites, _, _ = _case()
    p = rw.write_ob_radar(tmp_path / "ob.radar", sites)
    lines = p.read_text().splitlines()
    k = next(i for i, s in enumerate(lines) if s.startswith("FM-128")) + 1
    lines[k] = lines[k][:43]
    p.write_text("\n".join(lines) + "\n")
    r = rw.read_ob_radar(p)[0].reports[0]
    assert r.rv[0] == 1.0 and r.rf[0] == 0.0 and r.rf_qc[0] == 0


def _hydro_xb(seed=0):
    xb = _xb(seed)
    rng = np.random.default_rng(seed + 50)
    for k in ("qsn", "qgr"):
        xb[k] = np.where(xb["t"] < 280.0, 1e-3 * rng.random(xb["t"].shape), 0.0)
    return xb


def test_retrieval_inverts_the_reflectivity():
    """The retrieved species' reflectivity adds up to the observation's, whatever the temperature."""
    tc = np.array([12.0, 5.0, 3.0, 0.5, 0.0, -2.0, -5.0, -20.0])
    rho = np.linspace(1.2, 0.6, tc.size)
    for dbz in (-15.0, 30.0, 64.0):
        q = rw.retrieve(np.full(tc.size, dbz), tc, rho)
        np.testing.assert_allclose(rw.background_dbz(*(np.nan_to_num(v) for v in q), tc, rho), dbz, rtol=1e-12)
    np.testing.assert_array_equal(np.isnan(q[0]), [False] * 6 + [True] * 2)
    np.testing.assert_array_equal(np.isnan(q[1]), [True] * 2 + [False] * 6)
    np.testing.assert_array_equal(np.isnan(q[2]), np.isnan(q[1]))
    np.testing.assert_array_equal(rw.retrieve(np.array([80.0]), tc[:1], rho[:1])[0],
                                  rw.retrieve(np.array([65.0]), tc[:1], rho[:1])[0])
    # exact mode keeps WRFDA's zero snow at exactly 0 degrees C
    want = [v.copy() for v in q]
    want[1][4] = 0.0
    for a, b in zip(rw.retrieve(np.full(tc.size, 64.0), tc, rho, exact=True), want):
        np.testing.assert_array_equal(a, b)


def test_retrieved_innovations(monkeypatch):
    sites, proj, _ = _case()
    xb = _hydro_xb()
    obs = rw.radar_obs(sites, proj, **W)

    def run(**kw):
        return rw.innovations(obs, xb, options=rw.RadarOptions(use_rhv=True, **kw)).types["radar"]

    t = run()
    x = t.extra
    inside = x["height_qc"] != -6
    dbz = np.concatenate([r.rf for r in sites[0].reports])
    null = inside & (dbz == -999.99)
    assert null.sum() == 1
    zero = np.zeros(1)
    for v, name in zip(rw.RHV, ("qrn", "qsn", "qgr")):
        f = t.fields[v]
        assert (f.qc[null] == rw.NOT_NEEDED).all() and (f.qc[~inside] == MISSING_DATA).all()
        used = f.qc >= 0
        assert used.any() and np.all((f.error[used] >= 0.0005) & (f.error[used] <= 0.001))
        one = rw.RadarOptions(use_rhv=True, rhv_errors=(0.2, 0.1, 0.3))
        g = rw.innovations(obs, xb, options=one).types["radar"].fields[v]
        np.testing.assert_array_equal(g.error[used], one.rhv_errors[rw.RHV.index(v)] * 0.001)
        np.testing.assert_array_equal(g.inv, f.inv)
    # an echo-free level: WRFDA's -15 dBZ against a first guess with rain, nothing against a dry one
    n = run(null_echo=True)
    assert n.extra["bg_rf"][null] > -15.0 and any((n.fields[v].qc[null] >= 0).all() for v in rw.RHV)
    dry = rw.innovations(obs, dict(xb, qrn=0 * xb["qrn"], qsn=0 * xb["qsn"], qgr=0 * xb["qgr"]),
                         options=rw.RadarOptions(use_rhv=True, null_echo=True)).types["radar"]
    assert all((dry.fields[v].qc[null] == rw.NOT_NEEDED).all() for v in rw.RHV + ("rf",))
    # exact mode retrieves zero from it, as WRFDA does with radar_non_precip_opt = 0
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    e = run()
    kinds = [v for v in rw.RHV if (e.fields[v].qc[null] >= 0).all()]
    assert kinds
    for v, name in zip(rw.RHV, ("qrn", "qsn", "qgr")):
        if v in kinds and name == "qrn":
            np.testing.assert_allclose(e.fields[v].inv[null], zero - e.extra["model_qrn"][null], rtol=1e-12)
    for kw, match in ((dict(rhv_errors=(1.0, 2.0)), "three positive"), (dict(use_rhv=False, null_echo=True), "belong")):
        with pytest.raises(ValueError, match=match):
            rw.RadarOptions(**dict(dict(use_rhv=True), **kw))


def test_retrieved_term_is_linear_and_transposes():
    sites, proj, _ = _case()
    xb = _hydro_xb()
    obs = rw.radar_obs(sites, proj, **W)
    o = rw.RadarOptions(check_max_iv=False, use_rhv=True)
    iv = rw.innovations(obs, xb, options=o)
    with pytest.raises(ValueError, match="need hydrometeor control"):
        rw.RadarTerm(iv, xb)
    term = rw.RadarTerm(iv, xb, with_hydro=True)
    assert term.size == 4 * term.m and [v for v, _ in term.jo_split()[0][1]] == ["rv", "rrn", "rsn", "rgr"]
    rng = np.random.default_rng(4)
    x, y = _x(rng, xb["t"].shape, hydro=True, w=False), rng.normal(size=term.size)
    x.update({k: 1e-4 * rng.normal(size=xb["t"].shape) for k in ("qsn", "qgr")})
    g = term.ad(y)
    lhs, rhs = float(np.dot(term.tl(x), y)), sum(float(np.sum(x[k] * g[k])) for k in g)
    assert lhs == pytest.approx(rhs, rel=1e-12)
    m = term.m
    for k, name in enumerate(("qrn", "qsn", "qgr"), start=1):
        used = term.use[rw.RHV[k - 1]]
        assert used.any() and not term.tl(x)[k * m:(k + 1) * m][~used].any()


def _wet_xb(seed=0, rh=0.6):
    """:func:`_hydro_xb` with the 2 m fields and ``qs`` the cloud base and the retrieved humidity need."""
    xb = _hydro_xb(seed)
    nx, ny, _ = xb["t"].shape
    xb["qs"] = np.vectorize(lambda t, p: ow.tp_to_qs(t, p)[1])(xb["t"], xb["p"])
    xb["q"] = rh * xb["qs"]
    xb.update(terr=np.full((nx, ny), 50.0), psfc=np.full((nx, ny), 1.0e5), t2=np.full((nx, ny), 290.0),
              q2=np.full((nx, ny), 0.008))
    return xb


def test_cloud_base():
    sites, proj, _ = _case()
    xb = _wet_xb()
    t = rw.innovations(rw.radar_obs(sites, proj, **W), xb).types["radar"]
    geo = t.extra["geometry"]
    e = 0.008 * 1.0e5 / 0.622
    td = 1.0 / (1.0 / 273.15 - 461.51 / 2.501e6 * math.log(e / 611.2))
    np.testing.assert_allclose(rw.cloud_base(xb, geo, t, "surface"), 50.0 + 125.0 * (290.0 - td), rtol=1e-12)
    np.testing.assert_array_equal(rw.cloud_base(dict(xb, q2=0 * xb["q2"] + 0.02), geo, t, "surface"), 550.0)
    np.testing.assert_array_equal(rw.cloud_base(dict(xb, q2=0 * xb["q2"] + 1e-5), geo, t, "surface"), 3000.0)
    low = rw.cloud_base(xb, geo, t, "level1")
    assert np.all(low > 120.0 + 500.0) and np.all(low < 120.0 + 2500.0)   # RH 60 %: about 1 km above the antenna
    with pytest.raises(ValueError, match="needs T2"):
        rw.cloud_base({k: v for k, v in xb.items() if k != "t2"}, geo, t, "surface")


def test_retrieved_humidity():
    _, proj, _ = _case()
    xb = _wet_xb()
    z = [300.0, 3500.0, 3500.0, 3500.0, 3500.0, 3500.0]
    reps = [_report(2.3, 2.6, z, [0.0] * 6, rf=[45.0, 20.0, 30.0, 45.0, 55.0, -888888.0]),
            _report(6.4, 5.5, [3500.0, 6500.0], [0.0] * 2, rf=[-999.99, -999.99])]
    obs = rw.radar_obs([_site(reps)], proj, **W)

    def run(x=xb, **kw):
        t = rw.innovations(obs, x, options=rw.RadarOptions(use_rqv=True, **kw)).types["radar"]
        at = lambda k: iw.interp_lin_3d(x[k], t.extra["geometry"])  # noqa: E731
        return t.fields["rqv"], at("q"), at("qs")

    f, q, qs = run()
    np.testing.assert_array_equal(f.qc, [-5, -5, 0, 0, 0, MISSING_DATA, -5, -5])   # 300 m is below the cloud base
    np.testing.assert_allclose(f.inv[2:5], np.array([0.85, 0.95, 1.0]) * qs[2:5] - q[2:5], rtol=1e-12)
    np.testing.assert_allclose(f.error[2:5], np.maximum(0.001, 0.2 * np.array([0.85, 0.95, 1.0]) * qs[2:5]))
    np.testing.assert_array_equal(run(dict(xb, q=1.2 * xb["qs"]))[0].inv[2:5], 0.0)   # never dries
    np.testing.assert_array_equal(run(rqv_heights=(0.0, 3000.0))[0].qc[2:5], -5)
    # an echo-free level dries a background with 20 dBZ or more, towards 95 % over water, 85 % over ice
    soak = dict(xb, qrn=0 * xb["qrn"] + 2e-3, qsn=0 * xb["qsn"] + 1e-3, q=1.1 * xb["qs"])
    f, q, qs = run(soak, null_echo=True)
    assert (f.qc[6:] == 0).all() and (f.inv[6:] < 0).all()
    t = iw.interp_lin_3d(soak["t"], rw.innovations(obs, soak).types["radar"].extra["geometry"])[7]
    assert t < 268.15
    ice = math.exp((2.837e6 - 2.501e6) / 461.5 * (1 / 273.15 - 1 / t))
    assert f.inv[7] == pytest.approx(0.85 * ice * qs[7] - q[7], rel=1e-12)
    np.testing.assert_array_equal(run(null_echo=True)[0].inv[6:], np.zeros(2))   # never moistens
    for kw, match in ((dict(cloud_base="x"), "surface"), (dict(rqv_thresholds=(50.0, 40.0)), "ascend"),
                      (dict(rqv_heights=(5.0, 1.0)), "two heights")):
        with pytest.raises(ValueError, match=match):
            rw.RadarOptions(use_rqv=True, **kw)


def test_humidity_operator(monkeypatch):
    """``H'`` is ``q' + q dln(qs)/dT T'``, in Celsius by default and on kelvin in exact mode; its adjoint transposes."""
    sites, proj, _ = _case()
    xb = _wet_xb()
    xb.update(psfc=np.full_like(xb["psfc"], 1e5))
    iv = rw.innovations(rw.radar_obs(sites, proj, **W), xb, options=rw.RadarOptions(use_rv=False, use_rqv=True))
    x = _x(np.random.default_rng(6), xb["t"].shape, hydro=False, w=False)
    t, q = (iw.interp_lin_3d(xb[k], iv.types["radar"].extra["geometry"]) for k in ("t", "q"))
    for exact, zero in (("0", 273.15), ("1", 0.0)):
        monkeypatch.setenv("GPUWM_WRF_EXACT", exact)
        term = rw.RadarTerm(iv, xb)   # no hydrometeor control variables needed
        assert term.fields == ("rv", "rqv") and term.use["rqv"].any()
        dq, dt = (term.interp.tl3(x[k]) for k in ("q", "t"))
        want = np.where(term.use["rqv"], dq + 17.67 * 243.5 / (t - zero + 243.5) ** 2 * q * dt, 0.0)
        y = np.random.default_rng(7).normal(size=term.size)
        np.testing.assert_allclose(term.tl(x)[term.m:], want, rtol=1e-12, atol=1e-18)
        g = term.ad(y)
        assert float(np.dot(term.tl(x), y)) == pytest.approx(sum(float(np.sum(x[k] * g[k])) for k in g), rel=1e-12)


def test_levels_are_da_to_zk():
    from woof.da.var.innov_wrfda import to_zk

    rng = np.random.default_rng(3)
    vh = np.sort(rng.uniform(0.0, 9000.0, (4, 10)), axis=1)
    h = np.concatenate([rng.uniform(-500.0, 9500.0, 60), vh[1], vh[2, :1], vh[3, -1:]])
    rep = np.concatenate([rng.integers(0, 4, 60), np.full(10, 1), [2], [3]])
    want = [to_zk(a, vh[r], False) for a, r in zip(h.tolist(), rep.tolist())]
    np.testing.assert_array_equal(rw._levels(h, rep, vh, chunk=7), want)


def test_background_hydrometeors():
    t = np.array([[[280.0, 260.0]]])
    fields = {"QCLOUD": np.array([[[1e-3, 2e-3]]]), "QRAIN": np.array([[[-1e-5, 4e-3]]])}
    fg = types.SimpleNamespace(fields=fields, attrs={"MP_PHYSICS": 1})
    b = rw.radar_background(fg, {"t": t})
    np.testing.assert_array_equal(b["qrn"], [[[0.0, 4e-3]]])
    assert not b["qsn"].any() and not b["qgr"].any()
    fg.attrs["MP_PHYSICS"] = 3   # WSM3: ice and snow below freezing
    b = rw.radar_background(fg, {"t": t})
    np.testing.assert_array_equal(b["qrn"], [[[0.0, 0.0]]])
    np.testing.assert_array_equal(b["qsn"], [[[0.0, 4e-3]]])
    np.testing.assert_array_equal(b["qci"], [[[0.0, 2e-3]]])


def test_exact_mode_carries_wsm3_snow_between_slots(monkeypatch):
    t = [np.array([[[280.0, 260.0]]]), np.array([[[270.0, 260.0]]])]
    fgs = [types.SimpleNamespace(fields={"QCLOUD": np.full((1, 1, 2), a), "QRAIN": np.full((1, 1, 2), b)},
                                 attrs={"MP_PHYSICS": 3}) for a, b in ((1e-3, 2e-3), (3e-3, 4e-3))]
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    own = rw.radar_backgrounds(fgs, [{"t": a} for a in t], fgs[0], {"t": t[0]})
    np.testing.assert_array_equal(own[0]["qsn"], [[[0.0, 2e-3]]])
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    kept = rw.radar_backgrounds(fgs, [{"t": a} for a in t], fgs[0], {"t": t[0]})
    np.testing.assert_array_equal(kept[0]["qsn"], [[[4e-3, 2e-3]]])   # slot 2's, set up before slot 1
    np.testing.assert_array_equal(kept[0]["qci"], [[[3e-3, 1e-3]]])
    np.testing.assert_array_equal(kept[1]["qsn"], own[1]["qsn"])


def test_exact_mode_keeps_a_species_the_first_slots_file_lacks(monkeypatch):
    """A ``wrfinput`` (its own scheme WSM3) before WSM6 output: WRFDA leaves the next slot's snow and graupel."""
    t = [np.array([[[280.0, 250.0]]])] * 2
    q = lambda *names: {n: np.full((1, 1, 2), 1e-3 * (i + 1)) for i, n in enumerate(names)}
    fgs = [types.SimpleNamespace(fields=q("QCLOUD", "QRAIN"), attrs={"MP_PHYSICS": 3}),
           types.SimpleNamespace(fields=q("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP"), attrs={"MP_PHYSICS": 6})]
    for exact, want in (("0", dict(qrn=[2e-3, 0.0], qsn=[0.0, 2e-3], qgr=[0.0, 0.0])),
                        ("1", dict(qrn=[2e-3, 0.0], qsn=[4e-3, 2e-3], qgr=[5e-3, 5e-3]))):
        monkeypatch.setenv("GPUWM_WRF_EXACT", exact)
        got = rw.radar_backgrounds(fgs, [{"t": a} for a in t], fgs[1], {"t": t[1]})[0]
        for k, v in want.items():
            np.testing.assert_array_equal(got[k], [[v]], err_msg=k)
    assert set(fgs[0].fields) == {"QCLOUD", "QRAIN"}


# --------------------------------------------------------------------------- H' and its adjoint
def _x(rng, shape, *, hydro, w):
    x = {k: rng.normal(size=shape) for k in ("u", "v", "t", "q", "p", "rho")}
    x["psfc"] = rng.normal(size=shape[:2])
    if hydro:
        x["qrn"] = 1e-4 * rng.normal(size=shape)
    if w:
        x["w"] = rng.normal(size=shape[:2] + (shape[2] + 1,))
    return x


@pytest.mark.parametrize("hydro,w", [(False, False), (True, False), (True, True)])
def test_adjoint_is_the_transpose(hydro, w):
    sites, proj, xb = _case()
    iv = rw.innovations(rw.radar_obs(sites, proj, **W), xb, options=rw.RadarOptions(check_max_iv=False))
    term = rw.RadarTerm(iv, xb, with_hydro=hydro, with_w=w)
    assert term.mask.sum() > 4 and term.wet.any()
    rng = np.random.default_rng(1)
    x, y = _x(rng, xb["t"].shape, hydro=hydro, w=w), rng.normal(size=term.size)
    g = term.ad(y)
    assert ("qrn" in g) == hydro and ("w" in g) == w
    lhs, rhs = float(np.dot(term.tl(x), y)), sum(float(np.sum(x[k] * g[k])) for k in g)
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_exact_mode_keeps_wrfdas_two_faults(monkeypatch):
    """The fall speed's surface pressure with exchanged corner weights, and its adjoint's 0.001 for 1000."""
    sites, proj, xb = _case()
    xb["psac"] = 95000.0 + 300.0 * np.arange(9)[:, None] - 100.0 * np.arange(8)[None, :]
    obs = rw.radar_obs(sites, proj, **W)
    o = rw.RadarOptions(check_max_iv=False)
    out, g = {}, {}
    for mode in ("0", "1"):
        monkeypatch.setenv("GPUWM_WRF_EXACT", mode)
        iv = rw.innovations(obs, xb, options=o)
        term = rw.RadarTerm(iv, xb, with_hydro=True)
        out[mode], g[mode] = iv.types["radar"], term.ad(np.ones(term.size))
    for n, r in enumerate(sites[0].reports):
        want = 95000.0 + 300.0 * (r.lon - 1.0) - 100.0 * (r.lat - 1.0) + 5000.0
        a, b = r.lon - int(r.lon), r.lat - int(r.lat)
        assert out["0"].extra["model_ps"][n] == pytest.approx(want, rel=1e-13)
        assert out["1"].extra["model_ps"][n] == pytest.approx(want + 400.0 * (b - a), rel=1e-13)
    inside = out["0"].extra["height_qc"] != -6
    dry = out["0"].extra["model_qrn"] * 1000.0 <= rw.QRRC
    np.testing.assert_array_equal(out["0"].fields["rv"].inv[dry], out["1"].fields["rv"].inv[dry])
    assert np.any(out["0"].fields["rv"].inv[inside] != out["1"].fields["rv"].inv[inside])
    assert np.any(g["0"]["qrn"]) and np.array_equal(g["0"]["u"], g["1"]["u"])
    np.testing.assert_allclose(g["1"]["qrn"], 1e-6 * g["0"]["qrn"], rtol=1e-2)


def test_tl_is_the_derivative():
    sites, proj, xb = _case()
    obs = rw.radar_obs(sites, proj, **W)
    o = rw.RadarOptions(check_max_iv=False)
    term = rw.RadarTerm(rw.innovations(obs, xb, options=o), xb, with_hydro=True, with_w=True)
    x = _x(np.random.default_rng(2), xb["t"].shape, hydro=True, w=True)
    e = 1e-4
    lo, hi = (rw.innovations(obs, dict(xb, **{k: xb[k] + s * e * x[k] for k in ("u", "v", "w", "qrn")}),
                             options=o).types["radar"].fields["rv"].inv for s in (-1.0, 1.0))
    np.testing.assert_allclose(term.tl(x), -(hi - lo) / (2 * e), rtol=1e-6, atol=1e-6)


def test_fgat_slots():
    sites, proj, xb = _case()
    xb2 = _xb(5)
    with pytest.raises(ValueError, match="at least two"):
        rw.radar_obs_fgat([sites], proj, **W)
    obs = rw.radar_obs_fgat([sites, [], sites], proj, **W)
    assert list(obs.plocal["radar"]) == [0, 3, 3, 6] and list(obs.types["radar"].info["obs_global_index"]) == \
        [1, 2, 3, 4, 5, 6]
    iv = rw.innovations_fgat(obs, [xb, xb, xb2])
    one = rw.innovations(rw.radar_obs(sites, proj, **W), xb2)
    np.testing.assert_array_equal(iv.types["radar"].fields["rv"].inv[12:], one.types["radar"].fields["rv"].inv)
    term, single = rw.RadarTerm(iv, xb), rw.RadarTerm(one, xb2)
    x = _x(np.random.default_rng(2), xb["t"].shape, hydro=True, w=False)
    np.testing.assert_array_equal(term.tl(x)[12:], single.tl(x))
    assert fm.slot(iv, 1).types["radar"].nlocal == 0
    with pytest.raises(ValueError, match="3 radar slots but 2"):
        rw.innovations_fgat(obs, [xb, xb])


def test_4denvar_slots_read_their_own_increment():
    """Slot ``n``'s radar joins slot ``n``'s term and sees that slot's increment (WRFDA's 4DEnVar vtoy)."""
    from woof.da.var.analysis import _fit
    from woof.da.var.envar4d import SlotObsTerm

    sites, proj, _ = _case()
    xb = _wet_xb()
    o = rw.RadarOptions(use_rhv=True, use_rqv=True)
    iv = rw.innovations_fgat(rw.radar_obs_fgat([sites, sites], proj, **W), [xb, _wet_xb(3)], options=o)
    whole = rw.RadarTerm(iv, xb, with_hydro=True)
    no_reports = ow.WrfdaObs(types={}, ntotal={}, analysis_minutes=iv.analysis_minutes,
                             plocal={"synop": np.zeros(3, np.int64)})
    term = SlotObsTerm.from_fgat(no_reports, xb, radar=iv, with_hydro=True)
    assert term.size == whole.size
    rng = np.random.default_rng(8)
    xs = []
    for _ in range(2):
        x = _x(rng, xb["t"].shape, hydro=True, w=False)
        x.update({k: 1e-4 * rng.normal(size=xb["t"].shape) for k in ("qsn", "qgr")})
        xs.append(x)
    f, m = len(whole.fields), whole.m // 2
    assert f == 5 and whole.m == 2 * m
    for n in range(2):
        want = whole.tl(xs[n]).reshape(f, whole.m)[:, n * m:(n + 1) * m].ravel()
        np.testing.assert_array_equal(term.tl_slot(n, xs[n]), want)

    fit = _fit(types.SimpleNamespace(vtoy=lambda cvt: [np.zeros(term.size)]), [term.d], None, [term])
    assert fit["conventional"]["n"] == 0 and fit["radar"]["n"] == int(whole.mask.sum())
    assert fit["radar:rv"]["n"] + fit["radar:rrn"]["n"] <= fit["radar"]["n"]


def _var4d_case(options):
    """tests/test_var_fourd.py's three slots with radar reports in the first and last."""
    import test_var_fourd as tf

    iv, slots, start = tf._case()
    xbs = []
    for n, (xb, _) in enumerate(slots):
        rng = np.random.default_rng(60 + n)
        shape = xb["t"].shape
        xbs.append(dict(xb, ds=3000.0, w=np.zeros(shape[:2] + (shape[2] + 1,)), **{k: 1e-3 * rng.uniform(0.5, 1.0, shape) for k in ("qrn", "qsn", "qgr")}))
    h = np.asarray(xbs[0]["h"])
    z = [float(np.max(h[..., 1])) + 5.0, 0.5 * float(np.max(h[..., 1]) + np.min(h[..., -2]))]
    reps = [_report(2.3, 2.6, z, [3.0, 4.0], rf=[45.0, 55.0]), _report(3.7, 2.2, z, [-5.0, 2.0], rf=[52.0, 30.0])]
    nx, ny, _ = start[0]["t"].shape
    files = [[_site(reps)]] + [[_site([])]] * (len(slots) - 2) + [[_site(reps[:1])]]
    div = rw.innovations_fgat(rw.radar_obs_fgat(files, _Proj(nx, ny), **W), xbs, options=options)
    return iv, slots, start, div, [(x, g) for x, (_, g) in zip(xbs, slots)]


@pytest.mark.parametrize("cloud", [0, 3])
def test_4dvar_slots(cloud):
    """4D-Var: slot ``n``'s radar reads the TL model's ``w`` and hydrometeors at slot ``n``, about its own state;
    the term is its own transpose, and without radar no slot carries hydrometeors."""
    from woof.da.var import fourd as f4

    o = rw.RadarOptions(check_max_iv=False, use_rhv=cloud > 0)
    iv, _, start, div, slots = _var4d_case(o)
    assert (div.types["radar"].fields["rv"].qc >= 0).sum() == 6
    term = f4.FourDObsTerm(iv, slots, start, radar=div, cloud_cv_options=cloud)
    plain = f4.FourDObsTerm(iv, slots, start, cloud_cv_options=cloud)
    assert term.size == plain.size + div.types["radar"].info["levels"].sum() * (4 if cloud else 1)
    assert plain.slot_cloud == 0 and term.slot_cloud == cloud
    rng = np.random.default_rng(9)
    x = _x(rng, start[0]["t"].shape, hydro=bool(cloud), w=False)
    if cloud:
        x.update({k: 1e-4 * rng.normal(size=start[0]["t"].shape) for k in ("qcw", "qrn", "qci", "qsn", "qgr")})
    y = rng.normal(size=term.size)
    g = term.ad(y)
    lhs, rhs = float(np.dot(term.tl(x), y)), sum(float(np.sum(x[k] * g[k])) for k in g)
    assert lhs == pytest.approx(rhs, rel=1e-11)
    if cloud:
        assert np.any(g["qrn"]) and np.any(g["qsn"]) and np.any(g["qgr"]) and not np.any(g["qci"])
    with pytest.raises(ValueError, match="radar slots"):
        f4.FourDObsTerm(iv, slots, start, radar=fm.slot(div, 0))


def test_4dvar_slot_states_reach_their_own_radar():
    """A model whose ``w`` and rain differ by slot: each slot's radar rows are :class:`RadarTerm`'s about that slot's
    background, on that slot's ``w`` and hydrometeors, and the adjoint forces both there."""
    from woof.da.var import fourd as f4
    from woof.da.var import transfer4d as t4

    class Model(f4.IdentityModel):
        hydro_slots = False

        def tl(self, g0, nslots, g_end=None):
            out = super().tl(g0, nslots)
            for n, g in enumerate(out):
                g["w_2"][..., :-1] += 500.0 * (n + 1) * g0["qv"]
                for k in ("qr", "qs", "qg"):
                    if self.hydro_slots:
                        g[k] = (n + 1) * g[k]
                    else:
                        g.pop(k, None)
            self.states = out
            return out

        def ad(self, forcings, jcdfi=None):
            self.forcings, back = forcings, []
            for n, f in enumerate(forcings):
                f = {k: np.array(v) for k, v in f.items()}
                f["qv"] = f["qv"] + 500.0 * (n + 1) * f["w_2"][..., :-1]
                back.append({k: (n + 1) * v if k in ("qr", "qs", "qg") else v for k, v in f.items()})
            return super().ad(back)

    iv, _, start, div, slots = _var4d_case(rw.RadarOptions(check_max_iv=False, use_rhv=True))
    model = Model()
    term = f4.FourDObsTerm(iv, slots, start, model=model, radar=div, cloud_cv_options=3)
    assert model.hydro_slots
    rng = np.random.default_rng(12)
    shape = start[0]["t"].shape
    x = _x(rng, shape, hydro=True, w=False)
    x.update({k: 1e-4 * rng.normal(size=shape) for k in ("qcw", "qrn", "qci", "qsn", "qgr")})
    y = term.tl(x)
    for n in (0, len(slots) - 1):
        own = rw.RadarTerm(fm.slot(div, n), slots[n][0], with_w=True, with_hydro=True)
        xa = t4.tl_to_xa(model.states[n], *slots[n], cloud_cv_options=3)
        xa["rho"] = f4.pt_to_rho_lin(xa, slots[n][0])
        want = own.tl(xa)
        assert own.size and np.any(want)
        np.testing.assert_array_equal(y[term.offsets[n + 1] - own.size:term.offsets[n + 1]], want)
        without_w = own.tl({k: v for k, v in xa.items() if k != "w"} | {"w": np.zeros_like(xa["w"])})
        assert np.any(want != without_w)
    v = rng.normal(size=term.size)
    g = term.ad(v)
    assert float(np.dot(y, v)) == pytest.approx(sum(float(np.sum(x[k] * g[k])) for k in g), rel=1e-11)
    for n in (0, len(slots) - 1):
        assert all(np.any(model.forcings[n][k]) for k in ("w_2", "qr", "qs", "qg"))


# --------------------------------------------------------------------------- the drivers
def test_refusals():
    from woof.da.var.analysis import _radar_refusals

    ok = dict(var4d=None, multi_inc=0)
    _radar_refusals("ob.radar", None, **ok)
    _radar_refusals([_site([])], None, **ok)
    _radar_refusals(["a", "b"], ["f1", "f2"], **ok)
    _radar_refusals(["a", "b"], ["f1", "f2"], options=rw.RadarOptions(), loops=2, **ok)
    for kw in (dict(multi_inc=1), dict(loops=2, options=rw.RadarOptions(use_rqv=True)),
               dict(loops=2, var4d=object(), options=rw.RadarOptions(use_rhv=True))):
        with pytest.raises(NotImplementedError, match="not ported"):
            _radar_refusals(["a", "b"], ["f1", "f2"], **dict(ok, **kw))
    with pytest.raises(ValueError, match="need hydrometeor control variables"):
        _radar_refusals("ob.radar", None, options=rw.RadarOptions(use_rhv=True), cloud=False, **ok)
    with pytest.raises(ValueError, match="takes one radar file"):
        _radar_refusals(["a", "b"], None, **ok)
    with pytest.raises(ValueError, match="one radar file per slot"):
        _radar_refusals("a", ["f1", "f2"], **ok)


def _args(**kw):
    a = dict(radar_obs=None, fgat_radar_obs=[], radar_max_error_rv=None, radar_use="rv", radar_null_echo=False,
             radar_rhv_errors=None, cloud_cv_options=0, radar_cloud_base=None, radar_saturated_dbz=None,
             radar_rqv_heights=None, fgat_obs=[], multi_inc=0, var4d=False,
             ensemble_member=[], use_4denvar=False)
    return types.SimpleNamespace(**dict(a, **kw))


def test_cli_radar_flags(tmp_path):
    from woof.cli import build_parser
    from woof.var_cli import _radar_kwargs

    p = rw.write_ob_radar(tmp_path / "ob.radar", _case()[0])
    assert _radar_kwargs(_args(), fgat=False) == ({}, None)
    kw, recipe = _radar_kwargs(_args(radar_obs=p, radar_max_error_rv=3.0), fgat=False)
    assert kw == {"radar": p, "radar_options": rw.RadarOptions(max_error_rv=3.0)}
    assert recipe["files"][0]["name"] == "ob.radar" and recipe["max_error_rv"] == 3.0
    assert _radar_kwargs(_args(fgat_radar_obs=[p, p], fgat_obs=[p, p]), fgat=True)[0]["radar"] == [p, p]
    kw, recipe = _radar_kwargs(_args(radar_obs=p, radar_use="rv,rhv", radar_null_echo=True, cloud_cv_options=3,
                                     radar_rhv_errors="0.2,0.1,0.3"), fgat=False)
    assert kw["radar_options"] == rw.RadarOptions(use_rhv=True, null_echo=True, rhv_errors=(0.2, 0.1, 0.3))
    assert recipe["use"] == ["rv", "rhv"] and recipe["null_echo"] is True
    kw, recipe = _radar_kwargs(_args(radar_obs=p, radar_use="rqv", radar_cloud_base="level1", radar_saturated_dbz=30.0,
                                     radar_rqv_heights="0,9000"), fgat=False)
    assert kw["radar_options"] == rw.RadarOptions(use_rv=False, use_rqv=True, cloud_base="level1", saturated_rf=30.0,
                                                  rqv_heights=(0.0, 9000.0))
    assert recipe["use"] == ["rqv"] and recipe["cloud_base"] == "level1" and "rhv_errors" not in recipe
    assert "null_echo" not in _radar_kwargs(_args(radar_obs=p), fgat=False)[1]
    for kw, fgat, match in ((dict(radar_max_error_rv=3.0, radar_use="rhv"), False, "radar-max-error-rv, --radar-use need"),
                            (dict(radar_obs=p, radar_use="rhv"), False, "needs --cloud-cv-options"),
                            (dict(radar_obs=p, radar_use="rf"), False, "use_radar_rf"),
                            (dict(radar_obs=p, radar_use="rhv", cloud_cv_options=3, radar_max_error_rv=2.0), False,
                             "add rv to --radar-use"),
                            (dict(radar_obs=p, radar_use="vr"), False, "a comma list of rv, rhv, rqv"),
                            (dict(radar_obs=p, radar_cloud_base="level1"), False, "need --radar-use rqv"),
                            (dict(radar_obs=p, radar_use="rqv", radar_rqv_heights="5"), False, "two heights"),
                            (dict(radar_obs=p, radar_use="rhv", cloud_cv_options=2, radar_rhv_errors="1,x"), False,
                             "three numbers"),
                            (dict(radar_obs=p, radar_null_echo=True), False, "belong"),
                            (dict(radar_obs=p, multi_inc=1), False, "not ported"),
                            (dict(radar_obs=p), True, "one --fgat-radar-obs per slot"),
                            (dict(fgat_radar_obs=[p], fgat_obs=[p, p]), True, "1 --fgat-radar-obs for 2"),
                            (dict(fgat_radar_obs=[p]), False, "needs FGAT"),
                            (dict(radar_obs=tmp_path / "missing"), False, "is not a file")):
        with pytest.raises(ValueError, match=match):
            _radar_kwargs(_args(**kw), fgat=fgat)
    a = build_parser().parse_args(["var", "--be", "b", "--obs", "o", "--first-guess", "f", "--out", "x",
                                   "--radar-obs", "ob.radar", "--radar-max-error-rv", "4"])
    assert str(a.radar_obs) == "ob.radar" and a.radar_max_error_rv == 4.0


# --------------------------------------------------------------------------- the device tiers (CUDA, Metal)
def _device_cost(tier):
    """3D-Var with a conventional stencil and the radar term, hydrometeor control variables (9 x 8 x 12)."""
    from test_var_be_dat import _synthetic
    from test_var_cost import synthetic_obs
    from test_var_transforms_reference import _xb as uxb

    from woof.da.var import be_dat as bd
    from woof.da.var.cost import VarCost

    sites, proj, xb = _case()
    nx, ny, nz = xb["t"].shape
    be = _synthetic(ni=nx, nj=ny, nk=nz, nb2d=2, cv_options=5)
    b0, b = (bd.setup_be_regional(be, ix=nx, jy=ny, kz=nz, ds=12000.0,
                                  config=bd.BeConfig(cv_options=5, cloud_cv_options=n)) for n in (0, 3))
    xbu = uxb(np.random.default_rng(5), nx, ny, nz)
    iv = rw.innovations(rw.radar_obs(sites, proj, **W), xb)
    terms = [synthetic_obs(b0, xbu, nobs=60, seed=41), rw.RadarTerm(iv, xb, with_hydro=True)]
    return VarCost.reference(b, xbu, terms) if tier == "reference" else VarCost.device(b, xbu, terms, tier)


@requires_gpu
def test_oracle_tier_is_the_reference_word_for_word():
    """The radar term runs on the host in binary64 on every backend (CUDA and Metal)."""
    from woof.da.var.minimise import minimise_cg

    rc, dc = _device_cost("reference"), _device_cost("oracle")
    rng = np.random.default_rng(7)
    v = rng.standard_normal(rc.cv_size)
    gs = [rng.standard_normal(np.size(d)) for d in rc.d]
    for a, b in zip(dc.vtoy(dc.asarray(v)), rc.vtoy(v)):
        assert np.array_equal(a, b)
    assert np.array_equal(np.asarray(dc.vtoy_adj(gs).get()), rc.vtoy_adj(gs))
    a, f = minimise_cg(rc, ntmax=8, eps=1e-12), minimise_cg(dc, ntmax=8, eps=1e-12)
    assert list(a.j) == list(f.j) and np.array_equal(np.asarray(f.xhat.get()), a.xhat)


@requires_gpu
def test_production_tier_is_within_binary32():
    from woof.da.var.minimise import minimise_cg

    rc, dc = _device_cost("reference"), _device_cost("production")
    a, f = minimise_cg(rc, ntmax=8, eps=1e-12), minimise_cg(dc, ntmax=8, eps=1e-12)
    assert f.iterations == a.iterations
    assert abs(f.j_final - a.j_final) <= 1e-5 * a.j_final


# --------------------------------------------------------------------------- against WRFDA 4.8.1
_NUM = r"(-?\d\.\d+D[+-]\d+)"
SLOTS = range(1, 8)


def _oracle(name: str) -> Path:
    d = os.environ.get("WOOF_WRFDA481_RADAR_DIR")
    if not d or not (Path(d) / name / "woof_iv.bin").is_file():
        pytest.skip(f"WOOF_WRFDA481_RADAR_DIR with {name}/ (tools/wrfda_oracle/run_radar.sh) is not set")
    return Path(d) / name


def _cost_lines(lines) -> dict:
    """The first outer loop's costs."""
    out = {}
    for s in lines:
        m = re.search(r"Starting cost function:\s+" + _NUM + r", Gradient=\s+" + _NUM, s)
        if m:
            out["j0"], out["g0"] = (float(v.replace("D", "e")) for v in m.groups())
        m = re.search(r"Final:\s+(\d+) iter, J=\s*" + _NUM + r", g=\s*" + _NUM, s)
        if m:
            out["iterations"] = int(m.group(1))
            out["j"], out["g"] = (float(v.replace("D", "e")) for v in m.groups()[1:])
            break
    return out


#: the run_radar.sh runs: (its SRC's settings) conventional observations too, cloud_cv_options, slots
RUNS = {"rd1-single": (False, 0, 1), "rd1-only": (False, 0, 1), "rd1-conv": (True, 0, 1),
        "rd1-only-cv3": (False, 3, 1), "rd1-conv-cv3": (True, 3, 1), "rd1-fgat": (True, 0, 7), "rd1-fanapi": (True, 0, 1),
        "rd2-conv": (True, 3, 1), "rd2-null": (False, 3, 1), "rd2-err2": (False, 3, 1), "rd2-fgat": (True, 3, 7),
        "rd3-conv": (True, 3, 1), "rd3-ncar": (False, 0, 1), "rd3-fgat": (True, 0, 7),
        "rd4-hyb": (True, 3, 1), "rd4-4denvar": (True, 3, 7)}
#: the options of the runs that are not radial velocity with WRFDA's defaults
OPTIONS = {"rd1-fanapi": dict(max_error_rv=50.0), "rd2-conv": dict(use_rhv=True),
           "rd2-null": dict(use_rhv=True, null_echo=True), "rd2-fgat": dict(use_rhv=True, null_echo=True),
           "rd2-err2": dict(use_rv=False, use_rhv=True, null_echo=True, rhv_errors=(0.2, 0.1, 0.3)),
           "rd3-conv": dict(use_rhv=True, use_rqv=True, null_echo=True),
           "rd3-ncar": dict(use_rv=False, use_rqv=True, cloud_base="level1", saturated_rf=30.0,
                            rqv_heights=(1500.0, 7000.0)),
           "rd3-fgat": dict(use_rqv=True, null_echo=True),
           "rd4-hyb": dict(use_rhv=True, use_rqv=True, null_echo=True),
           "rd4-4denvar": dict(use_rhv=True, use_rqv=True, null_echo=True)}
#: WRFDA's radar tutorial (typhoon Fanapi, 2010-09-19, radial velocity of the RCCG radar): cv_options = 7
FANAPI = {"window": {"time_window_min": "2010-09-19_00:00:00", "time_window_max": "2010-09-19_00:30:00"},
          "be": dict(cv_options=7, **{f"{a}_scaling{n}": v for a, v in (("var", 1.5), ("len", 0.25))
                                      for n in range(1, 6)})}


@lru_cache(maxsize=None)
def _analyse(name: str, tier: str = "reference"):
    """The analysis in exact mode (WRFDA's words)."""
    with pytest.MonkeyPatch.context() as m:
        m.setenv("GPUWM_WRF_EXACT", "1")
        return _analysis(name, tier)


def _analysis(name: str, tier: str):
    from woof.da.var.analysis import analyse
    from woof.da.var.be_dat import BeConfig

    o = _oracle(name)
    conv, cloud, slots = RUNS[name]
    kw, lines = {}, []
    if slots > 1:
        obs = [o / f"ob{n:02d}.ascii" for n in SLOTS]
        kw = {"fgat": [o / f"fg{n:02d}" for n in SLOTS], "radar": [o / f"ob{n:02d}.radar" for n in SLOTS],
              "time_window": ("2008-02-05_12:00:00", "2008-02-05_18:00:00")}
    else:
        obs = o / "ob.ascii" if conv else WrfdaObs(types={}, ntotal={}, analysis_minutes=0.0)
        kw = {"radar": o / "ob.radar"}
    kw["radar_options"] = rw.RadarOptions(**OPTIONS.get(name, {}))
    if cloud:
        kw["be_config"] = BeConfig(cloud_cv_options=cloud)
    if name.startswith("rd4"):   # ten members with their hydrometeors (test_var_cloud_cv.py's ah3 runs)
        from woof.da.var import hybrid as hy

        four = slots > 1
        ens = [hy.Ensemble.from_perturbations(hy.read_ep(o / e, 10, hydrometeors=True))
               for e in ([f"ep{n:02d}" for n in SLOTS] if four else ["ep"])]
        kw.update(ensemble=ens if four else ens[0], vertloc=hy.read_vertloc(o / "be.vertloc.dat"),
                  hybrid=hy.HybridConfig(je_factor=2.0, alpha_corr_scale=200.0, alpha_vertloc_opt=2,
                                         alpha_hydrometeors=True, use_4denvar=four))
    if name == "rd1-fanapi":
        kw.update(be_config=BeConfig(**FANAPI["be"]), eps=1e-4, time_window=tuple(FANAPI["window"].values()))
    return analyse(o / "be.dat", obs, o / "fg", write=lines.append, tier=tier, **kw), lines


@pytest.mark.parametrize("name", RUNS)
def test_wrfda_innovations(name, monkeypatch):
    """O-B, QC flags, errors and the background at the observations against WRFDA's own iv."""
    from woof.da.var import analysis as an
    from woof.da.var.obs_wrfda import LambertWRFDA
    from woof.da.var.oracle import read_dump

    o = _oracle(name)
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    d = read_dump(o / "woof_iv.bin")
    slots, options = RUNS[name][2], rw.RadarOptions(**OPTIONS.get(name, {}))
    fgs = [an.read_first_guess(p, hydrometeors=True) for p in
           ([o / f"fg{n:02d}" for n in SLOTS] if slots > 1 else [o / "fg"])]
    first = an.read_first_guess(o / "fg", hydrometeors=True)
    xbs = rw.radar_backgrounds(fgs, [an.wrftoxb(f)[0] for f in fgs], first, an.wrftoxb(first)[0])
    proj = LambertWRFDA.from_attributes(fgs[0].attrs)
    if slots > 1:
        w = {"time_window_min": "2008-02-05_12:00:00", "time_window_max": "2008-02-05_18:00:00"}
        iv = rw.innovations_fgat(rw.radar_obs_fgat([o / f"ob{n:02d}.radar" for n in SLOTS], proj, **w), xbs, options=options)
        np.testing.assert_array_equal(iv.plocal["radar"], d["radar%plocal"])
    else:
        fan = name == "rd1-fanapi"
        iv = rw.innovations(rw.radar_obs(o / "ob.radar", proj, **(FANAPI["window"] if fan else W)), xbs[0],
                            options=options)
    t = iv.types["radar"]
    assert t.nlocal == int(d["radar%n"])
    np.testing.assert_array_equal(t.info["levels"], d["radar%levels"])
    if options.use_rv:
        np.testing.assert_array_equal(t.fields["rv"].qc, d["radar%rv%qc"])
        np.testing.assert_array_equal(t.fields["rv"].error, d["radar%rv%error"])
    np.testing.assert_array_equal(t.extra["height_qc"], d["radar%height_qc"])
    np.testing.assert_allclose(t.extra["model_ps"], d["radar%model_ps"], rtol=1e-13)
    for k in ("model_p", "model_rho", "model_qrn"):
        np.testing.assert_allclose(t.extra[k], d[f"radar%{k}"], rtol=1e-13, atol=1e-30)
    if options.use_rv:
        np.testing.assert_allclose(t.fields["rv"].inv, d["radar%rv%inv"], rtol=0, atol=1e-11)
    if not (options.use_rhv or options.use_rqv):
        return
    good = t.extra["bg_rf"] != -888888.0
    np.testing.assert_allclose(t.extra["bg_rf"][good], d["radar%zmm"][good], rtol=1e-13, atol=1e-13)
    for v in (rw.RHV if options.use_rhv else ()) + (("rqv",) if options.use_rqv else ()):
        f, used = t.fields[v], d[f"radar%{v}%qc"] >= 0
        np.testing.assert_array_equal(f.qc, d[f"radar%{v}%qc"])
        assert used.any()
        np.testing.assert_allclose(f.error[used], d[f"radar%{v}%error"][used], rtol=1e-13)
        np.testing.assert_allclose(f.inv[used], d[f"radar%{v}%inv"][used], rtol=0, atol=1e-15)


@pytest.mark.parametrize("name", RUNS)
def test_wrfda_minimisation(name):
    _, lines = _analyse(name)
    got = _cost_lines(lines)
    want = _cost_lines((_oracle(name) / "wrfda.out").read_text().splitlines())
    assert got["iterations"] == want["iterations"]
    for k in ("j0", "g0", "j"):
        assert got[k] == pytest.approx(want[k], rel=1e-12), k
    assert got["g"] == pytest.approx(want["g"], rel=1e-9)


@requires_gpu
@pytest.mark.parametrize("tier,rtol", [("oracle", 1e-12), ("production", 1e-6)])
@pytest.mark.parametrize("name", ["rd1-conv-cv3", "rd1-fgat"])
def test_wrfda_minimisation_device_tiers(name, tier, rtol):
    _, lines = _analyse(name, tier)
    got = _cost_lines(lines)
    want = _cost_lines((_oracle(name) / "wrfda.out").read_text().splitlines())
    assert abs(got["iterations"] - want["iterations"]) <= (0 if tier == "oracle" else 1)
    for k in ("j0", "g0", "j"):
        assert got[k] == pytest.approx(want[k], rel=rtol), k


@pytest.mark.parametrize("name", RUNS)
def test_wrfda_analysis(name):
    """The analysis file, at its binary32 spacing."""
    import netCDF4

    r, _ = _analyse(name)
    fields = ("U", "V", "T", "QVAPOR", "PSFC") + (("QRAIN", "QSNOW", "QGRAUP") if RUNS[name][1] else ())
    # 4DEnVar's first loop, whose inputs woof has (tools/wrfda_oracle/run_4denvar.sh)
    out = "wrfvar_output_01" if name == "rd4-4denvar" else "wrfvar_output"
    with netCDF4.Dataset(_oracle(name) / out) as nc:
        assert {"QRAIN"} <= set(nc.variables)
        for k in (k for k in fields if k in nc.variables):   # a WSM3 file has no snow and graupel
            want = np.asarray(nc[k][0], dtype=np.float64).T
            got = np.asarray(r.wrf[k])
            gap = np.spacing(np.abs(want).max().astype(np.float32))
            assert np.abs(got.astype(np.float32).astype(np.float64) - want).max() <= gap, k
