"""WRFDA's lightning data assimilation (``use_lightningobs``) in woof var (:mod:`woof.da.var.lightning_wrfda`).

Without data: the observation file's format, the pseudo-observation rules, the refusals, the innovations
and the max-innovation check, the dot-product tests of ``H'`` (3D-Var's term, 4D-Var's with ``xa%w`` and
through :class:`~woof.da.var.fourd.FourDObsTerm`), flash lists to reports by slot, and the CLI flags.

Against WRFDA 4.8.1 (``WOOF_WRFDA481_LIGHTNING_DIR``: tools/wrfda_oracle/run_lightning.sh's runs of the
synthetic case in tests/_var_lightning_case.py, one directory each):

- ``3dvar``: the tutorial 3D-Var (``WOOF_WRFDA471_DIR``'s ``be.dat``, ``ob.ascii``, ``fg``) plus
  ``ob.lightning``;
- ``only``: the same with every conventional type switched off;
- ``fgat-last`` / ``fgat-slots``: the tutorial FGAT case (``WOOF_WRFDA471_FGAT_DIR``) plus
  ``ob01.lightning`` .. ``ob07.lightning`` (all reports in slot 7 / in slots 1, 4 and 7), on the
  WRFDA 4.8.1 build patched by tools/wrfda_oracle/apply_lightning_patch.sh (unpatched, 4.8.1 stops
  reading ``obNN.lightning``).

Each is gated on ``J0``, ``|grad J0|``, the iteration count and the final ``J`` and ``|g|`` (1e-12 and
1e-11 relative), the lightning innovations, qc and errors of ``gts_omb_oma_01`` to its printed precision,
and the increments against ``wrfvar_output`` (max|d| within 1e-4 of the rms plus the file's binary32
spacing, correlation 0.9999).  Measured (2026-12-08): ``J0``, ``|grad J0|`` and the final ``J`` agree to
2e-15 or better, the final ``|g|`` to 1e-14; every qc flag is WRFDA's; with the conventional observations
max|d|/rms is at most 1.3e-4 (PSFC) and the correlation at least 0.999999997.
"""

from __future__ import annotations

import os
import re
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

import _var_lightning_case as case
import _var_wrfda_synthetic as syn
from woof.da.var import fgat as fm
from woof.da.var import lightning_wrfda as lw
from woof.da.var.obs_wrfda import MISSING_DATA


# --------------------------------------------------------------------------- a synthetic case
class _Proj:
    """A projection whose ``llxy`` is ``(lon, lat)``: reports are placed by grid coordinates."""

    def __init__(self, nx, ny):
        self.ide, self.jde = nx, ny

    def llxy(self, lat, lon):
        return float(lon), float(lat)


def _xb(seed=0):
    xb = syn.background(seed)
    nx, ny, nz = xb["t"].shape
    rng = np.random.default_rng(seed + 10)
    xb["qs"] = xb["q"] * 1.25
    xb["w"] = rng.normal(0.0, 0.5, (nx, ny, nz + 1))
    xb["map_factor"] = 1.0 + 0.02 * rng.random((nx, ny))
    xb["ds"] = 12000.0
    return xb


def _file(xb, points, date="2008-02-05_12:00:00"):
    height, coff = lw.level_table(xb)
    reports = [lw.LightningReport(date=date, lat=y, lon=x, flashrate=r, rh_indicator=rh, id=f"T{n:04d}")
               for n, (x, y, r, rh) in enumerate(points)]
    return lw.LightningFile(height, coff, reports)


#: (x, y, flash rate, rh_indicator): every wmax bin, below min_flashrate, below 10 (no qv), rh -1 (no qv).
POINTS = ((3.3, 2.6, 45.0, 3), (4.5, 3.5, 5.0, 2), (2.2, 4.1, 1.0, 0), (5.7, 2.2, 15.0, -1),
          (3.8, 4.9, 25.0, 0), (2.5, 2.5, 12.5, 7))


def _obs(xb=None, points=POINTS, **kw):
    xb = _xb() if xb is None else xb
    nx, ny, _ = xb["t"].shape
    return lw.lightning_obs(_file(xb, points), _Proj(nx, ny), xb, **kw), xb


def _rows(t, n):
    o = t.offsets
    return slice(int(o[n]), int(o[n + 1]))


# --------------------------------------------------------------------------- the file
def test_file_round_trip(tmp_path):
    xb = _xb()
    f = _file(xb, POINTS)
    p = lw.write_ob_lightning(tmp_path / "ob.lightning", f.height, f.coff, f.reports, info=["a test"])
    lines = p.read_text().splitlines()
    assert lines[0][7:14] == f"{len(POINTS):7d}" and lines[1][8:15] == f"{f.nlevels:7d}"
    g = lw.read_ob_lightning(p)
    np.testing.assert_allclose(g.height, f.height, atol=5e-4)
    np.testing.assert_allclose(g.coff, f.coff, atol=5e-4)
    assert g.info == ["a test"] and len(g.reports) == len(POINTS)
    for a, b in zip(g.reports, f.reports):
        assert (a.date, a.id, a.flashrate, a.rh_indicator, a.levels) == (b.date, b.id, b.flashrate, b.rh_indicator,
                                                                         f.nlevels)
        assert a.lat == pytest.approx(b.lat, abs=5e-4) and a.lon == pytest.approx(b.lon, abs=5e-4)
    empty = lw.read_ob_lightning(lw.write_ob_lightning(tmp_path / "ob01.lightning", f.height, f.coff, []))
    assert empty.reports == [] and empty.nlevels == f.nlevels
    with pytest.raises(ValueError, match="date"):
        lw.write_ob_lightning(tmp_path / "x", f.height, f.coff, [lw.LightningReport("2008-02-05", 1.0, 1.0, 3.0)])
    with pytest.raises(ValueError, match="does not fit"):
        lw.write_ob_lightning(tmp_path / "x", f.height, f.coff,
                              [lw.LightningReport("2008-02-05_12:00:00", 1.0, 1.0, 1e12)])
    with pytest.raises(ValueError, match="data  "):
        lw.write_ob_lightning(tmp_path / "x", f.height, f.coff, [], info=["data  here"])


# --------------------------------------------------------------------------- the pseudo-observations
@pytest.mark.parametrize("rate,wmax", [(1.99, None), (2.0, 5.0), (12.0, 5.0), (12.01, 8.0), (22.0, 8.0),
                                       (22.5, 12.0), (32.0, 12.0), (32.1, 15.0)])
def test_wmax_bins(rate, wmax):
    assert lw._wmax(rate, 2.0) == wmax


def test_pseudo_observations_follow_wrfda():
    obs, xb = _obs()
    t = obs.types["lightning"]
    height, coff = lw.level_table(xb)
    nl = len(height)
    assert t.nlocal == len(POINTS) and list(t.info["levels"]) == [nl] * len(POINTS)
    for n, (x, y, rate, rh) in enumerate(POINTS):
        sl = _rows(t, n)
        w, d, q = (t.fields[v] for v in lw.FIELDS)
        i, j = int(x), int(y)
        assert (t.info["i"][n], t.info["j"][n]) == (i, j)
        wmax = lw._wmax(rate, 2.0)
        if wmax is None:
            assert np.all(w.qc[sl] == MISSING_DATA) and np.all(d.qc[sl] == MISSING_DATA)
        else:
            assert w.qc[sl][0] == MISSING_DATA and d.qc[sl][0] == MISSING_DATA   # level 1: none
            np.testing.assert_array_equal(w.inv[sl][1:], wmax * coff[1:])
            np.testing.assert_array_equal(w.error[sl][1:], np.maximum(1.0, 0.2 * np.abs(wmax * coff[1:])))
            div = -wmax * np.diff(coff) / np.diff(height)
            np.testing.assert_allclose(d.inv[sl][1:], div, rtol=1e-15, atol=0)
            np.testing.assert_allclose(d.error[sl][1:], np.maximum(1e-4, 0.2 * np.abs(div)), rtol=1e-15)
        used = q.qc[sl] == 0
        if rate < 10.0 or rh < 0:
            assert not used.any()
            continue
        k = np.flatnonzero(used)
        assert k.size and np.all(np.diff(k) == 1) and height[k[-1]] <= 15000.0 < height[k[-1] + 1]
        terr = xb["terr"][i - 1, j - 1]
        assert min(3000.0, terr + 1000.0) <= height[k[0]] and (k[0] == 0 or height[k[0] - 1] < 3000.0)
        want = 0.01 * (2 * rh + 85.0) * xb["qs"][i - 1, j - 1, k]
        np.testing.assert_allclose(q.inv[sl][k], want, rtol=1e-15)
        np.testing.assert_allclose(q.error[sl][k], np.maximum(0.001, 0.2 * want), rtol=1e-15)


def test_zlcl_is_wrfdas():
    """``zlcl = 125 (t - td) + terr``, clamped to ``[terr + 1000, 3000]`` (da_read_obs_lightning.inc:158-160)."""
    xb = _xb()
    import math

    class _M:
        log = staticmethod(math.log)

    i, j = 3, 2
    t, q, qs = xb["t"][i - 1, j - 1, 0], xb["q"][i - 1, j - 1, 0], xb["qs"][i - 1, j - 1, 0]
    rh = min(105.0, max(10.0, 100.0 * q / qs))
    td = min(t, 1.0 / (1.0 / t - math.log(rh / 100.0) / 5418.12))
    assert lw._td1(xb, i, j, _M) == pytest.approx(td, rel=1e-15)


def test_options():
    obs, _ = _obs(options=lw.LightningOptions(use_qv=False, use_div=False))
    t = obs.types["lightning"]
    assert np.all(t.fields["qv"].qc == MISSING_DATA) and np.all(t.fields["div"].qc == MISSING_DATA)
    assert np.any(t.fields["w"].qc == 0)
    # min_flashrate 20: the rate-25 report is in the first bin (wmax 5), rates 5, 12.5 and 15 make no w
    obs, xb = _obs(options=lw.LightningOptions(min_flashrate=20.0))
    t = obs.types["lightning"]
    coff = lw.level_table(xb)[1]
    np.testing.assert_array_equal(t.fields["w"].inv[_rows(t, 4)][1:], 5.0 * coff[1:])
    for n in (1, 3, 5):
        assert np.all(t.fields["w"].qc[_rows(t, n)] == MISSING_DATA)


def test_refusals():
    xb = _xb()
    nx, ny, nz = xb["t"].shape
    with pytest.raises(ValueError, match="divergence stencil"):
        _obs(xb, [(nx - 0.5, 3.5, 20.0, 0)])
    with pytest.raises(ValueError, match="divergence stencil"):
        _obs(xb, [(3.5, ny - 0.5, 20.0, 0)])
    _obs(xb, [(nx - 0.5, 3.5, 1.0, 0)])   # no divergence below min_flashrate: read
    f = _file(xb, POINTS)
    deep = lw.LightningFile(np.append(f.height, 30000.0), np.append(f.coff, 0.0), f.reports)
    with pytest.raises(ValueError, match="levels"):
        lw.lightning_obs(deep, _Proj(nx, ny), xb)
    with pytest.raises(ValueError, match="projection"):
        lw.lightning_obs(f, _Proj(nx + 1, ny), xb)
    with pytest.raises(ValueError, match="at least two"):
        lw.lightning_obs_fgat([f], _Proj(nx, ny), xb)
    # outside the domain: dropped, counted in ntotal
    obs = lw.lightning_obs(_file(xb, [(50.0, 3.0, 20.0, 0)] + list(POINTS[:1])), _Proj(nx, ny), xb)
    assert obs.types["lightning"].nlocal == 1 and obs.ntotal["lightning"] == 2


# --------------------------------------------------------------------------- innovations
def test_innovations_and_the_max_iv_check():
    obs, xb = _obs()
    iv = lw.innovations(obs, xb, options=lw.LightningOptions(check_max_iv=False))
    t, t0 = iv.types["lightning"], obs.types["lightning"]
    n = 0
    sl = _rows(t, n)
    i, j = int(t.info["i"][n]), int(t.info["j"][n])
    dx, dy = float(t.info["dx"][n]), float(t.info["dy"][n])
    nl = sl.stop - sl.start
    w = xb["w"][:, :, :nl]
    wb = (1 - dy) * ((1 - dx) * w[i - 1, j - 1] + dx * w[i, j - 1]) + dy * ((1 - dx) * w[i - 1, j] + dx * w[i, j])
    used = t.fields["w"].qc[sl] == 0
    np.testing.assert_allclose(t.fields["w"].inv[sl][used], t0.fields["w"].inv[sl][used] - wb[used], rtol=1e-13,
                               atol=1e-15)
    q = t.fields["qv"]
    assert np.all(q.inv[q.qc == 0] >= 0.0)   # floored at zero
    # the check: |inv| > error * max_error_lda_*: qc -3 and inv 0
    tight = lw.innovations(obs, xb, options=lw.LightningOptions(max_error_lda_w=0.05, max_error_lda_div=0.05))
    tt = tight.types["lightning"]
    for v in ("w", "div"):
        f, f0 = tt.fields[v], t.fields[v]
        fail = (f0.qc >= 0) & (np.abs(f0.inv) > f0.error * 0.05)
        assert fail.any()
        np.testing.assert_array_equal(f.qc[fail], lw.FAILS_ERROR_MAX)
        np.testing.assert_array_equal(f.inv[fail], 0.0)
        np.testing.assert_array_equal(f.inv[~fail], f0.inv[~fail])


# --------------------------------------------------------------------------- H' and its adjoint
def _x(rng, shape, w=False):
    nx, ny, nz = shape
    x = {"u": rng.normal(0, 2, shape), "v": rng.normal(0, 2, shape), "t": rng.normal(0, 1, shape),
         "q": rng.normal(0, 1e-4, shape), "psfc": rng.normal(0, 100, (nx, ny)),
         "p": rng.normal(0, 50, shape), "rho": rng.normal(0, 1e-3, shape)}
    if w:
        x["w"] = rng.normal(0, 1, (nx, ny, nz + 1))
    return x


@pytest.mark.parametrize("with_w", [False, True])
def test_term_adjoint_is_the_transpose(with_w):
    obs, xb = _obs()
    iv = lw.innovations(obs, xb)
    term = lw.LightningTerm(iv, xb, with_w=with_w)
    assert term.size == term.d.size == term.err.size == term.mask.size == 3 * term.m
    rng = np.random.default_rng(1)
    x = _x(rng, xb["t"].shape, w=with_w)
    y = rng.normal(size=term.size)
    lhs = float(np.dot(term.tl(x), y))
    a = term.ad(y)
    assert ("w" in a) == with_w
    rhs = sum(float(np.sum(x[k] * a[k])) for k in a)
    assert abs(lhs) > (1.0 if with_w else 1e-6)
    assert lhs == pytest.approx(rhs, rel=1e-13)


@pytest.mark.parametrize("exact", [False, True])
def test_tl_is_wrfdas(exact, monkeypatch):
    """``w`` at the south-west point (no interpolation), ``qv`` with the Magnus factor
    (da_transform_xtoy_lightning.inc:44-67): in Celsius, and on kelvin as WRFDA has it in exact mode; zero
    ``w`` without ``xa%w`` (3D-Var)."""
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1" if exact else "0")
    obs, xb = _obs()
    term = lw.LightningTerm(lw.innovations(obs, xb), xb)
    t = term.t
    rng = np.random.default_rng(2)
    x = _x(rng, xb["t"].shape, w=True)
    y = term.tl(x)
    m = term.m
    n = 0
    sl = _rows(t, n)
    i, j = int(t.info["i"][n]) - 1, int(t.info["j"][n]) - 1
    nl = sl.stop - sl.start
    used = t.fields["w"].qc[sl] != MISSING_DATA
    np.testing.assert_array_equal(y[:m][sl][used], x["w"][i, j, :nl][used])
    used = t.fields["qv"].qc[sl] != MISSING_DATA
    tb, qb = xb["t"][i, j, :nl] - (0.0 if exact else 273.15), xb["q"][i, j, :nl]
    want = x["q"][i, j, :nl] + 17.67 * 243.5 / ((tb + 243.5) * (tb + 243.5)) * qb * x["t"][i, j, :nl]
    np.testing.assert_allclose(y[2 * m:][sl][used], want[used], rtol=1e-15)
    del x["w"]
    assert not np.any(term.tl(x)[:m])


def test_magnus_factor_is_the_derivative(monkeypatch):
    """``dlnqs_dt`` in Celsius is ``d ln(es)/dT`` of WRFDA's own ``es``; its kelvin form is 4 to 5 times less."""
    from woof.da.var.obs_wrfda import dlnqs_dt, tp_to_qs

    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    for t in (235.0, 273.15, 303.0):
        lo, hi = (tp_to_qs(t + e, 9.0e4)[0] for e in (-1e-3, 1e-3))
        assert dlnqs_dt(t) == pytest.approx(np.log(hi / lo) / 2e-3, rel=1e-7)
        assert 3.5 < dlnqs_dt(t) / dlnqs_dt(t, wrfda=True) < 5.5
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    assert dlnqs_dt(280.0) == dlnqs_dt(280.0, wrfda=True) == 17.67 * 243.5 / ((280.0 + 243.5) * (280.0 + 243.5))


def test_jo_runs_from_level_two():
    obs, xb = _obs()
    term = lw.LightningTerm(lw.innovations(obs, xb), xb)
    lev = np.tile(term.level, 3)
    assert not np.any(term.mask[lev == 1])
    [(kind, groups)] = term.jo_split()
    assert kind == "lightning" and [v for v, _ in groups] == list(lw.FIELDS)
    for v, idx in groups:
        assert np.all(lev[idx] >= 2)


# --------------------------------------------------------------------------- 4D-Var
class _ShearModel:
    """A linear toy TL model that makes ``w`` (the identity leaves it zero): slot ``n`` is ``g0`` plus
    ``c_n t_2`` in ``w_2``'s levels 1..nz."""

    def __init__(self, nslots):
        self.c = [0.1 * (n + 1) for n in range(nslots)]

    def tl(self, g0, nslots):
        out = []
        for n in range(nslots):
            g = {k: np.array(v, dtype=np.float64) for k, v in g0.items()}
            g["w_2"][:, :, :-1] = g["w_2"][:, :, :-1] + self.c[n] * g["t_2"]
            out.append(g)
        return out

    def ad(self, forcings):
        out = {}
        for n in range(len(forcings) - 1, -1, -1):
            f = {k: np.array(v, dtype=np.float64) for k, v in forcings[n].items()}
            f["t_2"] = f["t_2"] + self.c[n] * f["w_2"][:, :, :-1]
            for k, v in f.items():
                out[k] = v if k not in out else out[k] + v
        return out


def _fourd_case():
    from test_var_fourd import _case

    iv, slots, start = _case()
    for n, (xb, _) in enumerate(slots):
        extra = _xb(n)
        for k in ("qs", "w", "map_factor", "ds"):
            xb.setdefault(k, extra[k])
    nx, ny, _ = slots[0][0]["t"].shape
    xb0 = slots[0][0]
    files = [_file(xb0, POINTS[:3]), _file(xb0, POINTS[3:])]
    lobs = lw.lightning_obs_fgat(files, _Proj(nx, ny), xb0)
    liv = lw.innovations_fgat(lobs, [s[0] for s in slots])
    return iv, slots, start, liv


@pytest.mark.parametrize("model", ["identity", "shear"])
def test_fourd_term_with_lightning_is_the_transpose(model):
    from woof.da.var import fourd as f4

    iv, slots, start, liv = _fourd_case()
    m = None if model == "identity" else _ShearModel(len(slots))
    term = f4.FourDObsTerm(iv, slots, start, model=m, lightning=liv)
    plain = f4.FourDObsTerm(iv, slots, start, model=m)
    assert term.size == plain.size + 3 * liv.types["lightning"].fields["w"].inv.size
    rng = np.random.default_rng(4)
    x = _x(rng, start[0]["t"].shape)
    y = rng.normal(size=term.size)
    out = term.tl(x)
    lhs = float(np.dot(out, y))
    a = term.ad(y)
    rhs = sum(float(np.sum(x[k] * a[k])) for k in ("u", "v", "t", "q", "psfc"))
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # slot 1's conventional rows are FGAT's alone; its lightning rows follow them
    o = term.offsets
    lt1 = term.terms[0].parts[1]
    w1 = out[o[0] + term.terms[0].offsets[1]:][:lt1.m]
    assert np.any(w1) == (model == "shear")   # xa%w is the TL model's
    kinds = [k for k, _ in term.jo_split()]
    assert kinds[-1] == "lightning" and kinds.count("lightning") == 1


def test_fourd_term_refuses_a_slot_mismatch():
    from woof.da.var import fourd as f4

    iv, slots, start, liv = _fourd_case()
    one = fm.slot(liv, 0)
    with pytest.raises(ValueError, match="lightning slots"):
        f4.FourDObsTerm(iv, slots, start, lightning=fm.concat([one, one, one]))


# --------------------------------------------------------------------------- flashes -> reports
def _grid(nx=12, ny=10):
    from woof.obs.lightning import WrfGrid

    lon, lat = np.meshgrid(np.linspace(10.0, 11.1, nx), np.linspace(40.0, 40.9, ny))
    return WrfGrid(lat, lon, 9000.0, 9000.0, "synthetic")


def test_flashes_to_reports_by_slot():
    from woof.obs.lightning import Flashes

    g = _grid()
    t0 = np.datetime64("2008-02-05T12:00", "ms")
    # cell (j=5, i=6): 3 flashes at 12:10 (slot 1), 2 at 13:50 (slot 3); one on the edge, one late
    times = [t0 + np.timedelta64(10, "m")] * 3 + [t0 + np.timedelta64(110, "m")] * 2 + \
            [t0 + np.timedelta64(10, "m"), t0 + np.timedelta64(130, "m")]
    lat = [g.lat[5, 6]] * 5 + [g.lat[0, 0], g.lat[5, 6]]
    lon = [g.lon[5, 6]] * 5 + [g.lon[0, 0], g.lon[5, 6]]
    fl = Flashes(np.array(times, dtype="datetime64[ms]"), np.array(lat), np.array(lon))
    xb = {"h": np.broadcast_to(np.linspace(50.0, 18000.0, 30), (12, 10, 30))}
    slots = lw.lightning_slots(fl, g, xb, "2008-02-05T12:00Z", "2008-02-05T14:00Z", 3,
                               reference_area_km2=81.0, reference_seconds=1800.0)
    assert [len(s.reports) for s in slots] == [1, 0, 1]
    a, c = slots[0].reports[0], slots[2].reports[0]
    assert a.date == "2008-02-05_12:00:00" and c.date == "2008-02-05_14:00:00"
    # slot 1 covers 12:00-12:30 (1800 s), slot 3 13:30-14:00: the rate is the count per 81 km2 per 1800 s
    assert a.flashrate == pytest.approx(3.0) and c.flashrate == pytest.approx(2.0)
    assert (a.lat, a.lon) == (g.lat[5, 6], g.lon[5, 6])
    assert slots[0].nlevels == 30 and slots[0].coff.max() == pytest.approx(1.0, abs=0.01)
    one = lw.lightning_slots(fl, g, xb, "2008-02-05T12:00Z", "2008-02-05T14:00Z", 1, unit_product="wrfda")
    assert len(one) == 1 and one[0].reports[0].date == "2008-02-05_13:00:00"
    with pytest.raises(ValueError, match="flash grid"):
        lw.lightning_slots(fl, _grid(11, 10), xb, "2008-02-05T12:00Z", "2008-02-05T14:00Z", 3)


def test_slots_share_their_boundaries(monkeypatch):
    from woof.obs.lightning import Flashes

    seen = []
    monkeypatch.setattr(lw, "flashes_to_reports", lambda fl, g, a, b, **kw: seen.append((a, b)) or [])
    xb = {"h": np.broadcast_to(np.linspace(50.0, 18000.0, 30), (12, 10, 30))}
    fl = Flashes(np.zeros(0, dtype="datetime64[ms]"), np.zeros(0), np.zeros(0))
    t0, t1 = np.datetime64("2008-02-05T12:00:00.000"), np.datetime64("2008-02-05T12:00:01.000")
    lw.lightning_slots(fl, _grid(), xb, t0, t1, 4)
    assert seen[0][0] == t0 and seen[-1][1] == t1 and len(seen) == 4
    assert all(seen[n][1] == seen[n + 1][0] for n in range(3))   # no flash falls between two slots


def test_prebuilt_observations_take_the_use_switches():
    from woof.da.var.analysis import _lightning_use

    obs, _ = _obs()
    assert _lightning_use(obs, None) is obs and _lightning_use(obs, lw.LightningOptions()) is obs
    off = _lightning_use(obs, lw.LightningOptions(use_div=False))
    f, g = obs.types["lightning"].fields, off.types["lightning"].fields
    assert (g["div"].qc == MISSING_DATA).all() and (f["div"].qc != MISSING_DATA).any()
    assert np.array_equal(g["w"].qc, f["w"].qc) and np.array_equal(g["qv"].qc, f["qv"].qc)
    with pytest.raises(ValueError, match="min_flashrate applies when the lightning file is read"):
        _lightning_use(obs, lw.LightningOptions(min_flashrate=3.0))


def test_host_libm_reads_lightning():
    from woof.da.var.obs_wrfda import _libm

    xb = _xb()
    assert lw._td1(xb, 3, 2, _libm("host")) == pytest.approx(lw._td1(xb, 3, 2, _libm("correctly-rounded")),
                                                              rel=1e-14)


def test_fit_keeps_fourd_lightning_apart():
    from woof.da.var.analysis import _fit

    class Term:
        mask = np.ones(4, bool)

        def jo_split(self):
            return [("synop", [("u", np.array([0, 1]))]), ("lightning", [("w", np.array([2, 3]))])]

    cost = types.SimpleNamespace(vtoy=lambda cvt: [np.zeros(4)])
    out = _fit(cost, [np.array([1.0, 1.0, 3.0, 3.0])], None, [Term()])
    assert out["conventional"] == {"n": 2, "omb_rms": 1.0, "oma_rms": 1.0}
    assert out["lightning"] == {"n": 2, "omb_rms": 3.0, "oma_rms": 3.0}
    assert out["lightning:w"]["n"] == 2 and out["synop:u"]["n"] == 2


# --------------------------------------------------------------------------- the CLI
def _args(**kw):
    a = dict(lightning_obs=None, fgat_lightning_obs=[], lightning_use="w,div,qv", min_flashrate=None,
             lightning_min_rh=None, fgat_obs=[], multi_inc=0)
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_cli_lightning_flags(tmp_path):
    from woof.var_cli import _lightning_kwargs

    assert _lightning_kwargs(_args(), fgat=False) == ({}, None)
    with pytest.raises(ValueError, match="need --lightning-obs"):
        _lightning_kwargs(_args(min_flashrate=3.0), fgat=False)
    xb = _xb()
    f = _file(xb, POINTS)
    p = lw.write_ob_lightning(tmp_path / "ob.lightning", f.height, f.coff, f.reports)
    kw, recipe = _lightning_kwargs(_args(lightning_obs=p, lightning_use="w,qv", min_flashrate=3.0), fgat=False)
    assert kw["lightning"] == p and kw["lightning_options"] == lw.LightningOptions(use_div=False, min_flashrate=3.0)
    assert recipe["files"][0]["name"] == "ob.lightning" and len(recipe["files"][0]["sha256"]) == 64
    assert recipe["use"] == ["w", "qv"]
    with pytest.raises(ValueError, match="comma list"):
        _lightning_kwargs(_args(lightning_obs=p, lightning_use="w,rain"), fgat=False)
    with pytest.raises(ValueError, match="needs FGAT"):
        _lightning_kwargs(_args(fgat_lightning_obs=[p]), fgat=False)
    with pytest.raises(ValueError, match="one --fgat-lightning-obs per slot"):
        _lightning_kwargs(_args(lightning_obs=p, fgat_obs=[p, p]), fgat=True)
    with pytest.raises(ValueError, match="1 --fgat-lightning-obs for 2 slots"):
        _lightning_kwargs(_args(fgat_lightning_obs=[p], fgat_obs=[p, p]), fgat=True)
    kw, _ = _lightning_kwargs(_args(fgat_lightning_obs=[p, p], fgat_obs=[p, p]), fgat=True)
    assert kw["lightning"] == [p, p]
    with pytest.raises(ValueError, match="is not a file"):
        _lightning_kwargs(_args(lightning_obs=tmp_path / "missing"), fgat=False)


def test_cli_parses_the_lightning_flags():
    from woof.cli import build_parser

    p = build_parser()
    a = p.parse_args(["var", "--be", "be.dat", "--first-guess", "fg", "--out", "o", "--fgat-obs", "ob01.ascii",
                      "--fgat-obs", "ob02.ascii", "--fgat-lightning-obs", "ob01.lightning",
                      "--fgat-lightning-obs", "ob02.lightning", "--lightning-use", "w", "--lightning-min-rh", "80"])
    assert [str(x) for x in a.fgat_lightning_obs] == ["ob01.lightning", "ob02.lightning"]
    assert a.lightning_use == "w" and a.lightning_min_rh == 80.0
    b = p.parse_args(["var-lightning-obs", "--flashes", "f.csv", "--first-guess", "fg", "--start", "2008-02-05T12Z",
                      "--end", "2008-02-05T18Z", "--slots", "7", "--out", "o"])
    assert b.slots == 7 and b.func.__name__ == "lightning_obs_main"


def test_var_lightning_obs_door(tmp_path, capsys, monkeypatch):
    """``woof var-lightning-obs``: a flash CSV on a WRF first guess to ob01..ob03.lightning."""
    import json

    import netCDF4

    from woof.var_cli import lightning_obs_main

    g = _grid()
    xb = {"h": np.broadcast_to(np.linspace(50.0, 18000.0, 30), (12, 10, 30)).copy()}
    import woof.da.var.analysis as an

    fg = tmp_path / "fg"
    with netCDF4.Dataset(fg, "w") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("south_north", 10)
        nc.createDimension("west_east", 12)
        nc.DX = nc.DY = 9000.0
        for k, v in (("XLAT", g.lat), ("XLONG", g.lon)):
            nc.createVariable(k, "f8", ("Time", "south_north", "west_east"))[0] = v
    (tmp_path / "f.csv").write_text("time,lat,lon\n" + "".join(
        f"2008-02-05T12:10:00Z,{g.lat[5, 6]},{g.lon[5, 6]}\n" for _ in range(3)))
    monkeypatch.setattr(an, "read_first_guess", lambda p: p)   # the level table needs only xb["h"]
    monkeypatch.setattr(an, "wrftoxb", lambda f: (xb, None))
    rc = lightning_obs_main(types.SimpleNamespace(
        flashes=[str(tmp_path / "f.csv")], first_guess=fg, start="2008-02-05T12:00Z", end="2008-02-05T14:00Z",
        slots=3, out=tmp_path / "out", aggregate=1, reference_area_km2=81.0, reference_seconds=1800.0,
        min_rate=0.0, rh_indicator=0, edge=3, w_base=1000.0, w_top=15000.0, min_confidence=None,
        unit_product="wrfda", flash_product=None))
    assert rc == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert [s["reports"] for s in out["slots"]] == [1, 0, 0]
    f = lw.read_ob_lightning(tmp_path / "out" / "ob01.lightning")
    assert f.reports[0].flashrate == pytest.approx(3.0) and f.nlevels == 30
    assert lw.read_ob_lightning(tmp_path / "out" / "ob03.lightning").reports == []


# --------------------------------------------------------------------------- against WRFDA 4.8.1
def _oracle(name: str) -> Path:
    d = os.environ.get("WOOF_WRFDA481_LIGHTNING_DIR")
    if not d or not (Path(d) / name / "wrfda.out").is_file():
        pytest.skip(f"WOOF_WRFDA481_LIGHTNING_DIR with {name}/ (tools/wrfda_oracle/run_lightning.sh) is not set")
    return Path(d) / name


def _inputs(name: str) -> Path:
    env = "WOOF_WRFDA471_DIR" if name in ("3dvar", "only") else "WOOF_WRFDA471_FGAT_DIR"
    d = os.environ.get(env)
    need = ("be.dat", "fg") + (("ob.ascii",) if env == "WOOF_WRFDA471_DIR" else ("fg07", "ob07.ascii"))
    if not d or not all((Path(d) / n).is_file() for n in need):
        pytest.skip(f"{env} (the tutorial inputs) is not set")
    return Path(d)


_NUM = r"(-?\d\.\d+D[+-]\d+)"


def _cost_lines(lines) -> dict:
    out = {}
    for s in lines:
        m = re.search(r"Starting cost function:\s+" + _NUM + r", Gradient=\s+" + _NUM, s)
        if m:
            out["j0"], out["g0"] = (float(v.replace("D", "e")) for v in m.groups())
        m = re.search(r"Final:\s+(\d+) iter, J=\s*" + _NUM + r", g=\s*" + _NUM, s)
        if m:
            out["iterations"] = int(m.group(1))
            out["j"], out["g"] = (float(v.replace("D", "e")) for v in m.groups()[1:])
    return out


def _omb_lightning(path: Path) -> list:
    """``gts_omb_oma_01``'s lightning rows: (report, level, (ob, inv, qc, error, o-a) for w, div, qv)."""
    lines = path.read_text().splitlines()
    k = next(n for n, s in enumerate(lines) if s.split()[:1] == ["lightning"])
    nrep = int(lines[k].split()[1])
    rows, n = [], k + 1
    for _ in range(nrep):
        nlev = int(lines[n].split()[0])
        for s in lines[n + 1:n + 1 + nlev]:
            vals = []
            for v in range(3):
                o = 56 + 76 * v
                f = s[o:o + 76]
                vals.append((float(f[0:17]), float(f[17:34]), int(f[34:42]), float(f[42:59]), float(f[59:76])))
            rows.append((int(s[0:8]), int(s[8:16]), vals))
        n += 1 + nlev
    return rows


@lru_cache(maxsize=None)
def _run(name: str):
    """The analysis with WRFDA's words (exact mode: its Magnus factor on kelvin)."""
    with pytest.MonkeyPatch.context() as m:
        m.setenv("GPUWM_WRF_EXACT", "1")
        return _analysis(name)


def _analysis(name: str):
    from woof.da.var.analysis import analyse
    from woof.da.var.obs_wrfda import WrfdaObs

    o, d = _oracle(name), _inputs(name)
    lines = []
    if name in ("3dvar", "only"):
        obs = d / "ob.ascii" if name == "3dvar" else WrfdaObs(types={}, ntotal={}, analysis_minutes=0.0)
        r = analyse(d / "be.dat", obs, d / "fg", lightning=o / "ob.lightning", write=lines.append)
    else:
        r = analyse(d / "be.dat", [d / f"ob0{n}.ascii" for n in range(1, 8)], d / "fg",
                    fgat=[d / f"fg0{n}" for n in range(1, 8)],
                    time_window=("2008-02-05_12:00:00", "2008-02-05_18:00:00"),
                    lightning=[o / f"ob0{n}.lightning" for n in range(1, 8)], write=lines.append)
    return r, lines


CASES = ("3dvar", "only", "fgat-last", "fgat-slots")


@pytest.mark.parametrize("name", CASES)
def test_the_case_files_are_the_synthetic_case(name, tmp_path):
    o, d = _oracle(name), _inputs(name)
    if name in ("3dvar", "only"):
        case.write(d / "fg", tmp_path / "ob.lightning")
        names = ["ob.lightning"]
    else:
        case.write_fgat(d / "fg", tmp_path, name.split("-")[1])
        names = [f"ob0{n}.lightning" for n in range(1, 8)]
    for n in names:
        assert (tmp_path / n).read_bytes() == (o / n).read_bytes(), n


@pytest.mark.parametrize("name", CASES)
def test_cost_against_wrfda(name):
    o = _oracle(name)
    want = _cost_lines((o / "wrfda.out").read_text(errors="replace").splitlines())
    r, lines = _run(name)
    got = _cost_lines(lines)
    assert got["iterations"] == want["iterations"]
    for k in ("j0", "g0", "j"):
        assert got[k] == pytest.approx(want[k], rel=1e-12), k
    assert got["g"] == pytest.approx(want["g"], rel=1e-11)


@pytest.mark.parametrize("name", CASES)
def test_innovations_against_wrfda(name):
    """qc identical; ``O-B`` and the error to ``gts_omb_oma_01``'s printed 7 decimals."""
    o = _oracle(name)
    want = _omb_lightning(o / "gts_omb_oma_01")
    r, _ = _run(name)
    rep = r.lightning
    assert rep["reports"] == len({w[0] for w in want})
    from woof.da.var.analysis import read_first_guess, wrftoxb
    from woof.da.var.obs_wrfda import LambertWRFDA

    d = _inputs(name)
    fg = read_first_guess(d / "fg")
    xb = wrftoxb(fg)[0]
    proj = LambertWRFDA.from_attributes(fg.attrs)
    if name in ("3dvar", "only"):
        iv = lw.innovations(lw.lightning_obs(o / "ob.lightning", proj, xb), xb)
    else:
        lobs = lw.lightning_obs_fgat([o / f"ob0{n}.lightning" for n in range(1, 8)], proj, xb)
        iv = lw.innovations_fgat(lobs, [wrftoxb(read_first_guess(d / f"fg0{n}"))[0] for n in range(1, 8)])
    t = iv.types["lightning"]
    assert t.fields["w"].inv.size == len(want)
    for row, (_, _, vals) in enumerate(want):
        for v, (ob, inv, qc, err, _) in zip(lw.FIELDS, vals):
            f = t.fields[v]
            assert f.qc[row] == qc, (name, v, row)
            if qc == MISSING_DATA:
                continue
            assert abs(f.inv[row] - inv) <= 6e-8 + 1e-12 * abs(inv), (name, v, row, f.inv[row], inv)
            assert abs(f.error[row] - err) <= 6e-8 + 1e-12 * abs(err), (name, v, row)
    for v, k in zip(lw.FIELDS, range(3)):
        assert rep[v]["used"] == sum(1 for w in want if w[2][k][2] >= 0)
        assert rep[v]["fails_error_max"] == sum(1 for w in want if w[2][k][2] == lw.FAILS_ERROR_MAX)


@pytest.mark.parametrize("name", CASES)
def test_increments_against_wrfvar_output(name):
    import netCDF4

    from woof.da.var.analysis import increment_stats

    o, d = _oracle(name), _inputs(name)
    r, _ = _run(name)

    def field(path, k):
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            return np.asarray(nc.variables[k][0]).T.astype(np.float64)

    for k in ("U", "V", "T", "QVAPOR", "MU", "P", "PH", "PSFC"):
        first, theirs = field(d / "fg", k), field(o / "wrfvar_output", k)
        s = increment_stats(r.wrf[k] - first, theirs - first)
        # wrfvar_output is binary32: its spacing bounds how closely a small increment can agree
        # (lightning alone moves PSFC by ~0.4 Pa rms against a 0.008 Pa spacing)
        ulp = float(np.spacing(np.float32(np.abs(theirs).max())))
        assert s["max_abs_diff"] <= 1e-4 * s["rms"] + ulp, (name, k, s)
        assert s["corr"] >= 0.9999, (name, k, s)


# --------------------------------------------------------------------------- 4D-Var against WRFDA (lane L1)
def test_l1_4dvar_with_lightning_against_wrfda(tmp_path):
    """4D-Var with lightning: lane L1 (tools/wrfda_oracle/run_4dvar.sh l1, one outer loop) rerun through
    run_lightning.sh with ``FGAT_CASES["slots"]`` on the lightning-patched WRFDA 4.8.1 4D-Var build
    (``WOOF_WRFDA_L1_LIGHTNING_DIR``), against tests/_var4d_l1.py with the same files, the window at
    ``wrf_481`` (measured 2026-12-15: ``J0`` 4.1e-4, ``|g0|`` 1.2e-3, final ``J`` 1.3e-3, 35 iterations each).  CUDA only
    (``WOOF_TEST_VAR4D_BACKEND=cuda``), and tolerance-level like the L1 gate itself
    (tests/test_var_outer4d.py: two models from one start), with L1's tolerances; ``xa%w`` is the TL
    model's, so the ``w`` pseudo-observations are active here."""
    import json
    import subprocess
    import sys

    from test_var_outer4d import L1_G0_RTOL, L1_INC_CORR, L1_ITER_SLACK, L1_J0_RTOL, L1_JF_RTOL, ROOT, STRICT

    d = os.environ.get("WOOF_WRFDA_L1_LIGHTNING_DIR")
    if not d:
        pytest.skip("WOOF_WRFDA_L1_LIGHTNING_DIR is not set")
    if os.environ.get("WOOF_TEST_VAR4D_BACKEND") != "cuda":
        pytest.skip("the L1 lane runs P3a's window on CUDA (WOOF_TEST_VAR4D_BACKEND=cuda)")
    d = Path(d)
    assert all((d / f"ob0{n}.lightning").is_file() for n in range(1, 8))
    env = dict(os.environ, WOOF_BACKEND="cuda", PYTHONPATH=str(ROOT), WOOF_VAR4D_GENERATION="wrf_481", **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_l1.py"), str(d), str(tmp_path), "1"],
                          capture_output=True, text=True, env=env, timeout=7200)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert out["generation"] == "wrf_481", out["generation"]
    print(json.dumps({k: out[k] for k in ("lightning", "woof_iterations", "nobs")}))
    assert out["lightning"]["reports"] == 12
    assert out["dot"]["rel"] < 1e-10
    w, f = out["woof_cg"], out["wrfda_cg"]
    print("woof", w[0], w[-1], "wrfda", f[0], f[-1])
    # the lightning-patched build is WRFDA 4.8.1's (tools/wrfda_oracle/apply_lightning_patch.sh)
    assert w[0][2] == pytest.approx(f[0][2], rel=L1_J0_RTOL["4.8.1"][0])
    assert w[0][3] == pytest.approx(f[0][3], rel=L1_G0_RTOL["4.8.1"][0])
    assert w[-1][2] == pytest.approx(f[-1][2], rel=L1_JF_RTOL["4.8.1"][0])
    assert abs(len(w) - len(f)) <= L1_ITER_SLACK
    for k in ("U", "V", "T", "QVAPOR", "MU", "PH"):
        s = out["increments"]["final"][k]
        assert s["corr"] > L1_INC_CORR, (k, s)
        assert abs(s["rms_ratio"] - 1.0) < 0.01, (k, s)


# --------------------------------------------------------------------------- the device tiers (CUDA, Metal)
def _device_cost(tier):
    """3D-Var with a conventional stencil and the lightning term on the lightning grid (8 x 7 x 40)."""
    from test_var_be_dat import _synthetic
    from test_var_cost import synthetic_obs
    from test_var_transforms_reference import _xb as uxb

    from woof.da.var import be_dat as bd
    from woof.da.var.cost import VarCost

    nx, ny, nz = syn.NX, syn.NY, syn.NZ
    be = _synthetic(ni=nx, nj=ny, nk=nz, nb2d=2, cv_options=5)
    b = bd.setup_be_regional(be, ix=nx, jy=ny, kz=nz, ds=12000.0, config=bd.BeConfig(cv_options=5))
    xbu = uxb(np.random.default_rng(5), nx, ny, nz)
    obs, xb = _obs()
    terms = [synthetic_obs(b, xbu, nobs=60, seed=41), lw.LightningTerm(lw.innovations(obs, xb), xb)]
    return VarCost.reference(b, xbu, terms) if tier == "reference" else VarCost.device(b, xbu, terms, tier)


@requires_gpu
def test_lightning_oracle_tier_is_the_reference_word_for_word():
    """The lightning term runs on the host in binary64 on every backend: the oracle tier's ``y``,
    ``U^T H'^T g``, ``J`` and a minimisation are the reference's words (CUDA and Metal)."""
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
def test_lightning_production_tier_is_within_binary32():
    from woof.da.var.minimise import minimise_cg

    rc, dc = _device_cost("reference"), _device_cost("production")
    a, f = minimise_cg(rc, ntmax=8, eps=1e-12), minimise_cg(dc, ntmax=8, eps=1e-12)
    assert f.iterations == a.iterations
    assert abs(f.j_final - a.j_final) <= 1e-5 * a.j_final


def test_wrfda_lane_unit_follows_the_product_and_wrfda_is_selectable():
    from woof.obs.lightning import Flashes

    g = _grid()
    t0 = np.datetime64("2008-02-05T12:00", "ms")
    fl = Flashes(np.array([t0 + np.timedelta64(10, "m")] * 3, dtype="datetime64[ms]"),
                 np.array([g.lat[5, 6]] * 3), np.array([g.lon[5, 6]] * 3))        # a table: no product
    a, b = "2008-02-05T12:00Z", "2008-02-05T12:30Z"
    with pytest.raises(ValueError, match="flash product is unknown"):
        lw.flashes_to_reports(fl, g, a, b)                                         # no product, no unit
    wrfda = lw.flashes_to_reports(fl, g, a, b, unit_product="wrfda")
    explicit = lw.flashes_to_reports(fl, g, a, b, reference_area_km2=81.0, reference_seconds=1800.0)
    assert [r.flashrate for r in wrfda] == [r.flashrate for r in explicit]
    li = Flashes(fl.time, fl.lat, fl.lon, product="mtg-li-lfl")
    r = lw.flashes_to_reports(li, g, a, b)                                         # the product's own unit
    # same count and window: the rate scales with area / seconds of the unit (9 km2 per 600 s vs 81 per 1800)
    assert r[0].flashrate == pytest.approx(wrfda[0].flashrate * (9.0 / 81.0) * (600.0 / 1800.0))
