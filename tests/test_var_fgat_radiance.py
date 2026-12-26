"""Radiances in FGAT and 4D-Var (woof.da.var.radiance's slots, woof.da.var.fourd; plan 4D.6.A2).

WRFDA 4.8.1's per-slot radiance handling (the same as 4.7.1's):
``da_read_obs_bufrseviri.inc:386-394`` bins each pixel by time,
``thinning_grid(inst, ifgat)`` thins each slot on its own grid,
``da_get_innov_vector.inc:85-227`` computes ``H(x_b)`` and K against each
slot's first guess and then the VarBC cold start, bias and QC over every
slot at once, and ``da_transform_vtoy.inc`` applies ``H'`` per slot in
4D-Var with ``da_varbc_tl`` once after the slot loop.

What is asserted (synthetic, no oracle data unless said):

- **Binning:** the slot edges are ``da_get_time_slots``'s (half-width first
  and last slots); seconds are dropped; a record at the window's end or
  before its start is dropped.
- **Thinning per slot:** a sensor's records in one slot compete for GSI's
  boxes; the same records in two slots do not.
- **One slot is 3D-Var:** with one slot the term is :func:`radiance_term`'s
  bit for bit; with every slot's state the same and thinning off it is the
  3D term over the concatenated records.
- **VarBC over the window:** two slots' batches of one sensor have one set of
  coefficients; their cold start, bias, ``H'`` and ``Jp`` equal one batch
  holding both slots' pixels.
- **The 4D term:** :class:`FourDObsTerm` with radiances (and VarBC's block) is
  its own transpose, each batch reads its own slot's increment, and its Jo
  groups append the radiance groups after the conventional ones.
- **The door on WRFDA's tutorial FGAT case** (``WOOF_WRFDA471_FGAT_DIR``):
  a SEVIRI-like scene in every slot, built from a linear stand-in for CRTM
  against that slot's own first guess, gives the known innovation in every
  slot; FGAT and 4D-Var both fit it and VarBC recovers the one bias.

Against WRFDA itself: tests/test_var_fgat_radiance_wrfda.py (the 4D.6.A2 gate).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from woof.da.var import fourd as f4
from woof.da.var import radiance as rad
from woof.da.var import varbc as vbc

from test_var_radiance import _LinearCRTM, _batch, _proj, _surface, _xb_columns
from test_var_varbc import _extras

W = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")
ANA = "2008-02-05_15:00:00"
T0 = datetime(2008, 2, 5, 12, tzinfo=timezone.utc)
SEVIRI = (5, 6, 7, 10)   # the SEVIRI channels WRFDA uses (msg-4-seviri.info), CRTM numbers: 6.2, 7.3, 8.7, 12.0 um


def _serial(a, b):
    acc = 0.0
    for x, y in zip(np.ravel(a), np.ravel(b)):
        acc = acc + float(x) * float(y)
    return acc


def _rec(when, lat, lon, sensor="seviri_m10", channels=SEVIRI, bt=None):
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    n = lat.size
    return rad.RadianceObs(sensor=sensor, channels=list(channels),
                           bt=np.full((n, len(channels)), 240.0) if bt is None else bt, lat=lat, lon=lon,
                           sensor_zenith=40.0, sensor_azimuth=0.0, sensor_scan=0.0, solar_zenith=100.0,
                           solar_azimuth=0.0, time=when)


# ------------------------------------------------------------------ binning


def _idx(recs, r):
    return next(k for k, x in enumerate(recs) if x is r)


def test_bin_slots_are_wrfdas_time_slots():
    """Seven slots over 12-18Z: edges 12:00, 12:30, 13:30 ... 17:30, 18:00."""
    at = {"12:00:00": 0, "12:29:59": 0, "12:30:00": 1, "13:29:30": 1, "15:00:00": 3, "17:29:59": 5,
          "17:30:00": 6, "17:59:59": 6, "18:00:00": None, "11:59:59": None}
    recs = []
    for stamp in at:
        h, m, s = (int(v) for v in stamp.split(":"))
        recs.append(_rec(datetime(2008, 2, 5, h, m, s, tzinfo=timezone.utc), 30.0, -95.0))
    slots, dropped = rad.bin_slots(recs, 7, *W, ANA)
    got = {}
    for n, rs in enumerate(slots):
        for r in rs:
            got[_idx(recs, r)] = n
    for k, (stamp, want) in enumerate(at.items()):
        assert got.get(k) == want, stamp
    assert [_idx(recs, r) for r in dropped] == [8, 9]
    # a timezone-aware time is UTC; one slot takes the whole window
    plus2 = timezone(timedelta(hours=2))
    slots, _ = rad.bin_slots([_rec(datetime(2008, 2, 5, 14, 29, tzinfo=plus2), 30.0, -95.0)], 7, *W, ANA)
    assert [len(s) for s in slots] == [1, 0, 0, 0, 0, 0, 0]
    slots, dropped = rad.bin_slots(recs, 1, *W, ANA)
    assert len(slots[0]) == 8 and len(dropped) == 2


# ------------------------------------------------------------------ the term over slots


def _grid(nx=20, ny=18, nz=10):
    xb = _xb_columns(nx, ny, nz)
    xb["lat"] = np.linspace(28, 42, nx * ny).reshape(nx, ny)
    xb["lon"] = np.linspace(-105, -85, nx * ny).reshape(nx, ny)
    return xb, _surface(nx, ny, nz), _proj(nx, ny)


def _inside(proj, n, rng):
    """``n`` (lat, lon) inside the domain, at random grid positions."""
    pts = []
    while len(pts) < n:
        la, lo = rng.uniform(31.0, 39.0), rng.uniform(-100.0, -90.0)
        if rad.locate(proj, [la], [lo])["inside"][0]:
            pts.append((la, lo))
    return np.array(pts)


def test_thinning_is_per_slot():
    xb, sfc, proj = _grid()
    rng = np.random.default_rng(1)
    p = _inside(proj, 12, rng)
    a = _rec(T0 + timedelta(hours=1), p[:, 0], p[:, 1])
    b = _rec(T0 + timedelta(hours=1, minutes=10), p[:, 0] + 1e-3, p[:, 1] + 1e-3)  # the same boxes
    c = _rec(T0 + timedelta(hours=2), p[:, 0] + 1e-3, p[:, 1] + 1e-3)
    qc = rad.RadianceQC(thinning=True, thinning_mesh_km=60.0)
    op = _LinearCRTM()
    alone, _ = rad.radiance_term([a], xb, sfc, proj, op, settings=qc)
    same, rep = rad.radiance_term_slots([[], [a, b], [], [], [], [], []], [xb] * 7, [sfc] * 7, proj, op, settings=qc)
    # in one slot b's pixels compete with a's for the same boxes, and lose the ties
    assert sum(x.n for x in same.batches) == alone.batches[0].n
    counts = rep["slots"][1]["sensors"]["seviri_m10"]
    assert counts["records"] == 2 and counts["read"] == 24 and counts["thinned"] == 24 - alone.batches[0].n
    two, rep = rad.radiance_term_slots([[], [a], [c], [], [], [], []], [xb] * 7, [sfc] * 7, proj, op, settings=qc)
    assert [x.slot for x in two.batches] == [1, 2]
    assert two.batches[0].n == two.batches[1].n == alone.batches[0].n


def test_one_slot_is_the_3d_term_and_equal_slots_concatenate():
    xb, sfc, proj = _grid()
    rng = np.random.default_rng(2)
    p = _inside(proj, 30, rng)
    recs = [_rec(T0 + timedelta(hours=h), p[10 * h:10 * h + 10, 0], p[10 * h:10 * h + 10, 1],
                 bt=rng.uniform(235, 245, (10, 4))) for h in range(3)]
    op = _LinearCRTM()
    qc = rad.RadianceQC()
    t3, _ = rad.radiance_term(recs[:1], xb, sfc, proj, op, settings=qc)
    t1, _ = rad.radiance_term_slots([recs[:1]], [xb], [sfc], proj, op, settings=qc)
    for k in ("d", "err", "mask"):
        np.testing.assert_array_equal(getattr(t1, k), getattr(t3, k))
    qc = rad.RadianceQC(thinning=False)
    whole = rad.RadianceObs(
        sensor="seviri_m10", channels=list(SEVIRI), bt=np.concatenate([r.bt for r in recs]),
        lat=np.concatenate([r.lat for r in recs]), lon=np.concatenate([r.lon for r in recs]), sensor_zenith=40.0,
        sensor_azimuth=0.0, sensor_scan=0.0, solar_zenith=100.0, solar_azimuth=0.0, time=T0)
    t3, _ = rad.radiance_term([whole], xb, sfc, proj, op, settings=qc)
    slots = [[recs[0]], [recs[1]], [recs[2]]]
    ts, _ = rad.radiance_term_slots(slots, [xb] * 3, [sfc] * 3, proj, op, settings=qc)
    for k in ("d", "err", "mask"):
        np.testing.assert_array_equal(getattr(ts, k), getattr(t3, k))
    x = {"t": rng.standard_normal(xb["t"].shape), "q": 1e-3 * rng.standard_normal(xb["t"].shape)}
    np.testing.assert_array_equal(ts.tl(x), t3.tl(x))
    np.testing.assert_array_equal(ts.tl_slots([x] * 3), t3.tl(x))
    with pytest.raises(ValueError, match="2 slots of radiances, 3 backgrounds"):
        rad.radiance_term_slots(slots[:2], [xb] * 3, [sfc] * 3, proj, op)


def test_sensors_are_sorted_then_slots():
    xb, sfc, proj = _grid()
    p = _inside(proj, 4, np.random.default_rng(3))
    s1 = _rec(T0, p[:2, 0], p[:2, 1])
    s2 = _rec(T0, p[2:, 0], p[2:, 1], sensor="abi_g16", channels=(8, 9, 10))
    s3 = _rec(T0 + timedelta(hours=1), p[:2, 0], p[:2, 1])
    term, _ = rad.radiance_term_slots([[s1, s2], [s3]], [xb] * 2, [sfc] * 2, proj, _LinearCRTM(),
                                      settings=rad.RadianceQC(thinning=False))
    assert [(b.sensor, b.slot) for b in term.batches] == [("seviri_m10", 0), ("seviri_m10", 1), ("abi_g16", 0)]
    # one Jo group per sensor over its slots (da_jo_and_grady_rad)
    assert [g for g, _ in term.jo_split()[0][1]] == ["seviri_m10", "abi_g16"]
    seviri = dict(term.jo_split()[0][1])["seviri_m10"]
    assert seviri.size == 4 * 4


def test_scenes_with_different_band_subsets_share_one_layout():
    """Two scenes of one sensor with different channels (A2 review): widened to the sorted union, the
    missing channel is NaN and rejected by QC, VarBC sees one layout; agreeing records are untouched."""
    xb, sfc, proj = _grid()
    p = _inside(proj, 4, np.random.default_rng(7))
    full = _rec(T0, p[:2, 0], p[:2, 1], sensor="abi_g16", channels=(8, 9, 10, 14),
                bt=np.full((2, 4), 240.0))
    sub = _rec(T0 + timedelta(hours=1), p[2:, 0], p[2:, 1], sensor="abi_g16", channels=(8, 10, 14),
               bt=np.array([[241.0, 242.0, 243.0], [251.0, 252.0, 253.0]]))
    other = _rec(T0, p[:1, 0], p[:1, 1], sensor="seviri_m10")
    out = rad.common_channel_layout([full, sub, other])
    assert out[0] is full
    assert out[1].channels.tolist() == [8, 9, 10, 14] and out[2] is other
    assert np.isnan(out[1].bt[:, 1]).all()
    np.testing.assert_array_equal(out[1].bt[:, [0, 2, 3]], sub.bt)
    # records that agree come back as they are (the exact path)
    same = rad.common_channel_layout([full, full])
    assert same[0] is full and same[1] is full
    # a reader's qc and error are widened too
    q = _rec(T0, p[2:, 0], p[2:, 1], sensor="abi_g16", channels=(8, 10))
    q.qc, q.error = np.zeros((2, 2), np.int64), np.full((2, 2), 2.0)
    w = q.with_channels([8, 9, 10])
    assert w.qc[:, 1].tolist() == [-1, -1] and np.isnan(w.error[:, 1]).all() and (w.error[:, [0, 2]] == 2.0).all()
    with pytest.raises(ValueError, match="lacks"):
        full.with_channels([8, 9, 10])
    # through the term: VarBC no longer aborts, the absent channel is rejected as missing
    varbc = vbc.VarBC({"abi_g16": vbc.template("abi_g16", range(7, 17))})
    term, report = rad.radiance_term_slots([[full], [sub]], [xb] * 2, [sfc] * 2, proj, _LinearCRTM(),
                                           settings=rad.RadianceQC(thinning=False), varbc=varbc)
    b0, b1 = term.batches
    assert b0.channels.tolist() == b1.channels.tolist() == [8, 9, 10, 14]
    assert (b1.qc[:, 1] != rad.QC_GOOD).all() and (b1.error[:, 1] == rad.REJECTED_ERROR_K).all()
    assert report["slots"][1]["sensors"]["abi_g16"]["qc"]["missing"] >= 2


def _two_slot_varbc(rng, nz=6):
    nx, ny = 9, 8
    b1 = _extras(_batch(rng, nx, ny, nz, n=50, nchan=3), rng, nz)
    b2 = _extras(_batch(rng, nx, ny, nz, n=30, nchan=3), rng, nz)
    b2.slot = 1
    return (nx, ny, nz), b1, b2


def _joined(b1, b2):
    cat = lambda a, b: np.concatenate([a, b])
    cols = b1.extra["columns"], b2.extra["columns"]
    recs = b1.extra["record"], b2.extra["record"]
    import types

    extra = {"columns": types.SimpleNamespace(**{k: cat(getattr(cols[0], k), getattr(cols[1], k))
                                                 for k in vars(cols[0])}),
             "record": types.SimpleNamespace(**{k: cat(getattr(recs[0], k), getattr(recs[1], k))
                                                for k in vars(recs[0])})}
    return rad.RadianceBatch(sensor=b1.sensor, channels=b1.channels,
                             h=tuple(cat(a, b) for a, b in zip(b1.h, b2.h)), kt=cat(b1.kt, b2.kt),
                             kr=cat(b1.kr, b2.kr), q=cat(b1.q, b2.q), pressure_hpa=cat(b1.pressure_hpa, b2.pressure_hpa),
                             obs=cat(b1.obs, b2.obs), hx=cat(b1.hx, b2.hx), inv=cat(b1.inv, b2.inv),
                             qc=cat(b1.qc, b2.qc), error=cat(b1.error, b2.error), extra=extra)


def test_varbc_is_one_set_for_the_window():
    """Two slots' batches of one sensor: the cold start, bias, ``H'``, adjoint and ``Jp``
    of one batch holding both slots' pixels (da_varbc_coldstart, da_varbc_direct over
    n = 1 .. plocal(num_fgat_time))."""
    rng = np.random.default_rng(4)
    shape, b1, b2 = _two_slot_varbc(rng)
    one = _joined(b1, b2)
    mk = lambda: vbc.VarBC({"abi_g16": vbc.template("abi_g16", range(7, 17))})
    va, vb = mk(), mk()
    bias = va.bias_all([b1, b2])
    bias1 = vb.bias(one)
    np.testing.assert_array_equal(np.concatenate(bias), bias1)
    assert va.instruments["abi_g16"].channel(8).param.tolist() == vb.instruments["abi_g16"].channel(8).param.tolist()
    b1.inv, b2.inv, one.inv = b1.inv - bias[0], b2.inv - bias[1], one.inv - bias1
    ta, tb = va.attach(rad.RadianceTerm([b1, b2], shape)), vb.attach(rad.RadianceTerm([one], shape))
    assert ta.control_size == tb.control_size == 3 * va.instruments["abi_g16"].channel(8).npred
    v = rng.standard_normal(ta.control_size)
    x = {"t": rng.standard_normal(shape), "q": 1e-3 * rng.standard_normal(shape)}
    np.testing.assert_array_equal(ta.tl(dict(x, varbc=v)), tb.tl(dict(x, varbc=v)))
    np.testing.assert_array_equal(ta.tl_slots([x, x], v), tb.tl(dict(x, varbc=v)))
    y = rng.standard_normal(ta.m)
    np.testing.assert_array_equal(ta.ad(y)["varbc"], tb.ad(y)["varbc"])
    assert ta.jp(v) == tb.jp(v)
    np.testing.assert_array_equal(ta.jp_grad(v), tb.jp_grad(v))
    # a sensor's batches must share their channels
    b3 = _extras(_batch(rng, *shape, n=5, nchan=2), rng, shape[2])
    with pytest.raises(ValueError, match="channel"):
        mk().bias_all([b1, b3])


# ------------------------------------------------------------------ the 4D term


def _fourd(with_varbc=True, with_kps=False):
    from test_var_fourd import _case

    iv, slots, start = _case()
    shape = start[0]["t"].shape
    rng = np.random.default_rng(5)
    nx, ny, nz = shape
    b1 = _extras(_batch(rng, nx, ny, nz, n=25, nchan=3), rng, nz)
    b2 = _extras(_batch(rng, nx, ny, nz, n=15, nchan=3), rng, nz)
    b2.slot = 1
    if with_kps:   # WRFDA's ps_jacobian (K/hPa)
        b1.kps, b2.kps = rng.uniform(-0.05, 0.05, (25, 3)), rng.uniform(-0.05, 0.05, (15, 3))
    vb = vbc.VarBC({"abi_g16": vbc.template("abi_g16", range(7, 17))}) if with_varbc else None
    if vb is not None:
        for b, bc in zip((b1, b2), vb.bias_all([b1, b2])):
            b.inv = b.inv - bc
    term = rad.RadianceTerm([b1, b2], shape)
    if vb is not None:
        vb.attach(term)
    return iv, slots, start, term, rng


@pytest.mark.parametrize("with_varbc,with_kps", [(False, False), (True, False), (True, True)])
def test_fourd_term_with_radiances_is_its_own_transpose(with_varbc, with_kps):
    from test_var_fourd import _x

    iv, slots, start, rterm, rng = _fourd(with_varbc=with_varbc, with_kps=with_kps)
    term = f4.FourDObsTerm(iv, slots, start, radiance=rterm)
    assert term.size == term.nconv + rterm.m and term.d[term.nconv:].tolist() == rterm.d.tolist()
    assert term.control_size == (rterm.control_size if with_varbc else 0)
    x = _x(rng, start[0]["t"].shape)
    if with_varbc:
        x["varbc"] = rng.standard_normal(term.control_size)
    y = rng.normal(size=term.size)
    lhs = _serial(term.tl(x), y)
    ax = term.ad(y)
    rhs = sum(_serial(x[k], ax[k]) for k in ("u", "v", "t", "q", "psfc"))
    if with_varbc:
        rhs += _serial(x["varbc"], ax["varbc"])
    else:
        assert "varbc" not in ax
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # the conventional part is the radiance-free term's
    base = f4.FourDObsTerm(iv, slots, start)
    np.testing.assert_array_equal(term.tl(x)[:term.nconv], base.tl(x))
    # the radiance groups come after the conventional ones, offset past them
    groups = term.jo_split()
    assert groups[-1][0] == "radiance" and [k for k, _ in groups[:-1]] == [k for k, _ in base.jo_split()]
    assert groups[-1][1][0][1].min() == term.nconv


def test_fourd_radiances_read_their_own_slot():
    """Each batch's ``H'`` is applied to the TL state at its own slot: with two
    different slot states the radiance part is ``tl_slots`` of the per-slot
    ``xa`` the conventional slots see."""
    from woof.da.var import transfer4d as t4
    from woof.da.var.fourd import pt_to_rho_lin
    from test_var_fourd import _x

    iv, slots, start, rterm, rng = _fourd(with_varbc=False)
    term = f4.FourDObsTerm(iv, slots, start, radiance=rterm)
    x = _x(rng, start[0]["t"].shape)
    xb0, grid0 = start
    g0 = t4.xa_to_tl({k: x[k] for k in ("u", "v", "t", "q", "psfc")}, xb0, grid0)
    xas = []
    for xb, grid in slots:
        xa = t4.tl_to_xa(g0, xb, grid)
        xa["rho"] = pt_to_rho_lin(xa, xb)
        xas.append(xa)
    y = term.tl(x)[term.nconv:]
    np.testing.assert_array_equal(y, rterm.tl_slots(xas))
    assert not np.array_equal(rterm.tl_slots(xas), rterm.tl(xas[0]))
    with pytest.raises(ValueError, match="slot outside"):
        rterm.batches[1].slot = 2
        f4.FourDObsTerm(iv, slots, start, radiance=rterm)


def test_surface_pressure_jacobian():
    """WRFDA's ``ps_jacobian`` term: ``+ Kps(c) 0.01 dp_s`` after the layers, its adjoint the
    transpose, and a batch without ``kps`` neither reads nor writes ``psfc``."""
    rng = np.random.default_rng(8)
    nx, ny, nz = 9, 8, 6
    b = _batch(rng, nx, ny, nz, n=20, nchan=3)
    x = {"t": rng.standard_normal((nx, ny, nz)), "q": 1e-3 * rng.standard_normal((nx, ny, nz)),
         "psfc": 100.0 * rng.standard_normal((nx, ny))}
    plain = rad.RadianceTerm([b], (nx, ny, nz))
    y0 = plain.tl(x)
    assert "psfc" not in plain.ad(np.ones(plain.m))
    b.kps = rng.uniform(-0.05, 0.05, (20, 3))
    term = rad.RadianceTerm([b], (nx, ny, nz))
    want = y0.reshape(20, 3) + b.kps * (0.01 * rad._hcol(x["psfc"], b.h))[:, None]
    np.testing.assert_array_equal(term.tl(x), want.ravel())
    y = rng.standard_normal(term.m)
    ad = term.ad(y)
    lhs = _serial(term.tl(x), y)
    rhs = sum(_serial(x[k], ad[k]) for k in ("t", "q", "psfc"))
    assert lhs == pytest.approx(rhs, rel=1e-13)


# ------------------------------------------------------------------ the door on the tutorial FGAT case


def _fgat_dir() -> Path:
    d = os.environ.get("WOOF_WRFDA471_FGAT_DIR")
    need = ["be.dat"] + [f"fg0{n}" for n in range(1, 8)] + [f"ob0{n}.ascii" for n in range(1, 8)]
    if not d or not all((Path(d) / n).is_file() for n in need):
        pytest.skip("WOOF_WRFDA471_FGAT_DIR (tools/wrfda_oracle/run_fgat.sh's da directory) is not set")
    return Path(d)


#: A SEVIRI-like scene per slot: when (minutes after 12Z) and the slot it falls in.
SCENES = [(0, 0), (60, 1), (120, 2), (180, 3), (240, 4), (300, 5), (345, 6), (360, None)]
BIAS_K = 0.8


def _seviri_scenes(d: Path):
    """One SEVIRI-like scene per slot on the tutorial grid, its brightness
    temperatures the linear stand-in's ``H`` of that slot's own first guess,
    plus a 0.8 K bias and a moist signal that moves east slot by slot."""
    from woof.da.var.analysis import read_first_guess, wrftoxb
    from woof.da.var.obs_wrfda import LambertWRFDA

    fgs = [read_first_guess(d / f"fg0{n}") for n in range(1, 8)]
    proj = LambertWRFDA.from_attributes(fgs[0].attrs)
    lat, lon = fgs[0]["XLAT"], fgs[0]["XLONG"]
    nx, ny = lat.shape
    ii, jj = np.meshgrid(np.arange(3, nx - 3, 3), np.arange(3, ny - 3, 3), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    rng = np.random.default_rng(7)
    recs, want = [], []
    for minutes, slot in SCENES:
        rec = _rec(T0 + timedelta(minutes=minutes), lat[ii, jj], lon[ii, jj])
        n = 6 if slot is None else slot
        xb, _ = wrftoxb(fgs[n])
        clean, _ = rad.radiance_term([rec], xb, rad.read_surface(fgs[n].path), proj, _LinearCRTM(),
                                     settings=rad.RadianceQC(thinning=False))
        assert clean.batches[0].n == ii.size
        centre = nx * (0.25 + 0.08 * n)
        moist = (np.abs(ii - centre) < nx * 0.12)[:, None] * np.full(len(SEVIRI), -0.4)
        signal = BIAS_K + moist + 0.05 * rng.standard_normal((ii.size, len(SEVIRI)))
        rec.bt = clean.batches[0].hx + signal
        recs.append(rec)
        want.append(signal)
    return recs, want, proj, fgs


def test_seviri_like_scene_per_slot_innovations_on_the_tutorial():
    """Each slot's innovation is against its own first guess: ``O - H(x_b(slot))``
    is exactly the scene's signal in every slot; the scene at 18Z is dropped."""
    from woof.da.var import analysis as an
    from woof.da.var.analysis import read_first_guess, wrftoxb

    d = _fgat_dir()
    recs, want, proj, fgs = _seviri_scenes(d)
    slots, dropped = rad.bin_slots(recs, 7, *W, ANA)
    assert [len(s) for s in slots] == [1] * 7 and len(dropped) == 1 and dropped[0] is recs[-1]
    xbs = [wrftoxb(f)[0] for f in fgs]
    qc = rad.RadianceQC(thinning=False)
    term, rep = rad.radiance_term_slots(slots, xbs, [rad.read_surface(f.path) for f in fgs], proj, _LinearCRTM(),
                                        settings=qc)
    assert [b.slot for b in term.batches] == list(range(7))
    for b, w in zip(term.batches, want):
        np.testing.assert_allclose(b.inv, w, rtol=0, atol=1e-9)
    # against one first guess for the window (3D-Var's), the slots' innovations differ
    xb4 = wrftoxb(read_first_guess(d / "fg04"))[0]
    flat, _ = rad.radiance_term(recs[:7], xb4, rad.read_surface(d / "fg04"), proj, _LinearCRTM(), settings=qc)
    assert np.abs(flat.d - term.d).max() > 0.01
    # the door's report: counts per slot, binned and dropped
    t2, rep2 = an._radiance_term_slots(rad, recs, [d / f"fg0{n}" for n in range(1, 8)],
                                       [wrftoxb(f) for f in fgs], proj,
                                       {"time_window_min": W[0], "time_window_max": W[1], "analysis_date": ANA},
                                       _LinearCRTM(), qc, None)
    np.testing.assert_array_equal(t2.d, term.d)
    assert len(rep2["dropped_outside_window"]) == 1 and rep2["used"] == int(term.mask.sum())
    assert all(s["sensors"]["seviri_m10"]["locations"] == want[0].shape[0] for s in rep2["slots"])


@pytest.mark.parametrize("mode", ["fgat", "4dvar"])
def test_seviri_like_scene_per_slot_through_analyse(mode):
    """``analyse`` with a SEVIRI-like scene per slot, FGAT and 4D-Var (identity TL
    model): every channel's O-A is below its O-B and VarBC's one set of coefficients
    takes the 0.8 K bias common to every slot."""
    from woof.da.var.analysis import analyse

    d = _fgat_dir()
    recs, want, _, _ = _seviri_scenes(d)
    fgs = [d / f"fg0{n}" for n in range(1, 8)]
    obs = [d / f"ob0{n}.ascii" for n in range(1, 8)]
    vb = vbc.VarBC({"seviri_m10": vbc.template("seviri_m10", range(4, 12))})
    qc = rad.RadianceQC(thinning=False, error_k={c: 0.3 for c in SEVIRI})
    kw = dict(tier="reference", ntmax=30, eps=0.01, radiances=recs, crtm=_LinearCRTM(), radiance_qc=qc, varbc=vb,
              report_fit=True)
    if mode == "fgat":
        r = analyse(d / "be.dat", obs, fgs[3], fgat=fgs, time_window=W, **kw)
    else:
        r = analyse(d / "be.dat", obs, fgs[0], fgat=fgs, var4d=f4.Var4D(), time_window=W, **kw)
    n = sum(w.shape[0] for w in want[:7])
    used = [c for c in SEVIRI if f"seviri_m10:{c}" in r.fit]
    assert used, r.fit
    bc = lambda c: vb.instruments["seviri_m10"].channel(vbc.varbc_channel("seviri_m10", c))  # noqa: E731
    for c in used:
        f = r.fit[f"seviri_m10:{c}"]
        assert f["n"] == n and f["oma_rms"] < f["omb_rms"], (c, f)
        assert bc(c).param[0] == pytest.approx(BIAS_K, abs=0.15)
    assert r.radiance["varbc_controls"] == len(used) * bc(used[0]).npred
    assert len(r.radiance["dropped_outside_window"]) == 1
    assert r.fit["conventional"]["oma_rms"] < r.fit["conventional"]["omb_rms"]


def test_cli_fgat_radiance_scene(tmp_path):
    """``--fgat-radiance-scene`` needs the per-slot files; ``--radiance-scene`` with FGAT points to it."""
    import types

    from woof.var_cli import _fgat_kwargs, _radiance_kwargs

    a = types.SimpleNamespace(radiance_scene=[], fgat_radiance_scene=[tmp_path / "scene"], fgat_obs=[],
                              fgat_first_guess=[], radiance_bands="6200,7330", thinning_km=60.0, varbc=False,
                              varbc_in=None)
    with pytest.raises(ValueError, match="needs FGAT or --4dvar"):
        _radiance_kwargs(a)
    a.fgat_obs = [tmp_path / "ob01.ascii"]
    with pytest.raises(ValueError, match="does not exist"):
        _radiance_kwargs(a)
    b = types.SimpleNamespace(obs=None, fgat_obs=[tmp_path / "ob01.ascii"], fgat_first_guess=[tmp_path / "fg01"],
                              radiance_scene=[tmp_path], fgat_radiance_scene=[], first_guess=tmp_path / "fg01",
                              window_minutes=180.0, max_ext_its=1)
    for p in (b.fgat_obs[0], b.fgat_first_guess[0]):
        p.write_text("x")
    with pytest.raises(ValueError, match="--fgat-radiance-scene"):
        _fgat_kwargs(b)
