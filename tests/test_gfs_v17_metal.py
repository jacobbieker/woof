"""Upstream 1.2.0's GFS v17 units on any GPU backend: the CUDA receipt and the Fortran oracle.

gfs_rrtmgp (woof/core/gfs_radiation.py), gfs_rrtmgp_fast (gfs_radiation_fast.py), gfs_radiation_inputs
(gfs_radiation_inputs.py) and gfs_v17_start (woof/gfs_v17_start.py) are compiled by their own loaders, so the
Metal backend translates exactly the text and options CUDA compiles.

* ``test_strict_units_match_the_cuda_receipt``: the kernel families of gfs_v17_start.cu and gfs_radiation_inputs.cu
  (both precisions their loaders build) on deterministic synthetic inputs, except gfs_v17_start's indexed remap
  module (``_INDEXED_REMAP_CUDA_SRC``: remap_gauss_masked_indexed, the chessboard passes), ``raster_points`` and
  gfs_radiation_fast's fused MERRA-2 kernel, which translate and compile on Metal (the census) but are not run
  here, in strict numerics, word for word
  against the sha256 of each output CUDA wrote (RTX A6000, ``--write-receipt``).  The inputs use no host libm
  and no ``Generator.uniform`` (its C arithmetic is contracted to an fma on arm64), so both hosts launch the
  same words.  The binary32 builds (gfs_radiation_inputs ``-DREAL=float``, gfs_v17_start float) are compiled
  without ``--fmad=false`` by their loaders, so NVRTC contracts multiply-adds that strict Metal rounds as
  written: their words are compared with CUDA's under ``--fmad=false`` (the receipt's second set).  Left on
  Metal: outputs computed through ``pow``.  CUDA's libdevice ``pow`` is not correctly rounded and Metal's
  binary64 ``pow`` (woof/backend/metal/f64_soft.h) is: mpas_layer_pressure is checked against ``p0 * pow``
  with a correctly rounded ``pow`` (decimal, 60 digits), which Metal meets everywhere and CUDA misses by one
  ulp in 775 of 6000 points; the Noah-MP equilibrium soil moisture (the Newton iteration of find_eq_smc, on
  ``pow``) stays within 2 ulp of CUDA's.
* ``test_fast_rrtmgp_within_binary32_reach_of_the_fortran``: GfsRadiationFast (gfs_rrtmgp_fast.cu) on the
  112-column ccpp-physics oracle, with test_gfs_radiation's binary32 bounds, in a child process in fast
  numerics (GfsRadiationFast refuses strict).  (GfsRadiation, gfs_rrtmgp.cu,
  is test_gfs_radiation's own.)

Rewrite the receipt on a CUDA host: ``python tests/test_gfs_v17_metal.py --write-receipt``.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

if __name__ != "__main__":
    from conftest import requires_gpu
else:  # pragma: no cover - the receipt writer
    requires_gpu = pytest.mark.skipif(False, reason="")

RECEIPT = Path(__file__).parent / "data" / "gfs_v17_metal" / "cuda-strict-receipt.json"
ORACLE = Path(__file__).parent / "data" / "oracles" / "gfs_radiation" / "columns-2024052112.npz"

#: outputs computed through ``pow``: CUDA's libdevice pow against Metal's correctly rounded one (module docstring)
POW_ULPS = {"start.double.noahmp.smoiseq": 2, "start.float.noahmp.smoiseq": 2, "start.float.noahmp.tsnoxy": 2}
#: the builds their loaders compile without --fmad=false (NVRTC contracts); Metal's strict words are CUDA's
#: under --fmad=false
CONTRACTED = ("rin.fast.", "start.float.")
#: the binary32 build's libm (gfs_radiation_inputs.cu's fast LOG and COS: CUDA's logf and cosf, Metal's
#: precise::log and precise::cos, each within an ulp or two, not the same words): the aerosol optics, the cosine
#: of the zenith angle and the albedos that read it.  Checked against the binary64 build's glibc-equal words of
#: the same run instead (relative, and absolute for the cosines), as test_gfs_radiation_inputs's card test
#: compares the two builds.
LIBM32 = {"rin.fast.gocart_optics.": 0.0, "rin.fast.gocart_aerodp": 0.0, "rin.fast.coszmn.": 1e-6,
          "rin.fast.sfc_alb_emis.": 1e-6}
POW_EXACT = "start.mpas_layer_pressure"


def U(rng, lo, hi, shape):
    """``rng.uniform`` without its C arithmetic (contracted to an fma on arm64): the same words on every host."""
    return lo + (hi - lo) * rng.random(shape)


def _grid(n, b=128):
    return ((int(n) + b - 1) // b,), (b,)


def _layer_pressure_inputs(rng):
    rho = U(rng, 0.05, 1.3, 6000); th = U(rng, 280, 500, 6000); qv = U(rng, 0, 0.02, 6000)
    return rho, th, qv


def strict_outputs() -> dict:
    """Every output of the strict and fast builds of gfs_v17_start.cu and gfs_radiation_inputs.cu."""
    import cupy as cp
    from woof import gfs_v17_start as gs
    from woof.core import gfs_radiation_inputs as gri
    res = {}
    for prec in ("double", "float"):
        rng = np.random.default_rng(17)
        n = 300
        table = {"mvt": 30, "nveg": 20, "isurban": 13, "iswater": 17, "isbarren": 16, "isice": 15,
                 "laim": U(rng, 0.0, 6.0, (12, 30)), "sla": U(rng, 10, 80, 30),
                 "bexp": U(rng, 2.5, 11.5, 19), "smcmax": U(rng, 0.35, 0.48, 19),
                 "smcwlt": U(rng, 0.02, 0.15, 19), "dwsat": U(rng, 1e-6, 3e-5, 19),
                 "dksat": U(rng, 1e-6, 5e-5, 19), "psisat": U(rng, 0.03, 0.8, 19)}
        inp = {"landfrac": np.where(U(rng, 0, 1, n) < 0.8, 1.0, 0.0), "tsfcl": U(rng, 230, 310, n),
               "snowd": np.where(U(rng, 0, 1, n) < 0.4, U(rng, 0, 800, n), 0.0),
               "canopy": U(rng, 0, 0.5, n), "weasd": U(rng, 0, 200, n),
               "vtype": rng.integers(1, 21, n), "stype": rng.integers(1, 20, n), "tg3": U(rng, 250, 300, n),
               "stc": U(rng, 240, 305, (4, n)), "smc": U(rng, 0.05, 0.45, (4, n)), "slc": U(rng, 0.05, 0.45, (4, n))}
        for k, v in gs.noahmp_cold_start(inp, table, 5, precision=prec).items():
            res[f"start.{prec}.noahmp.{k}"] = np.asarray(v)

    mod = gs._module("double")
    rng = np.random.default_rng(23)
    n = 500
    clat = U(rng, -1.55, 1.55, n); clon = U(rng, 0.0, 6.28, n)
    nx, ny = 96, 48
    slat = np.linspace(88.0, -88.0, ny)
    stype = rng.integers(0, 3, nx * ny).astype(np.uint8)
    want = rng.integers(0, 3, n).astype(np.uint8)
    src = U(rng, 0, 1, (2, nx * ny))
    for cat in (0, 1):
        o = cp.empty((2, n), dtype=cp.float64); how = cp.empty(n, dtype=cp.int32)
        mod.get_function("remap_gauss_masked")(*_grid(n), (np.int32(n), cp.asarray(clat), cp.asarray(clon),
            cp.asarray(want), np.int32(nx), np.int32(ny), cp.asarray(slat), np.float64(0.0), np.float64(360.0 / nx),
            cp.asarray(stype), np.int32(2), cp.asarray(src), np.int32(cat), np.int32(40), o, how))
        res[f"start.remap_gauss_masked.cat{cat}.out"] = o.get()
        res[f"start.remap_gauss_masked.cat{cat}.how"] = how.get()
    srcf = U(rng, 0, 1, (3, 91 * 180)).astype(np.float32)
    o = cp.empty((3, n), dtype=cp.float64)
    mod.get_function("remap_latlon_bilinear")(*_grid(n), (np.int32(n), cp.asarray(clat), cp.asarray(clon),
        np.int32(180), np.int32(91), np.float64(-90.0), np.float64(2.0), np.float64(0.0), np.float64(2.0),
        np.int32(3), cp.asarray(srcf), o))
    res["start.remap_latlon_bilinear"] = o.get()
    npnt = 4000
    plat = U(rng, -89.9, 89.9, npnt).astype(np.float32); plon = U(rng, -180, 359.9, npnt).astype(np.float32)
    pval = np.where(U(rng, 0, 1, npnt) < 0.8, rng.integers(1, 20, npnt), 0).astype(np.float32)
    nx, ny = 72, 36
    winner = cp.full(nx * ny, -1, dtype=cp.int32)
    mod.get_function("raster_points_winner")(*_grid(npnt), (np.int32(npnt), cp.asarray(plat), cp.asarray(plon),
        cp.asarray(pval), np.int32(nx), np.int32(ny), np.float64(5.0), winner))
    g = cp.zeros(nx * ny, dtype=cp.float64); gt = cp.zeros(nx * ny, dtype=cp.uint8)
    mod.get_function("raster_points_fill")(*_grid(nx * ny), (np.int32(nx * ny), winner, cp.asarray(pval), g, gt))
    res["start.raster_winner"] = winner.get()
    res["start.raster_fill.grid"] = g.get(); res["start.raster_fill.type"] = gt.get()
    ncell, nlev = 200, 30
    rho, th, qv = _layer_pressure_inputs(rng)
    p = cp.empty(ncell * nlev, dtype=cp.float64)
    mod.get_function("mpas_layer_pressure")(*_grid(ncell * nlev), (np.int32(ncell), np.int32(nlev),
        cp.asarray(rho), cp.asarray(th), cp.asarray(qv), p))
    res["start.mpas_layer_pressure"] = p.get()
    plev = np.array([100000, 92500, 85000, 70000, 50000, 30000, 20000, 10000, 5000, 1000], dtype=np.float64)
    prof = U(rng, 0, 1e-5, (plev.size, ncell))
    pmod = U(rng, 500, 105000, ncell * nlev)
    o = cp.empty(ncell * nlev, dtype=cp.float64)
    mod.get_function("vinterp_logp")(*_grid(ncell * nlev), (np.int32(ncell), np.int32(plev.size),
        cp.asarray(plev), cp.asarray(prof), np.int32(nlev), cp.asarray(pmod), o))
    res["start.vinterp_logp"] = o.get()

    for fast in (False, True):
        m = gri._module(fast)
        dt = np.float32 if fast else np.float64
        R = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=dt))  # noqa: E731
        tag = "fast" if fast else "strict"
        rng = np.random.default_rng(31)
        npts, nlat, nlon = 150, 36, 72
        dlat = U(rng, -89, 89, npts); dlon = U(rng, 0, 359.9, npts)
        aer_lat = np.linspace(-87.5, 87.5, nlat); aer_lon = np.linspace(-180, 175, nlon)
        j1, j2, i1, i2 = (cp.empty(npts, dtype=cp.int32) for _ in range(4))
        ddy, ddx = cp.empty(npts, dtype=cp.float64), cp.empty(npts, dtype=cp.float64)
        m.get_function("merra2_setindx")(*_grid(npts), (cp.asarray(dlat), cp.asarray(dlon), np.int32(npts),
            cp.asarray(aer_lat), np.int32(nlat), cp.asarray(aer_lon), np.int32(nlon), j1, j2, ddy, i1, i2, ddx))
        for k, v in (("j1", j1), ("j2", j2), ("ddy", ddy), ("i1", i1), ("i2", i2), ("ddx", ddx)):
            res[f"rin.{tag}.setindx.{k}"] = v.get()
        aerin = U(rng, 0, 1e-8, (2, 15, 72, nlat * nlon)).astype(np.float32)
        apres = np.sort(U(rng, 1, 101000, (2, 72, nlat * nlon)), axis=1).astype(np.float32)
        aerpm = cp.empty(npts * 72 * 15, dtype=dt); aerpres = cp.empty(npts * 72, dtype=dt)
        m.get_function("merra2_hinterp")(*_grid(npts * 72), (cp.asarray(aerin), cp.asarray(apres), np.int32(nlat),
            np.int32(nlon), np.int32(npts), j1, j2, ddy, i1, i2, ddx, dt(0.3), dt(0.7), aerpm, aerpres))
        res[f"rin.{tag}.hinterp.aerpm"] = aerpm.get(); res[f"rin.{tag}.hinterp.aerpres"] = aerpres.get()
        lev = 40
        prsl = np.sort(U(rng, 100, 100000, (npts, lev)), axis=1)[:, ::-1].copy()
        aerout = cp.empty(npts * lev * 15, dtype=dt)
        m.get_function("merra2_vinterp")(*_grid(npts * lev), (R(prsl), np.int32(npts), np.int32(lev), aerpm,
                                                               aerpres, aerout))
        res[f"rin.{tag}.vinterp"] = aerout.get()
        ncol, nlay = 64, 20
        p_lev = np.empty((ncol, nlay + 1)); p_lev[:, 0] = 100000.0
        for k in range(nlay):
            p_lev[:, k + 1] = p_lev[:, k] * 0.82
        p_lay = np.sqrt(p_lev[:, :-1] * p_lev[:, 1:])
        tv = U(rng, 200, 300, (ncol, nlay)); rh = U(rng, 0, 1, (ncol, nlay))
        aerfld = U(rng, 0, 1e-8, (ncol, nlay, 15))
        tabs = [U(rng, 0.01, 1, s) for s in ((5, 30), (5, 30), (5, 30), (5, 30), (5,),
                                             (30, 10, 36), (30, 10, 36), (30, 10, 36), (30, 10, 36), (10, 36))]
        rhlev = np.linspace(0.0, 0.99, 36)
        outs = [cp.zeros(ncol * nlay * s, dtype=dt) for s in (14, 14, 14, 16, 16, 16, 1, 5)]
        m.get_function("gocart_optics")(*_grid(ncol * nlay), (np.int32(ncol), np.int32(nlay), R(p_lev), R(p_lay),
            R(tv), R(rh), R(aerfld), *[R(t) for t in tabs], R(rhlev), dt(287.05), dt(287.05 / 9.80665 * 1e-3),
            *outs))
        for i, v in enumerate(outs):
            res[f"rin.{tag}.gocart_optics.{i}"] = v.get()
        aerodp = cp.zeros(ncol * 6, dtype=dt)
        m.get_function("gocart_aerodp")(*_grid(ncol), (np.int32(ncol), np.int32(nlay), outs[6], outs[7], aerodp))
        res[f"rin.{tag}.gocart_aerodp"] = aerodp.get()
        xlon = U(rng, 0.0, 6.28, ncol); xlat = U(rng, -1.55, 1.55, ncol)
        sinlat = U(rng, -1, 1, ncol); coslat = np.sqrt(1.0 - sinlat * sinlat)   # no host libm
        co2map = U(rng, 3.9e-4, 4.3e-4, (12, 24))
        gas = [cp.zeros(ncol * nlay, dtype=dt) for _ in range(4)]
        m.get_function("gfs_gases")(*_grid(ncol * nlay), (np.int32(ncol), np.int32(nlay), R(p_lev), R(xlon),
            R(xlat), R(co2map), dt(4.2e-4), dt(4.0e-4), dt(np.pi), dt(np.pi / 2), dt(788.0), dt(3.1e-7),
            dt(1.5e-6), dt(0.209), *gas))
        for i, v in enumerate(gas):
            res[f"rin.{tag}.gfs_gases.{i}"] = v.get()
        cz, czd = cp.zeros(ncol, dtype=dt), cp.zeros(ncol, dtype=dt)
        m.get_function("gfs_coszmn")(*_grid(ncol), (np.int32(ncol), R(xlon), R(sinlat), R(coslat), dt(0.7),
            dt(0.0174), dt(0.0143), dt(0.349), dt(0.937), np.int32(10), dt(0.0001), cz, czd))
        res[f"rin.{tag}.coszmn.cz"] = cz.get(); res[f"rin.{tag}.coszmn.czd"] = czd.get()
        u = lambda lo, hi: R(U(rng, lo, hi, ncol))  # noqa: E731
        lf = R(np.where(U(rng, 0, 1, ncol) < 0.5, 1.0, U(rng, 0, 1, ncol)))
        sem_ice, sem_wat = cp.zeros(ncol, dtype=dt), cp.zeros(ncol, dtype=dt)
        semis, alb, albd = cp.zeros(ncol, dtype=dt), cp.zeros(ncol * 4, dtype=dt), cp.zeros(ncol, dtype=dt)
        m.get_function("gfs_sfc_alb_emis")(*_grid(ncol), (np.int32(ncol), lf, u(0, 0.3), u(0, 1), cz, u(0, 2),
            u(0, 100), u(0, 500), u(230, 300), u(230, 273), u(0, 1), u(0.05, 0.4), u(0.05, 0.4), u(0.05, 0.4),
            u(0.05, 0.4), u(0.9, 1.0), sem_ice, sem_wat, dt(0.15), dt(0.15), dt(273.16), semis, alb, albd))
        for k, v in (("sem_ice", sem_ice), ("sem_wat", sem_wat), ("semis", semis), ("alb", alb), ("albd", albd)):
            res[f"rin.{tag}.sfc_alb_emis.{k}"] = v.get()
    return res


def _digest(a) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def _ulps(a, b) -> int:
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    it = np.int64 if a.dtype == np.float64 else np.int32
    ia, ib = a.view(it).astype(np.int64), b.view(it).astype(np.int64)
    return int(np.max(np.abs(ia - ib))) if a.size else 0


def _correctly_rounded_layer_pressure() -> np.ndarray:
    """``p0 * pow(base, cp / cv)`` of mpas_layer_pressure with a correctly rounded pow (60-digit decimal)."""
    from decimal import Decimal, getcontext
    getcontext().prec = 60
    rng = np.random.default_rng(23)
    # replay the draws strict_outputs makes before mpas_layer_pressure's
    U(rng, -1.55, 1.55, 500); U(rng, 0.0, 6.28, 500)
    rng.integers(0, 3, 96 * 48); rng.integers(0, 3, 500); U(rng, 0, 1, (2, 96 * 48)); U(rng, 0, 1, (3, 91 * 180))
    U(rng, -89.9, 89.9, 4000); U(rng, -180, 359.9, 4000); U(rng, 0, 1, 4000); rng.integers(1, 20, 4000)
    rho, th, qv = _layer_pressure_inputs(rng)
    rgas, rv, p0 = 287.0, 461.6, 1.0e5
    cp_ = 7.0 * 287.0 / 2.0
    cv = cp_ - rgas
    base = rgas * rho * (th * (1.0 + rv / rgas * qv)) / p0
    e = Decimal(cp_ / cv)
    return p0 * np.array([float(Decimal(float(b)) ** e) for b in base])


@pytest.mark.gpu
@requires_gpu
def test_strict_units_match_the_cuda_receipt():
    from woof import backend, numerics
    assert numerics.is_strict()
    doc = json.loads(RECEIPT.read_text())
    out = strict_outputs()
    assert sorted(out) == sorted(doc["digests"])
    metal = backend.active() == "mlx"
    # Metal never contracts in strict numerics: the uncontracted CUDA words
    receipt = {**doc["digests"], **(doc["digests_fmad_false"] if metal else {})}
    differ = []
    for k, a in out.items():
        if _digest(a) == receipt[k]:
            continue
        if metal and k in POW_ULPS:
            continue          # bounded below against the CUDA words' neighbourhood
        if metal and k == POW_EXACT:
            continue          # checked against the correctly rounded pow below
        if metal and k.startswith(tuple(LIBM32)):
            continue          # checked against the binary64 build below
        differ.append(k)
    assert not differ, differ
    if metal:
        for prefix, atol in LIBM32.items():
            for k in (k for k in out if k.startswith(prefix)):
                np.testing.assert_allclose(out[k], out[k.replace(".fast.", ".strict.")], rtol=2e-5, atol=atol,
                                           err_msg=k)
        np.testing.assert_array_equal(out[POW_EXACT], _correctly_rounded_layer_pressure())
        words = np.load(RECEIPT.with_suffix(".pow.npz"))
        for k, ulps in POW_ULPS.items():
            assert _ulps(out[k], words[k]) <= ulps, k


def fast_rrtmgp_check():
    """GfsRadiationFast on the oracle columns; raises AssertionError past the binary32 bounds.  Fast numerics
    only (GfsRadiationFast refuses strict), so the test runs it in a child process."""
    from woof.core import gfs_radiation_fast as grf
    from woof.core import gfs_radiation_fix as grfix
    o = dict(np.load(ORACLE))
    hdr = o["hdr"]
    idate4 = (int(hdr[11]), int(hdr[9]), int(hdr[10]), int(hdr[8]))
    jdate8 = (int(hdr[2]), int(hdr[3]), int(hdr[4]), 0, int(hdr[5]), int(hdr[6]), 0, 0)
    L = o["in_p_lay"].shape[1]
    T = lambda a: np.ascontiguousarray(a.T)  # noqa: E731
    cols = dict(prsl=T(o["in_p_lay"]), tgrs=T(o["in_t_lay"]), prsi=T(o["in_p_lev"]), q=T(o["in_q"]),
                o3=T(o["in_o3"]), qc=T(o["in_qc"]), qi=T(o["in_qi"]), qr=T(o["in_qr"]), qs=T(o["in_qs"]),
                effc=T(o["in_effc"]), effi=T(o["in_effi"]), effs=T(o["in_effs"]), cnvw=T(o["in_cnvw"]),
                tsfc=o["in_tsfc"], semis=o["in_semis"], lat=o["in_lat"], lon=o["in_lon"],
                alb_nir_dir=o["in_alb_nir_dir"], alb_nir_dif=o["in_alb_nir_dif"],
                alb_vis_dir=o["in_alb_vis_dir"], alb_vis_dif=o["in_alb_vis_dif"])
    rad = grf.GfsRadiationFast(nlay=L, precision="single", data_dir=grfix.ensure_radiation_data_dir())
    ts = rad.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    g = {k: v.get() for k, v in rad.run(cols, ts, o["cells"], int(o["nmesh"])).items()}
    for k in ("flwu", "flwd"):
        assert np.max(np.abs(g[k].T - o["ref_" + k])) < 0.05, k
    for k in ("fswu", "fswd"):
        assert np.max(np.abs(g[k].T - o["ref_" + k])) < 0.1, k
    assert np.max(np.abs(g["htrlw"].T - o["ref_htrlw"])) * 86400 < 0.01
    assert np.max(np.abs(g["htrsw"].T - o["ref_htrsw"])) * 86400 < 0.01
    np.testing.assert_array_equal(g["icsdlw"], o["ref_icsdlw"])


@pytest.mark.gpu
@requires_gpu
def test_fast_rrtmgp_within_binary32_reach_of_the_fortran():
    import os
    import subprocess
    # WOOF_ICE_SIZE=0: the oracle is NOAA's Fortran, which looks the radii up as sizes (tests/test_ice_size_gfs_v17.py)
    env = {**os.environ, "GPUWM_NUMERICS": "fast", "WOOF_ICE_SIZE": "0", "PYTHONPATH": os.pathsep.join(
        [str(Path(__file__).resolve().parents[1])] + [p for p in [os.environ.get("PYTHONPATH")] if p])}
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--fast-rrtmgp"], env=env,
                          capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert "fast rrtmgp ok" in proc.stdout


if __name__ == "__main__" and "--write-receipt" in sys.argv:  # pragma: no cover
    import os
    os.environ.setdefault("GPUWM_NUMERICS", "strict")
    import woof  # noqa: F401
    from woof import backend, numerics
    assert backend.active() == "cuda" and numerics.is_strict(), "write the receipt on CUDA, strict numerics"
    import cupy as cp
    out = strict_outputs()
    raw = cp.RawModule

    def uncontracted(*a, options=(), **kw):
        options = tuple(options)
        return raw(*a, options=options if "--fmad=false" in options else options + ("--fmad=false",), **kw)
    cp.RawModule = uncontracted
    try:
        flat = strict_outputs()
    finally:
        cp.RawModule = raw
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps({
        "what": "sha256 of each strict_outputs() array (dtype, shape, bytes) on CUDA, GPUWM_NUMERICS=strict; "
                "digests_fmad_false: the builds compiled without --fmad=false, recompiled with it",
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "digests": {k: _digest(v) for k, v in sorted(out.items())},
        "digests_fmad_false": {k: _digest(v) for k, v in sorted(flat.items()) if k.startswith(CONTRACTED)}},
        indent=1) + "\n")
    np.savez_compressed(RECEIPT.with_suffix(".pow.npz"), **{k: flat[k] for k in POW_ULPS})
    print("wrote", RECEIPT)


if __name__ == "__main__" and "--fast-rrtmgp" in sys.argv:  # the child of the fast test
    import woof  # noqa: F401
    from woof import numerics
    assert not numerics.is_strict()
    fast_rrtmgp_check()
    print("fast rrtmgp ok")
