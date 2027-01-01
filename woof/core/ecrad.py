"""ecRad (ECMWF's radiation scheme), ported as device kernels for every backend.

A transcription of ecRad 1.8.0 (github.com/ecmwf-ifs/ecrad, Apache-2.0, (C) ECMWF;
licenses/LICENSE-ecRad-Apache-2.0.txt, licenses/NOTICE-ECMWF-ecRad.txt), graded word for word against the
standalone ecRad driver (``tools/ecrad_oracle``, ``tests/test_ecrad_port.py``).  This module holds:

* :func:`mcica_lw` and :func:`mcica_sw` -- the McICA solvers (``kernels/ecrad_mcica.cu``): the IFS cloud
  generator (lagged-Fibonacci random stream, exponential-random overlap, gamma PDF sampled from ecRad's
  ``mcica_gamma.nc``, :mod:`woof.core.ecrad_data`) draws a cloudy or clear subcolumn per g-point.
* :func:`tripleclouds_lw` and :func:`tripleclouds_sw` -- the Tripleclouds solvers
  (``kernels/ecrad_tripleclouds.cu``): three regions per layer (clear, and the thin and thick halves of a
  gamma-distributed cloud), exponential-random (alpha) overlap between layers, a two-stream solution per
  g-point and region.  They take the optics ecRad hands its solvers (gas optical depth per g-point, cloud
  optics per band, Planck functions, surface emission and albedo, incoming flux) and return ecRad's
  broadband fluxes, cloud cover and longwave surface derivatives.  Configuration: no longwave aerosol
  scattering, longwave cloud scattering on, no delta scaling with gases, ``cloud_inhom_decorr_scaling``
  and ``cloud_fraction_threshold`` as given.

One correction, on unless ``exact``: ecRad 1.8.0's Tripleclouds longwave solver hands
``calc_lw_derivatives_region`` the upwelling spectrum as it stands after its loops, which for a cloud-free
column is the top of the atmosphere's, not the surface's (its McICA solver uses the surface's).  The
derivatives of cloud-free columns then weight the g-points by the wrong spectrum (by about half again, on
the oracle's columns).  Corrected, they start from the surface upwelling spectrum; ``exact=True`` gives
ecRad's words.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

KERNEL = Path(__file__).resolve().parent / "kernels" / "ecrad_tripleclouds.cu"

#: RRTMG-IFS g-points per band (ecRad's ``ngb``: surrtftr IGB140 and susrtm IGB112).
RRTMG_LW_G_PER_BAND = (10, 12, 16, 14, 16, 8, 12, 8, 12, 6, 8, 8, 4, 2, 2, 2)
RRTMG_SW_G_PER_BAND = (6, 12, 8, 8, 10, 10, 2, 10, 8, 6, 6, 8, 6, 12)
RRTMG_LW_BAND_OF_G = np.repeat(np.arange(16, dtype=np.int32), RRTMG_LW_G_PER_BAND)
RRTMG_SW_BAND_OF_G = np.repeat(np.arange(14, dtype=np.int32), RRTMG_SW_G_PER_BAND)

#: ecRad's defaults for the two overlap settings the solvers read (the IFS's: ``cloud_inhom_decorr_scaling``
#: 0.5 and ``cloud_fraction_threshold`` 1e-6).
DECORR_SCALING = 0.5
CLOUD_FRACTION_THRESHOLD = 1.0e-6

_LW_SLOTS = 31
_SW_SLOTS = 35
#: Columns per launch; bounds the per-g-point workspace (slots x (nlev + 1) x ng x chunk binary64 words).
CHUNK = 64

#: No contraction in any numerics mode (as the oracle's x86-64 baseline build).
MODULE_OPTIONS = ("--fmad=false", "-DGPUWM_ROUNDS_EACH_PRODUCT=1")


def kernel_source() -> str:
    kernels = KERNEL.parent
    return (kernels / "glibc_flt64.cuh").read_text() + "\n" + KERNEL.read_text()


@lru_cache(maxsize=None)
def _module(source: str):
    import cupy as cp
    return cp.RawModule(code=source, options=MODULE_OPTIONS)


def _fn(name):
    return _module(kernel_source()).get_function(name)


def _f64(xp, a):
    return xp.ascontiguousarray(xp.asarray(a, dtype=xp.float64))


def _grid(n, block=128):
    return ((n + block - 1) // block,), (block,)


def _check(name, a, shape):
    if tuple(a.shape) != tuple(shape):
        raise ValueError(f"{name} must be {tuple(shape)}, got {tuple(a.shape)}")


def _prep(xp, cf, fsd, op, threshold, decorr):
    ncol, nlev = cf.shape
    rf = xp.zeros((ncol, nlev, 3), xp.float64)
    ods = xp.zeros((ncol, nlev, 3), xp.float64)
    um = xp.zeros((ncol, nlev + 1, 3, 3), xp.float64)
    vm = xp.zeros((ncol, nlev + 1, 3, 3), xp.float64)
    cover = xp.zeros(ncol, xp.float64)
    top = xp.zeros(ncol, xp.int32)
    _fn("ecrad_tc_column_prep")(*_grid(ncol), (np.int32(ncol), np.int32(nlev), np.float64(threshold),
                                               np.float64(decorr), cf, fsd, op, rf, ods, um, vm, cover, top))
    return rf, ods, um, vm, cover, top


def _cloud_inputs(xp, cloud_fraction, fractional_std, overlap_param):
    cf = _f64(xp, cloud_fraction)
    ncol, nlev = cf.shape
    if nlev < 2:
        raise ValueError(f"the Tripleclouds solvers need at least 2 levels, got {nlev}")
    fsd = _f64(xp, fractional_std)
    op = _f64(xp, overlap_param)
    _check("fractional_std", fsd, (ncol, nlev))
    _check("overlap_param", op, (ncol, nlev - 1))
    return cf, fsd, op, ncol, nlev


def tripleclouds_lw(cloud_fraction, fractional_std, overlap_param, od, od_cloud, ssa_cloud, g_cloud, planck_hl,
                    emission, albedo, *, band_of_g=RRTMG_LW_BAND_OF_G, decorr_scaling=DECORR_SCALING,
                    cloud_fraction_threshold=CLOUD_FRACTION_THRESHOLD, exact=False, xp=None, chunk=CHUNK):
    """ecRad's ``solver_tripleclouds_lw`` on ``ncol`` columns, level 0 at the top.  Shapes: cloud fraction and
    fractional standard deviation (ncol, nlev); overlap parameter (ncol, nlev - 1); gas optical depth
    (ncol, nlev, ng); cloud optical depth, single-scattering albedo and asymmetry (ncol, nlev, nband);
    Planck function at half levels (ncol, nlev + 1, ng); surface emission and albedo (ncol, ng).  Returns
    ``flux_up``, ``flux_dn``, ``flux_up_clear``, ``flux_dn_clear`` and ``lw_derivative`` (ncol, nlev + 1)
    and ``cloud_cover`` (ncol,)."""
    import cupy as cp
    xp = xp or cp
    cf, fsd, op, ncol, nlev = _cloud_inputs(xp, cloud_fraction, fractional_std, overlap_param)
    band = xp.asarray(np.asarray(band_of_g, np.int32))
    ng = int(band.shape[0])
    nband = int(np.max(np.asarray(band_of_g))) + 1
    od = _f64(xp, od)
    _check("od", od, (ncol, nlev, ng))
    clouds = [_f64(xp, a) for a in (od_cloud, ssa_cloud, g_cloud)]
    for name, a in zip(("od_cloud", "ssa_cloud", "g_cloud"), clouds):
        _check(name, a, (ncol, nlev, nband))
    planck = _f64(xp, planck_hl)
    _check("planck_hl", planck, (ncol, nlev + 1, ng))
    em, al = _f64(xp, emission), _f64(xp, albedo)
    _check("emission", em, (ncol, ng))
    _check("albedo", al, (ncol, ng))
    rf, ods, um, vm, cover, top = _prep(xp, cf, fsd, op, cloud_fraction_threshold, decorr_scaling)
    out = {k: xp.zeros((ncol, nlev + 1), xp.float64)
           for k in ("flux_up", "flux_dn", "flux_up_clear", "flux_dn_clear", "lw_derivative")}
    gpoint, reduce = _fn("ecrad_tc_lw_gpoint"), _fn("ecrad_tc_lw_reduce")
    dgpoint, dreduce = _fn("ecrad_tc_lw_deriv_gpoint"), _fn("ecrad_tc_lw_deriv_reduce")
    for c0 in range(0, ncol, chunk):
        c1 = min(ncol, c0 + chunk)
        n = c1 - c0
        ws = xp.zeros(_LW_SLOTS * (nlev + 1) * n * ng, xp.float64)
        s = slice(c0, c1)
        gpoint(*_grid(n * ng), (np.int32(n), np.int32(nlev), np.int32(ng), np.int32(nband), band, top[s],
                                cf[s], rf[s], ods[s], um[s], vm[s], od[s], clouds[0][s], clouds[1][s],
                                clouds[2][s], planck[s], em[s], al[s], np.int32(1 if exact else 0), ws))
        res = [xp.zeros((n, nlev + 1), xp.float64) for _ in range(4)]
        fus = xp.zeros(n, xp.float64)
        reduce(*_grid(n * (nlev + 1)), (np.int32(n), np.int32(nlev), np.int32(ng), ws, *res, fus))
        dgpoint(*_grid(n * ng), (np.int32(n), np.int32(nlev), np.int32(ng), um[s], fus, ws))
        deriv = xp.zeros((n, nlev + 1), xp.float64)
        dreduce(*_grid(n * (nlev + 1)), (np.int32(n), np.int32(nlev), np.int32(ng), ws, deriv))
        for k, a in zip(("flux_up", "flux_dn", "flux_up_clear", "flux_dn_clear", "lw_derivative"), (*res, deriv)):
            out[k][s] = a
    out["cloud_cover"] = cover
    return out


def tripleclouds_sw(cloud_fraction, fractional_std, overlap_param, cos_sza, od, ssa, asymmetry, od_cloud, ssa_cloud,
                    g_cloud, albedo_direct, albedo_diffuse, incoming, *, band_of_g=RRTMG_SW_BAND_OF_G,
                    decorr_scaling=DECORR_SCALING, cloud_fraction_threshold=CLOUD_FRACTION_THRESHOLD, xp=None,
                    chunk=CHUNK):
    """ecRad's ``solver_tripleclouds_sw`` on ``ncol`` columns (layouts as :func:`tripleclouds_lw`; gas optics
    (ncol, nlev, ng), surface albedos and the incoming flux per g-point (ncol, ng), ``cos_sza`` (ncol,)).
    Returns ``flux_up``, ``flux_dn``, ``flux_dn_direct`` and their ``_clear`` twins (ncol, nlev + 1) and
    ``cloud_cover`` (ncol,).  Columns with ``cos_sza < 1e-10`` get zero fluxes."""
    import cupy as cp
    xp = xp or cp
    cf, fsd, op, ncol, nlev = _cloud_inputs(xp, cloud_fraction, fractional_std, overlap_param)
    band = xp.asarray(np.asarray(band_of_g, np.int32))
    ng = int(band.shape[0])
    nband = int(np.max(np.asarray(band_of_g))) + 1
    mu0 = _f64(xp, cos_sza)
    _check("cos_sza", mu0, (ncol,))
    gas = [_f64(xp, a) for a in (od, ssa, asymmetry)]
    for name, a in zip(("od", "ssa", "asymmetry"), gas):
        _check(name, a, (ncol, nlev, ng))
    clouds = [_f64(xp, a) for a in (od_cloud, ssa_cloud, g_cloud)]
    for name, a in zip(("od_cloud", "ssa_cloud", "g_cloud"), clouds):
        _check(name, a, (ncol, nlev, nband))
    surf = [_f64(xp, a) for a in (albedo_direct, albedo_diffuse, incoming)]
    for name, a in zip(("albedo_direct", "albedo_diffuse", "incoming"), surf):
        _check(name, a, (ncol, ng))
    rf, ods, um, vm, cover, _ = _prep(xp, cf, fsd, op, cloud_fraction_threshold, decorr_scaling)
    names = ("flux_up", "flux_dn", "flux_dn_direct", "flux_up_clear", "flux_dn_clear", "flux_dn_direct_clear")
    out = {k: xp.zeros((ncol, nlev + 1), xp.float64) for k in names}
    gpoint, reduce = _fn("ecrad_tc_sw_gpoint"), _fn("ecrad_tc_sw_reduce")
    for c0 in range(0, ncol, chunk):
        c1 = min(ncol, c0 + chunk)
        n = c1 - c0
        ws = xp.zeros(_SW_SLOTS * (nlev + 1) * n * ng, xp.float64)
        s = slice(c0, c1)
        gpoint(*_grid(n * ng), (np.int32(n), np.int32(nlev), np.int32(ng), np.int32(nband), band, mu0[s], cf[s],
                                rf[s], ods[s], vm[s], *[a[s] for a in gas], *[a[s] for a in clouds],
                                *[a[s] for a in surf], ws))
        res = [xp.zeros((n, nlev + 1), xp.float64) for _ in names]
        reduce(*_grid(n * (nlev + 1)), (np.int32(n), np.int32(nlev), np.int32(ng), mu0[s], ws, *res))
        for k, a in zip(names, res):
            out[k][s] = a
    out["cloud_cover"] = cover
    return out


# ---------------------------------------------------------------------------------------------------------
# McICA (kernels/ecrad_mcica.cu, composed after ecrad_tripleclouds.cu)

MCICA_KERNEL = KERNEL.parent / "ecrad_mcica.cu"
_MCICA_LW_SLOTS = 14
_MCICA_SW_SLOTS = 18
#: ecRad's McICA solvers seed the longwave generator with the column's seed + 997, the shortwave one with it.
LW_SEED_OFFSET = 997


def mcica_kernel_source() -> str:
    return kernel_source() + "\n" + MCICA_KERNEL.read_text()


def _mfn(name):
    return _module(mcica_kernel_source()).get_function(name)


def _generator(xp, cf, op, fsd, seeds, ng, seed_offset, threshold, decorr, pdf):
    ncol, nlev = cf.shape
    ods = xp.zeros((ncol, ng, nlev), xp.float64)
    cover = xp.zeros(ncol, xp.float64)
    gws = xp.zeros(ncol * (7 * nlev + ng + 999), xp.float64)
    table = _f64(xp, pdf["val"])
    _mfn("ecrad_mcica_generator")(*_grid(ncol, 64), (
        np.int32(ncol), np.int32(nlev), np.int32(ng), np.int32(seed_offset), np.float64(threshold),
        np.float64(decorr), cf, op, fsd, seeds, table, np.int32(pdf["ncdf"]), np.int32(pdf["nfsd"]),
        np.float64(pdf["fsd1"]), np.float64(pdf["inv_fsd_interval"]), ods, cover, gws))
    return ods, cover


def _seeds(xp, iseed, ncol):
    s = np.asarray(iseed)
    if s.shape != (ncol,):
        raise ValueError(f"iseed must be ({ncol},), got {s.shape}")
    return xp.asarray(s.astype(np.int32))


def mcica_lw(cloud_fraction, fractional_std, overlap_param, iseed, od, od_cloud, ssa_cloud, g_cloud, planck_hl,
             emission, albedo, *, pdf=None, band_of_g=RRTMG_LW_BAND_OF_G, decorr_scaling=DECORR_SCALING,
             cloud_fraction_threshold=CLOUD_FRACTION_THRESHOLD, xp=None, chunk=CHUNK):
    """ecRad's ``solver_mcica_lw`` (layouts as :func:`tripleclouds_lw`; ``iseed`` the columns' integer seeds,
    ``pdf`` the PDF sampler table, default :func:`woof.core.ecrad_data.pdf_sampler`).  Returns the same
    keys as :func:`tripleclouds_lw`; ``cloud_cover`` is the generator's total cloud cover."""
    import cupy as cp
    xp = xp or cp
    from woof.core import ecrad_data
    pdf = pdf or ecrad_data.pdf_sampler()
    cf, fsd, op, ncol, nlev = _cloud_inputs(xp, cloud_fraction, fractional_std, overlap_param)
    band = xp.asarray(np.asarray(band_of_g, np.int32))
    ng = int(band.shape[0])
    nband = int(np.max(np.asarray(band_of_g))) + 1
    od = _f64(xp, od)
    _check("od", od, (ncol, nlev, ng))
    clouds = [_f64(xp, a) for a in (od_cloud, ssa_cloud, g_cloud)]
    for name, a in zip(("od_cloud", "ssa_cloud", "g_cloud"), clouds):
        _check(name, a, (ncol, nlev, nband))
    planck = _f64(xp, planck_hl)
    _check("planck_hl", planck, (ncol, nlev + 1, ng))
    em, al = _f64(xp, emission), _f64(xp, albedo)
    _check("emission", em, (ncol, ng))
    _check("albedo", al, (ncol, ng))
    ods, cover = _generator(xp, cf, op, fsd, _seeds(xp, iseed, ncol), ng, LW_SEED_OFFSET, cloud_fraction_threshold,
                            decorr_scaling, pdf)
    thr = np.float64(cloud_fraction_threshold)
    names = ("flux_up", "flux_dn", "flux_up_clear", "flux_dn_clear")
    out = {k: xp.zeros((ncol, nlev + 1), xp.float64) for k in (*names, "lw_derivative")}
    for c0 in range(0, ncol, chunk):
        c1 = min(ncol, c0 + chunk)
        n = c1 - c0
        s = slice(c0, c1)
        ws = xp.zeros(_MCICA_LW_SLOTS * (nlev + 1) * n * ng, xp.float64)
        _mfn("ecrad_mcica_lw_gpoint")(*_grid(n * ng), (
            np.int32(n), np.int32(nlev), np.int32(ng), np.int32(nband), thr, band, cf[s], ods[s], cover[s], od[s],
            clouds[0][s], clouds[1][s], clouds[2][s], planck[s], em[s], al[s], ws))
        res = [xp.zeros((n, nlev + 1), xp.float64) for _ in names]
        sums = xp.zeros(2 * n, xp.float64)
        _mfn("ecrad_mcica_lw_reduce")(*_grid(n * (nlev + 1)), (
            np.int32(n), np.int32(nlev), np.int32(ng), thr, cover[s], ws, *res, sums))
        _mfn("ecrad_mcica_lw_deriv_gpoint")(*_grid(n * ng), (
            np.int32(n), np.int32(nlev), np.int32(ng), thr, cover[s], sums, ws))
        deriv = xp.zeros((n, nlev + 1), xp.float64)
        _mfn("ecrad_mcica_lw_deriv_reduce")(*_grid(n * (nlev + 1)), (
            np.int32(n), np.int32(nlev), np.int32(ng), thr, cover[s], ws, deriv))
        for k, a in zip((*names, "lw_derivative"), (*res, deriv)):
            out[k][s] = a
    out["cloud_cover"] = cover
    return out


def mcica_sw(cloud_fraction, fractional_std, overlap_param, iseed, cos_sza, od, ssa, asymmetry, od_cloud, ssa_cloud,
             g_cloud, albedo_direct, albedo_diffuse, incoming, *, pdf=None, band_of_g=RRTMG_SW_BAND_OF_G,
             decorr_scaling=DECORR_SCALING, cloud_fraction_threshold=CLOUD_FRACTION_THRESHOLD, xp=None, chunk=CHUNK):
    """ecRad's ``solver_mcica_sw`` (layouts as :func:`tripleclouds_sw`).  Returns the same keys; columns with
    ``cos_sza <= 0`` get zero fluxes and, as ecRad leaves them, a cloud cover of -1."""
    import cupy as cp
    xp = xp or cp
    from woof.core import ecrad_data
    pdf = pdf or ecrad_data.pdf_sampler()
    cf, fsd, op, ncol, nlev = _cloud_inputs(xp, cloud_fraction, fractional_std, overlap_param)
    band = xp.asarray(np.asarray(band_of_g, np.int32))
    ng = int(band.shape[0])
    nband = int(np.max(np.asarray(band_of_g))) + 1
    mu0 = _f64(xp, cos_sza)
    _check("cos_sza", mu0, (ncol,))
    gas = [_f64(xp, a) for a in (od, ssa, asymmetry)]
    for name, a in zip(("od", "ssa", "asymmetry"), gas):
        _check(name, a, (ncol, nlev, ng))
    clouds = [_f64(xp, a) for a in (od_cloud, ssa_cloud, g_cloud)]
    for name, a in zip(("od_cloud", "ssa_cloud", "g_cloud"), clouds):
        _check(name, a, (ncol, nlev, nband))
    surf = [_f64(xp, a) for a in (albedo_direct, albedo_diffuse, incoming)]
    for name, a in zip(("albedo_direct", "albedo_diffuse", "incoming"), surf):
        _check(name, a, (ncol, ng))
    ods, cover = _generator(xp, cf, op, fsd, _seeds(xp, iseed, ncol), ng, 0, cloud_fraction_threshold,
                            decorr_scaling, pdf)
    thr = np.float64(cloud_fraction_threshold)
    names = ("flux_up", "flux_dn", "flux_dn_direct", "flux_up_clear", "flux_dn_clear", "flux_dn_direct_clear")
    out = {k: xp.zeros((ncol, nlev + 1), xp.float64) for k in names}
    for c0 in range(0, ncol, chunk):
        c1 = min(ncol, c0 + chunk)
        n = c1 - c0
        s = slice(c0, c1)
        ws = xp.zeros(_MCICA_SW_SLOTS * (nlev + 1) * n * ng, xp.float64)
        _mfn("ecrad_mcica_sw_gpoint")(*_grid(n * ng), (
            np.int32(n), np.int32(nlev), np.int32(ng), np.int32(nband), thr, band, mu0[s], cf[s], ods[s], cover[s],
            *[a[s] for a in gas], *[a[s] for a in clouds], *[a[s] for a in surf], ws))
        res = [xp.zeros((n, nlev + 1), xp.float64) for _ in names]
        _mfn("ecrad_mcica_sw_reduce")(*_grid(n * (nlev + 1)), (
            np.int32(n), np.int32(nlev), np.int32(ng), thr, mu0[s], cover[s], ws, *res))
        for k, a in zip(names, res):
            out[k][s] = a
    out["cloud_cover"] = xp.where(mu0 > 0.0, cover, -1.0)
    return out


# ---------------------------------------------------------------------------------------------------------
# RRTMG-IFS gas optics (kernels/ecrad_rrtm.cu: ecRad's ifsrrtm routines, translated by
# tools/ecrad_rrtm/transcribe_rrtm.py, and radiation_ifs_rrtm's gas_optics glue)

RRTM_KERNEL = KERNEL.parent / "ecrad_rrtm.cu"
RRTM_LAYOUT = Path(__file__).resolve().parent / "ecrad_rrtm_layout.json"
#: radiation_gas_constants: molar masses (g mol-1) and the order ecrad_rrtm_gas_optics takes the gases in
AIR_MOLAR_MASS = 28.970
GASES = ("h2o", "co2", "ch4", "n2o", "no2", "cfc11", "cfc12", "hcfc22", "ccl4", "o3")
GAS_MOLAR_MASS = {"h2o": 18.0152833, "co2": 44.011, "o3": 47.9982, "n2o": 44.013, "co": 28.0101, "ch4": 16.043,
                  "o2": 31.9988, "cfc11": 137.3686, "cfc12": 120.914, "hcfc22": 86.469, "ccl4": 153.823,
                  "no2": 46.0055}
#: radiation_config defaults
MIN_GAS_OD_LW = 1.0e-15
MIN_GAS_OD_SW = 0.0
_RRTM_GLUE_D = (607, 116)
_RRTM_GLUE_I = (7, 4)
RRTM_CHUNK = 256


def rrtm_kernel_source() -> str:
    kernels = KERNEL.parent
    return ((kernels / "glibc_flt32.cuh").read_text() + "\n" + (kernels / "glibc_flt64.cuh").read_text() + "\n"
            + RRTM_KERNEL.read_text())


def _ws_formula(name):
    import re
    m = re.search(rf"#define {name}\(klev\) \((\d+) \* \(klev\) \+ (\d+)\)", RRTM_KERNEL.read_text())
    return int(m.group(1)), int(m.group(2))


_LAYOUT_MODULES = {"l": "YOERRTA", "s": "YOESRTA"}
_LAYOUT_SHARED = {"lwn": "YOERRTWN", "lrf": "YOERRTRF", "swn": "YOESRTWN"}


def _table_key(name: str) -> str:
    import re
    base, suf = name.rsplit("_", 1)
    if suf in _LAYOUT_SHARED:
        return f"{_LAYOUT_SHARED[suf]}%{base.upper()}"
    m = re.fullmatch(r"([ls])(\d+)", suf)
    return f"{_LAYOUT_MODULES[m.group(1)]}{m.group(2)}%{base.upper()}"


@lru_cache(maxsize=None)
def _rrtm_host_tables():
    """The table buffers in the generated bind function's layout, plus TOTPLNK and DELWAVE."""
    from woof.core import ecrad_tables
    tables = ecrad_tables.tables()
    layout = json.loads(RRTM_LAYOUT.read_text())
    nd = sum(e["size"] for e in layout if e["kind"] == "double")
    ni = sum(e["size"] for e in layout if e["kind"] == "int")
    d, i = np.zeros(nd), np.zeros(max(ni, 1), np.int32)
    for e in layout:
        flat = np.asarray(tables[_table_key(e["name"])]).ravel(order="F")
        if flat.size != e["size"]:
            raise ValueError(f"{e['name']}: table has {flat.size} words, layout {e['size']}")
        if e["kind"] == "double":
            d[e["offset"]:e["offset"] + e["size"]] = flat
        else:
            i[e["offset"]:e["offset"] + e["size"]] = flat
    totplnk = np.asarray(tables["YOERRTWN%TOTPLNK"]).ravel(order="F")
    delwave = np.asarray(tables["YOERRTWN%DELWAVE"]).ravel(order="F")
    return d, i, totplnk, delwave


def gas_scale_factors(units: dict) -> np.ndarray:
    """``set_units(IMassMixingRatio)``'s factor per gas of :data:`GASES`: 1 for a gas given as a mass mixing
    ratio (or absent), ``1 * M_gas / M_air`` for one given as a volume mixing ratio."""
    out = np.ones(len(GASES))
    for k, g in enumerate(GASES):
        if units.get(g) == "vmr":
            out[k] = 1.0 * GAS_MOLAR_MASS[g] / AIR_MOLAR_MASS
    return out


def rrtm_gas_optics(pressure_hl, temperature_hl, gases: dict, units: dict, skin_temperature, cos_sza, lw_albedo,
                    *, solar_irradiance=1366.0, min_gas_od_lw=MIN_GAS_OD_LW, min_gas_od_sw=MIN_GAS_OD_SW, xp=None,
                    chunk=RRTM_CHUNK):
    """ecRad's RRTMG-IFS ``gas_optics`` (with ``planck_function_atmos``/``_surf``) on ``ncol`` columns, level 0
    at the top.  ``gases`` maps names of :data:`GASES` to (ncol, nlev) arrays (absent gases are zero) in the
    units ``units`` names ("mmr" or "vmr"); ``lw_albedo`` (ncol, 140) is 1 - the surface emissivity per
    g-point.  Returns ``od_lw`` (ncol, nlev, 140), ``planck_hl`` (ncol, nlev + 1, 140), ``lw_emission``
    (ncol, 140), ``od_sw``, ``ssa_sw`` (ncol, nlev, 112) and ``incoming_sw`` (ncol, 112)."""
    import cupy as cp
    xp = xp or cp
    ph = _f64(xp, pressure_hl)
    ncol, nh = ph.shape
    nlev = nh - 1
    th = _f64(xp, temperature_hl)
    _check("temperature_hl", th, (ncol, nlev + 1))
    unknown = set(gases) - set(GASES)
    if unknown:
        raise ValueError(f"gases not taken by the RRTMG-IFS gas optics: {sorted(unknown)}")
    gas = xp.zeros((len(GASES), ncol, nlev), xp.float64)
    for k, g in enumerate(GASES):
        if g in gases:
            a = _f64(xp, gases[g])
            _check(g, a, (ncol, nlev))
            gas[k] = a
    scale = xp.asarray(gas_scale_factors(units))
    skin, mu0 = _f64(xp, skin_temperature), _f64(xp, cos_sza)
    _check("skin_temperature", skin, (ncol,))
    _check("cos_sza", mu0, (ncol,))
    alb = _f64(xp, lw_albedo)
    _check("lw_albedo", alb, (ncol, 140))
    d, i, totplnk, delwave = _rrtm_host_tables()
    d, i, totplnk, delwave = (xp.asarray(a) for a in (d, i, totplnk, delwave))
    out = {"od_lw": xp.zeros((ncol, nlev, 140)), "planck_hl": xp.zeros((ncol, nlev + 1, 140)),
           "lw_emission": xp.zeros((ncol, 140)), "od_sw": xp.zeros((ncol, nlev, 112)),
           "ssa_sw": xp.zeros((ncol, nlev, 112)), "incoming_sw": xp.zeros((ncol, 112))}
    wd = _ws_formula("ECR_WS_D")
    wi = _ws_formula("ECR_WS_I")
    per_d = _RRTM_GLUE_D[0] * nlev + _RRTM_GLUE_D[1] + wd[0] * nlev + wd[1]
    per_i = _RRTM_GLUE_I[0] * nlev + _RRTM_GLUE_I[1] + wi[0] * nlev + wi[1]
    fn = _module(rrtm_kernel_source()).get_function("ecrad_rrtm_gas_optics")
    for c0 in range(0, ncol, chunk):
        c1 = min(ncol, c0 + chunk)
        n = c1 - c0
        s = slice(c0, c1)
        ws_d = xp.zeros(n * per_d, xp.float64)
        ws_i = xp.zeros(n * per_i, xp.int32)
        fatal = xp.zeros(n, xp.int32)
        res = {k: xp.zeros((n,) + v.shape[1:]) for k, v in out.items()}
        fn(*_grid(n, 64), (np.int32(n), np.int32(nlev), d, i, totplnk, delwave, ph[s], th[s],
                           xp.ascontiguousarray(gas[:, s]), scale, skin[s], mu0[s], np.float64(solar_irradiance),
                           np.float64(min_gas_od_lw), np.float64(min_gas_od_sw), alb[s],
                           res["od_lw"], res["planck_hl"], res["lw_emission"], res["od_sw"], res["ssa_sw"],
                           res["incoming_sw"], ws_d, ws_i, fatal))
        if int(xp.asnumpy(fatal).max() if hasattr(xp, "asnumpy") else fatal.max()) != 0:
            raise RuntimeError("ecRad RRTMG gas optics: workspace overrun or a fatal branch in the translation")
        for k in out:
            out[k][s] = res[k]
    return out


# ---------------------------------------------------------------------------------------------------------
# Cloud optics (kernels/ecrad_cloud_optics.cu): crop_cloud_fraction, SOCRATES liquid and Fu-IFS ice per band

CLOUD_KERNEL = KERNEL.parent / "ecrad_cloud_optics.cu"
#: radiation_config's default cloud_mixing_ratio_threshold
CLOUD_MIXING_RATIO_THRESHOLD = 1.0e-9
LIQUID_OPTICS_FILE = "socrates_droplet_scattering_rrtm.nc"
ICE_OPTICS_FILE = "fu_ice_scattering_rrtm.nc"


def cloud_kernel_source() -> str:
    return CLOUD_KERNEL.read_text()


@lru_cache(maxsize=None)
def cloud_coefficients() -> dict:
    """ecRad's cloud-optics coefficient tables (binary64, [band][coeff]) from its pinned data files."""
    import netCDF4
    from woof.core import ecrad_data
    out = {}
    for kind, name, ncoeff in (("liq", LIQUID_OPTICS_FILE, (16, 16)), ("ice", ICE_OPTICS_FILE, (11, 10))):
        with netCDF4.Dataset(ecrad_data.path(name)) as f:
            lw = np.ascontiguousarray(np.asarray(f.variables["coeff_lw"][:], np.float64))
            sw = np.ascontiguousarray(np.asarray(f.variables["coeff_sw"][:], np.float64))
        if lw.shape != (16, ncoeff[0]) or sw.shape != (14, ncoeff[1]):
            raise ValueError(f"{name}: coefficient tables are {lw.shape} and {sw.shape}")
        out[kind + "_lw"], out[kind + "_sw"] = lw, sw
    return out


def cloud_optics(pressure_hl, cloud_fraction, q_liquid, q_ice, re_liquid, re_ice, *,
                 cloud_fraction_threshold=CLOUD_FRACTION_THRESHOLD,
                 cloud_mixing_ratio_threshold=CLOUD_MIXING_RATIO_THRESHOLD, xp=None):
    """ecRad's ``crop_cloud_fraction`` and per-band ``cloud_optics`` (SOCRATES liquid, Fu-IFS ice) on ``ncol``
    columns, level 0 at the top: grid-box mean mixing ratios and effective radii (m) (ncol, nlev), pressure at
    half levels (ncol, nlev + 1).  Returns the cropped ``cloud_fraction`` and ``od_lw_cloud``,
    ``ssa_lw_cloud``, ``g_lw_cloud`` (ncol, nlev, 16), ``od_sw_cloud``, ``ssa_sw_cloud``, ``g_sw_cloud``
    (ncol, nlev, 14)."""
    import cupy as cp
    xp = xp or cp
    cf = _f64(xp, cloud_fraction)
    ncol, nlev = cf.shape
    ph = _f64(xp, pressure_hl)
    _check("pressure_hl", ph, (ncol, nlev + 1))
    fields = [_f64(xp, a) for a in (q_liquid, q_ice, re_liquid, re_ice)]
    for name, a in zip(("q_liquid", "q_ice", "re_liquid", "re_ice"), fields):
        _check(name, a, (ncol, nlev))
    co = {k: xp.asarray(v) for k, v in cloud_coefficients().items()}
    out = {"cloud_fraction": xp.zeros((ncol, nlev))}
    for k, nb in (("od_lw_cloud", 16), ("ssa_lw_cloud", 16), ("g_lw_cloud", 16), ("od_sw_cloud", 14),
                  ("ssa_sw_cloud", 14), ("g_sw_cloud", 14)):
        out[k] = xp.zeros((ncol, nlev, nb))
    fn = _module(cloud_kernel_source()).get_function("ecrad_cloud_optics")
    fn(*_grid(ncol * nlev), (np.int32(ncol), np.int32(nlev), np.float64(cloud_fraction_threshold),
                             np.float64(cloud_mixing_ratio_threshold), ph, cf, *fields, co["liq_lw"], co["liq_sw"],
                             co["ice_lw"], co["ice_sw"], out["cloud_fraction"], out["od_lw_cloud"],
                             out["ssa_lw_cloud"], out["g_lw_cloud"], out["od_sw_cloud"], out["ssa_sw_cloud"],
                             out["g_sw_cloud"]))
    return out


# ---------------------------------------------------------------------------------------------------------
# The whole scheme: radiation_interface's radiation() for the IFS configuration without aerosols

SOLVERS = ("mcica", "tripleclouds")


def radiation(pressure_hl, temperature_hl, gases: dict, units: dict, cloud_fraction, q_liquid, q_ice, re_liquid,
              re_ice, fractional_std, overlap_param, skin_temperature, cos_sza, sw_albedo_direct, sw_albedo_diffuse,
              lw_albedo, *, solver="mcica", iseed=None, solar_irradiance=1366.0, exact=False, xp=None):
    """ecRad 1.8.0's ``radiation`` for the IFS setup without aerosols: RRTMG-IFS gas optics
    (:func:`rrtm_gas_optics`), cropped clouds with SOCRATES/Fu-IFS optics (:func:`cloud_optics`), then the
    McICA or Tripleclouds solvers.  Surface properties per g-point: ``sw_albedo_direct``/``_diffuse``
    (ncol, 112), ``lw_albedo`` (ncol, 140) = 1 - emissivity (:func:`surface_per_gpoint` spreads broadband
    values).  ``iseed`` (McICA) defaults to ecRad's ``init_seed_simple`` (1..ncol).  Returns the fluxes
    (``flux_up_lw``, ``flux_dn_lw``, ..., ``lw_derivative``) and ``cloud_cover_lw``/``_sw`` (ncol, nlev + 1)."""
    import cupy as cp
    xp = xp or cp
    if solver not in SOLVERS:
        raise ValueError(f"ecRad solver {solver!r}: WOOF has {SOLVERS}")
    ncol = np.shape(cloud_fraction)[0]
    gas = rrtm_gas_optics(pressure_hl, temperature_hl, gases, units, skin_temperature, cos_sza, lw_albedo,
                          solar_irradiance=solar_irradiance, xp=xp)
    cld = cloud_optics(pressure_hl, cloud_fraction, q_liquid, q_ice, re_liquid, re_ice, xp=xp)
    cf = cld["cloud_fraction"]
    if solver == "mcica":
        seeds = np.arange(1, ncol + 1, dtype=np.int32) if iseed is None else np.asarray(iseed, np.int32)
        lw = mcica_lw(cf, fractional_std, overlap_param, seeds, gas["od_lw"], cld["od_lw_cloud"],
                      cld["ssa_lw_cloud"], cld["g_lw_cloud"], gas["planck_hl"], gas["lw_emission"], lw_albedo, xp=xp)
        sw = mcica_sw(cf, fractional_std, overlap_param, seeds, cos_sza, gas["od_sw"], gas["ssa_sw"],
                      xp.zeros_like(gas["ssa_sw"]), cld["od_sw_cloud"], cld["ssa_sw_cloud"], cld["g_sw_cloud"],
                      sw_albedo_direct, sw_albedo_diffuse, gas["incoming_sw"], xp=xp)
    else:
        lw = tripleclouds_lw(cf, fractional_std, overlap_param, gas["od_lw"], cld["od_lw_cloud"],
                             cld["ssa_lw_cloud"], cld["g_lw_cloud"], gas["planck_hl"], gas["lw_emission"], lw_albedo,
                             exact=exact, xp=xp)
        sw = tripleclouds_sw(cf, fractional_std, overlap_param, cos_sza, gas["od_sw"], gas["ssa_sw"],
                             xp.zeros_like(gas["ssa_sw"]), cld["od_sw_cloud"], cld["ssa_sw_cloud"],
                             cld["g_sw_cloud"], sw_albedo_direct, sw_albedo_diffuse, gas["incoming_sw"], xp=xp)
    out = {}
    for k in ("flux_up", "flux_dn", "flux_up_clear", "flux_dn_clear"):
        out[k.replace("flux_up", "flux_up_lw").replace("flux_dn", "flux_dn_lw")] = lw[k]
    out["lw_derivative"] = lw["lw_derivative"]
    out["cloud_cover_lw"] = lw["cloud_cover"]
    for k in ("flux_up", "flux_dn", "flux_dn_direct"):
        out[k + "_sw"] = sw[k]
        out[k + "_sw_clear"] = sw[k + "_clear"]
    out["cloud_cover_sw"] = sw["cloud_cover"]
    return out


def surface_per_gpoint(sw_albedo, lw_emissivity, *, sw_albedo_direct=None, xp=None):
    """Broadband surface properties per g-point as ``get_albedos`` forms them from a single albedo and
    emissivity band: ``sw_albedo_direct``/``_diffuse`` (ncol, 112) and ``lw_albedo`` = 1 - emissivity
    (ncol, 140)."""
    import cupy as cp
    xp = xp or cp
    a = _f64(xp, sw_albedo)
    ad = a if sw_albedo_direct is None else _f64(xp, sw_albedo_direct)
    e = _f64(xp, lw_emissivity)
    return {"sw_albedo_diffuse": xp.repeat(a[:, None], 112, axis=1),
            "sw_albedo_direct": xp.repeat(ad[:, None], 112, axis=1),
            "lw_albedo": xp.repeat((1.0 - e)[:, None], 140, axis=1)}
