"""IFS gravity-wave drag (OpenIFS CY48R1.1), column kernels for every backend.

Two schemes, transcribed from OpenIFS CY48R1.1 (Apache-2.0, ECMWF; licenses/LICENSE-OpenIFS-Apache-2.0.txt,
licenses/NOTICE-ECMWF-OpenIFS.txt) into ``kernels/ifs_gwd.cu``, one column per thread in binary64:

* :func:`gwdrag` -- ``GWDRAG`` with ``GWSETUP`` and ``GWPROFIL``: the Lott and Miller (1997) subgrid
  orography scheme (gravity-wave stress from the low-level flow, low-level blocking and wake drag).  It
  returns, as in the IFS, the coefficients its vertical diffusion applies: ``du/dt = soteu - sobeta * u``
  (:func:`apply_sso` applies them on their own, implicitly in ``sobeta``).
* :func:`gwdrag_wms` -- ``GWDRAG_WMS``: the Warner-McIntyre-Scinocca non-orographic scheme at SUGWWMS's
  defaults (one launch level near 450 hPa, launch flux 3.75 mPa per azimuth reduced below 30 km grid
  length and gone at 3.5 km, a tropical Gaussian reduction).  It returns tendencies and fluxes.

The setup integers come from the grid's reference pressures as SUGWD/SUGWWMS form them
(:func:`setup_levels`).  ``ATAN``/``SIN``/``COS`` are glibc's words with the opt-in transcription
(``WOOF_GLIBC239_LIBM64=1``, :mod:`woof.core.glibc239_gpu`) and the correctly rounded ones otherwise
(each within 1 ulp of glibc's); ``EXP`` is glibc's.  Graded word for word against the OpenIFS objects
themselves by ``tests/test_ifs_gwd_port.py`` (fixtures: ``tools/ifs_gwd_oracle``).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

#: OpenIFS CY48R1.1 YOMCST, as SETUP_CONSTANTS forms them (real Earth).
RG = 9.80665
RA = 6371229.0
RPI = 2.0 * np.arcsin(1.0)
_R = 6.0221367e23 * 1.380658e-23
RD = 1000.0 * _R / 28.9644
RCPD = 3.5 * RD
RHOUR = 3600.0
#: The reference surface pressure of the reference pressures (IFS VP00).
P00 = 101325.0
#: SUGWWMS's default launch pressure (Pa).
WMS_LAUNCH_PA = 45000.0

_IFS_GWDRAG_SLOTS = 12
_IFS_WMS_SLOTS = 22
KERNEL = Path(__file__).resolve().parent / "kernels" / "ifs_gwd.cu"


def setup_levels(vah, vbh, stpre=None, nlev=None):
    """SUGWD's ``NKTOPG``, ``NGWDTOP`` and ``NGWDLIM`` and SUGWWMS's ``NLAUNCH`` (Fortran level numbers,
    1 = model top) from the half-level hybrid coefficients (top to surface) and the reference full-level
    pressures ``stpre`` (default: the half-level means of ``A + B p0``)."""
    vah, vbh = np.asarray(vah, np.float64), np.asarray(vbh, np.float64)
    klev = vah.size - 1 if nlev is None else nlev
    if stpre is None:
        ph = vah + vbh * P00
        stpre = 0.5 * (ph[:-1] + ph[1:])
    stpre = np.asarray(stpre, np.float64)
    zsigt, zpr = 0.94, 80000.0
    nktopg = klev
    zpm1r = np.zeros(klev + 1)
    for jk in range(klev, 0, -1):
        zpm1r[jk] = 0.5 * (vah[jk - 1] + vah[jk] + zpr * (vbh[jk - 1] + vbh[jk]))
        if zpm1r[jk] / zpr >= zsigt:
            nktopg = jk
    ngwdtop = 1
    for jk in range(1, klev + 1):
        if zpm1r[jk] < 9.9:
            ngwdtop = jk
    zplim = 5000.0 if klev > 19 else 1000.0
    ngwdlim = 0
    for jk in range(klev, 0, -1):
        if stpre[jk - 1] >= zplim:
            ngwdlim = jk
    nlaunch = klev - 1
    for jk in range(klev, 1, -1):
        if stpre[jk - 1] > WMS_LAUNCH_PA:
            nlaunch = jk
    return {"nktopg": nktopg, "ngwdtop": ngwdtop, "ngwdlim": ngwdlim, "nlaunch": nlaunch}


def wms_timestep(tstep: float) -> float:
    """SUGWWMS's GTPHYGWWMS: the non-orographic scheme's own step (s), its tendencies held between calls."""
    g = RHOUR if tstep < RHOUR else 2.0 * tstep
    return float(int(g / tstep)) * tstep


def gaw_from_dx(dx):
    """The IFS's normalised grid-box area for a grid length ``dx`` (m): GWDRAG_WMS recovers
    ``2 RA sqrt(pi gaw)``."""
    return (np.asarray(dx, np.float64) / (2.0 * RA)) ** 2 / np.pi


def _trig_kind() -> str:
    from woof.core import glibc239_gpu
    return glibc239_gpu.route(corrected=True)


def kernel_source(trig: str | None = None) -> str:
    from woof.core import glibc239_gpu
    kernels = Path(__file__).resolve().parent / "kernels"
    kind = trig or _trig_kind()
    return ((kernels / "glibc_flt64.cuh").read_text() + "\n" + glibc239_gpu.header_text(kind) + "\n"
            + KERNEL.read_text())


@lru_cache(maxsize=None)
def _module(source: str):
    import cupy as cp
    return cp.RawModule(code=source, options=("--fmad=false",))


def _kernels():
    module = _module(kernel_source())
    return module.get_function("ifs_gwdrag_column"), module.get_function("ifs_gwdrag_wms_column")


def _f64(xp, a):
    return xp.ascontiguousarray(xp.asarray(a, dtype=xp.float64))


def gwdrag(aph, ap, geo, t, u, v, hstd, gamma, theta, sig, *, levels, xp=None):
    """GWDRAG on ``ncol`` columns.  Level arrays (nlev, ncol), ``aph`` (nlev + 1, ncol), top to surface;
    column arrays (ncol,).  Returns ``soteu``, ``sotev`` (m s-2), ``sobeta`` (s-1) and ``gamma`` as
    GWDRAG leaves it (floored at 1e-7)."""
    import cupy as cp
    xp = xp or cp
    t = _f64(xp, t)
    nlev, ncol = t.shape
    args = [_f64(xp, a) for a in (aph, ap, geo)] + [t] + [_f64(xp, a) for a in (u, v, hstd)]
    gam = _f64(xp, gamma).copy()
    rest = [_f64(xp, a) for a in (theta, sig)]
    out = [xp.zeros((nlev, ncol), xp.float64) for _ in range(3)]
    ws = xp.zeros(_IFS_GWDRAG_SLOTS * (nlev + 2) * ncol, xp.float64)
    kernel, _ = _kernels()
    kernel(((ncol + 63) // 64,), (64,),
           (np.int32(ncol), np.int32(nlev), np.int32(levels["nktopg"]), np.int32(levels["ngwdlim"]),
            np.int32(levels["ngwdtop"]), np.float64(RD), np.float64(RCPD), *args, gam, *rest, *out, ws))
    return {"soteu": out[0], "sotev": out[1], "sobeta": out[2], "gamma": gam}


def gwdrag_wms(t, u, v, ap, aph, geo, gelat, gaw, *, levels, tstep, xp=None):
    """GWDRAG_WMS on ``ncol`` columns (layout as :func:`gwdrag`; ``gelat`` in radians, ``gaw`` from
    :func:`gaw_from_dx`), run at ``wms_timestep(tstep)``.  Returns ``tenu``, ``tenv`` (m s-2) and
    ``fluxu``, ``fluxv`` (Pa, nlev + 1 half levels)."""
    import cupy as cp
    xp = xp or cp
    t = _f64(xp, t)
    nlev, ncol = t.shape
    args = [t] + [_f64(xp, a) for a in (u, v, ap, aph, geo, gelat, gaw)]
    tend = [xp.zeros((nlev, ncol), xp.float64) for _ in range(2)]
    flux = [xp.zeros((nlev + 1, ncol), xp.float64) for _ in range(2)]
    ws = xp.zeros(_IFS_WMS_SLOTS * (nlev + 2) * ncol, xp.float64)
    _, kernel = _kernels()
    kernel(((ncol + 63) // 64,), (64,),
           (np.int32(ncol), np.int32(nlev), np.int32(levels["nlaunch"]), np.float64(wms_timestep(tstep)),
            np.float64(RD), np.float64(RCPD), np.float64(RA), np.float64(RPI), *args, *tend, *flux, ws))
    return {"tenu": tend[0], "tenv": tend[1], "fluxu": flux[0], "fluxv": flux[1]}


def apply_sso(u, v, soteu, sotev, sobeta, dt):
    """The SSO coefficients applied on their own over ``dt``, implicitly in ``sobeta`` as the IFS vertical
    diffusion treats them (``vdfdifm``: ``u+ = (u + dt soteu) / (1 + dt sobeta)``), returned as tendencies.
    The IFS solves them together with the turbulent diffusion; a WOOF PBL applies them after its own."""
    un = (u + dt * soteu) / (1.0 + dt * sobeta)
    vn = (v + dt * sotev) / (1.0 + dt * sobeta)
    return (un - u) / dt, (vn - v) / dt
