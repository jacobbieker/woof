"""IFS turbulent diffusion (OpenIFS CY48R1.1 EDMF, ``VDFMAIN``), column kernels for every backend.

Transcribed from OpenIFS CY48R1.1 (Apache-2.0, ECMWF; licenses/LICENSE-OpenIFS-Apache-2.0.txt,
licenses/NOTICE-ECMWF-OpenIFS.txt) into ``kernels/ifs_vdf.cu``, one column per thread in binary64.

:func:`vdf_core` is VDFMAIN with the IFS flux boundary condition (the SCM's ``LSFCFLX`` path: sensible and
latent heat fluxes given, W m-2 positive downward) and the over-implicit scheme (``LWDS`` off,
``RVDIFTS`` = 1.5), without:

* its surface calls (SURFEXCDRIVER, SURFSEB, SURFPP). Their results arrive as the surface seam
  (:data:`SEAM`). Under the flux boundary condition none of SURFSEB's words reaches the atmosphere.
* the updraft VDFHGHTN. Its results arrive as inputs (:data:`UPDRAFT`).

It covers VDFDPBL, the cloudy-PBL correction, VDFEXCU (K profiles, top entrainment, cloud-top radiative
mixing), VDFTOFDC (turbulent orographic form drag), VDFDIFM (momentum, with the subgrid-orography
coefficients of :mod:`woof.core.ifs_gwd` solved together), VDFDIFH (slg and qt with the EDMF mass flux),
VDFINCR, the flux profiles and the humidity floor.

``pow``, ``exp`` and ``log`` are glibc's words (``glibc_flt64.cuh``).  Graded word for word against
OpenIFS VDFMAIN itself by ``tests/test_ifs_vdf_port.py`` (fixtures: ``tools/ifs_vdf_oracle``).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

#: OpenIFS CY48R1.1 YOMCST, as SETUP_CONSTANTS forms them (real Earth).
RG = 9.80665
_R = 6.0221367e23 * 1.380658e-23
RD = 1000.0 * _R / 28.9644
RV = 1000.0 * _R / 18.0153
RCPD = 3.5 * RD
RETV = RV / RD - 1.0
RLVTT = 2.5008e6
RLSTT = 2.8345e6
#: SUPHEC: moist cp neglected.
RVTMP2 = 0.0
#: PARPHY, SUVEXC, SUVDFS, SUVDF, SUCOND defaults.
RKAP = 0.4
REPDU2 = 0.1 ** 2
REPUST = 0.0001
RCDHALF = 16.0
RLAM = 150.0
RTOFDALPHA = 24.0
REPQMI = 1.0e-8
RVDIFTS = 1.5
#: The reference surface pressure of the reference pressures (IFS VP00).
P00 = 101325.0


#: VDFTOFDC's ZFACT1 = K1**(N1 - N2) / (IH * KFLT**N1), from its default-real (binary32) literals K1 = 0.003,
#: IH = 0.00102, KFLT = 0.00035, N1 = -1.9, N2 = -2.8, which gfortran folds at compile time (each pow
#: correctly rounded; ``tests/test_ifs_vdf_port.py`` recomputes it).
TOFD_FACT1 = float.fromhex("0x1.7f28871d058fbp-20")


def constants() -> np.ndarray:
    """The kernel's constant block (``cst``)."""
    return np.array([RG, RD, RCPD, RETV, RLVTT, RLSTT, RVTMP2, 1.0, 1.0, RKAP, REPDU2, REPUST, RCDHALF, RLAM,
                     RTOFDALPHA, REPQMI, RVDIFTS, TOFD_FACT1], np.float64)


def setup_levels(vah, vbh):
    """SUCUMF's ``NJKT1`` .. ``NJKT6`` (Fortran level numbers) from the half-level hybrid coefficients (top to
    surface); the reference pressures are the half-level means of ``A + B p0`` (SUSTA)."""
    vah, vbh = np.asarray(vah, np.float64), np.asarray(vbh, np.float64)
    nlev = vah.size - 1
    ph = vah + vbh * P00
    stpre = 0.5 * (ph[:-1] + ph[1:])
    out = {"njkt1": 2, "njkt2": 2, "njkt3": nlev - 2, "njkt4": None, "njkt5": None, "njkt6": None}
    for jlev in range(nlev, 1, -1):
        p = stpre[jlev - 1]
        for key, lim in (("njkt1", 350e2), ("njkt2", 60e2), ("njkt3", 950e2), ("njkt4", 850e2),
                         ("njkt5", 500e2), ("njkt6", 700e2)):
            if p > lim:
                out[key] = jlev
    out["njkt3"] = min(nlev - 2, out["njkt3"])
    return out


#: Level inputs (nlev, ncol), in slot order: the state (wind, T, q, cloud liquid and ice, full-level
#: geopotential), the radiative heating rates (K/s), the subgrid-orography coefficients (soteu, sotev
#: m s-2, sobeta s-1), the tendencies on entry (te K/s, qe, le, ie kg/kg/s, vom, vol m s-2) and the
#: updraft's Richardson number ``ri``.
LEVEL_IN = ("um1", "vm1", "tm1", "qm1", "lm1", "im1", "geom1", "hrlw", "hrsw", "soteu", "sotev", "sobeta",
            "te", "qe", "le", "ie", "vom", "vol", "ri")
#: Half-level inputs (nlev + 1, ncol): pressure, geopotential and the updraft's mass flux (kg m-2 s-1) and
#: its slg, qt, u and v.
HALF_IN = ("aphm1", "geoh", "mflx", "slguh", "qtuh", "uuh", "vuh")
#: Column inputs: z0m (m), the filtered orography standard deviation (m), surface currents, the surface
#: seam (kinematic momentum flux ``kmfl``, the lowest level's momentum exchange ``cfmlev`` and heat
#: diffusivity ``khlev``, snow evaporation and tile 7 fraction, tile 1 and 7 skin temperatures), the
#: external fluxes (W m-2, downward), the updraft's virtual heat flux ``khvfl`` and inversion height
#: ``zinv``, and the surface slg and qt fluxes ``difts``, ``diftq`` (the lowest flux profile values).
COLUMN_IN = ("z0m", "sigflt", "ucurr", "vcurr", "kmfl", "cfmlev", "khlev", "evapsnw", "frti7", "tskti1",
             "tskti7", "extshf", "extlhf", "khvfl", "zinv", "difts", "diftq")
#: Integer column inputs from the updraft: PBL type and the inversion, cloud base and top levels.
INT_IN = ("pbltype", "iinv", "icbase", "ictop")
LEVEL_OUT = ("te", "qe", "le", "ie", "vom", "vol", "kh", "km", "cfm", "cfh", "tofdc", "disgw3d", "udif", "vdif",
             "slgdif", "qtdif", "slge", "qte", "slgewodis")
HALF_OUT = ("difts", "diftq", "diftl", "difti", "strtu", "strtv", "strsou", "strsov")
COLUMN_OUT = ("pblh", "zinv", "vdis", "vdisg", "tofdu", "tofdv", "khfl", "kqfl")
INT_OUT = ("pbltype", "iinv", "icbase", "ictop")
_WS_SLOTS = 27
KERNEL = Path(__file__).resolve().parent / "kernels" / "ifs_vdf.cu"
#: Fewest levels VDFMAIN indexes within bounds (the mass-flux check reads KLEV - 2).
MIN_LEVELS = 4


def kernel_source() -> str:
    kernels = Path(__file__).resolve().parent / "kernels"
    return (kernels / "glibc_flt64.cuh").read_text() + "\n" + KERNEL.read_text()


#: No contraction in every numerics mode (the oracle is x86-64 baseline, no FMA).
MODULE_OPTIONS = ("--fmad=false", "-DGPUWM_ROUNDS_EACH_PRODUCT=1")


@lru_cache(maxsize=None)
def _module(source: str):
    import cupy as cp
    return cp.RawModule(code=source, options=MODULE_OPTIONS)


def _stack(xp, arrays, names, shape, dtype, what):
    blocks = []
    for name in names:
        if name not in arrays:
            raise ValueError(f"IFS VDF: missing {what} input {name!r}")
        a = xp.asarray(arrays[name], dtype=dtype)
        if tuple(a.shape) != shape:
            raise ValueError(f"IFS VDF: {name} must be {shape}, got {tuple(a.shape)}")
        blocks.append(a)
    return xp.ascontiguousarray(xp.stack(blocks))


def vdf_core(inputs: dict, *, njkt6: int, tstep: float, xp=None) -> dict:
    """VDFMAIN's core (module docstring) on ``ncol`` columns.  ``inputs`` holds every name of
    :data:`LEVEL_IN` (nlev, ncol), :data:`HALF_IN` (nlev + 1, ncol), :data:`COLUMN_IN` and :data:`INT_IN`
    (ncol,), top to surface.  Returns the names of :data:`LEVEL_OUT`, :data:`HALF_OUT`,
    :data:`COLUMN_OUT` and :data:`INT_OUT` (the PBL type and levels after the cloudy-PBL correction).
    The tendencies returned (te, qe, le, ie, vom, vol) include the ones passed in."""
    import cupy as cp
    xp = xp or cp
    nlev, ncol = np.shape(inputs["tm1"])
    if nlev < MIN_LEVELS:
        raise ValueError(f"IFS VDF needs at least {MIN_LEVELS} levels, got {nlev}")
    if not 1 <= njkt6 <= nlev:
        raise ValueError(f"njkt6 = {njkt6} must lie in 1..{nlev}")
    lin = _stack(xp, inputs, LEVEL_IN, (nlev, ncol), xp.float64, "level")
    hin = _stack(xp, inputs, HALF_IN, (nlev + 1, ncol), xp.float64, "half-level")
    cin = _stack(xp, inputs, COLUMN_IN, (ncol,), xp.float64, "column")
    iin = _stack(xp, inputs, INT_IN, (ncol,), xp.int32, "integer")
    lout = xp.zeros((len(LEVEL_OUT), nlev, ncol), xp.float64)
    hout = xp.zeros((len(HALF_OUT), nlev + 1, ncol), xp.float64)
    cout = xp.zeros((len(COLUMN_OUT), ncol), xp.float64)
    iout = xp.zeros((len(INT_OUT), ncol), xp.int32)
    out = {}
    if ncol:
        ws = xp.zeros(_WS_SLOTS * (nlev + 2) * ncol, xp.float64)
        cst = xp.asarray(constants())
        kernel = _module(kernel_source()).get_function("ifs_vdf_core_column")
        kernel(((ncol + 63) // 64,), (64,),
               (np.int32(ncol), np.int32(nlev), np.int32(njkt6), np.float64(tstep), cst, lin, hin, cin, iin,
                lout, hout, cout, iout, ws))
    for i, name in enumerate(LEVEL_OUT):
        out[name] = lout[i]
    for i, name in enumerate(HALF_OUT):
        out[name] = hout[i]
    for i, name in enumerate(COLUMN_OUT):
        out[name] = cout[i]
    for i, name in enumerate(INT_OUT):
        out[name] = iout[i]
    return out
