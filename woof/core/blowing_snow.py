"""Blowing-snow sublimation (opt-in): ``blowing_snow = "dery-yau"``.

Not WRF: woof's own code, written from the papers (no LGPL, NVIDIA-derived
or CeCILL code).  Off by default, refused in exact mode and with any land
surface but Noah-MP (``woof.config.validate_run_config``).

Method (kernels/blowing_snow.cu, one launch per surface call):

* the column sublimation rate of Dery & Yau (2001, BLM 99, eqs 10-14 and
  Table II; the same fit as Dery & Yau 2002, JGR 107 D23 4679, eq 7 and
  Table 1), a cubic in U10 and the thermodynamic term xi of Rogers & Yau
  (1989), in mm day-1 SWE, clamped at zero;
* a yes/no occurrence as in Dery & Yau (2002): snow, T2 < 0 C, RHi < 1 and
  U10 above the Li & Pomeroy (1997) threshold (9.9 m s-1 for wet snow);
* operator split after the Noah-MP step: the mass leaves the top snow layer
  (ice and thickness at its ice density, or SNEQV/SNOWH with no layers) and
  enters the atmosphere as a surface vapour flux, ``qfx`` + Qs, ``lh`` +
  Ls Qs and ``hfx`` - Ls Qs, which the PBL that follows in the same surface
  call carries into the column (the latent cooling of sublimating drifting
  snow taken from the air).  ``acbssub`` accumulates the mass, kg m-2.

LIMITATIONS
-----------
* The 2001 paper normalises the fit by the saltation mixing ratio at the
  threshold, ``Qs = Q0s qbsalt(Ut)/qb0`` (qb0 at Ut = 6.975 m s-1); the 2002
  paper writes ``/U'`` and gives no value for U'.  This version uses Q0s,
  the reference-threshold fit, as it stands.  qbsalt (Dery & Yau 1999b) can
  be added once it is extracted.
* No horizontal transport (PBSM-style redistribution is not carried).
* ``acbssub`` is an in-memory diagnostic: it is not written to history or
  restart files, and starts at zero on a restart.

Sanity value: at -10 C, RHi 0.7, U10 15 m s-1 and 1013 hPa the rate is
2.86 mm day-1, the order of magnitude the papers show.
"""

from __future__ import annotations

import numpy as np

#: RunConfig.blowing_snow values: "off" (default) and the Dery-Yau scheme.
BLOWING_SNOW_CHOICES = ("off", "dery-yau")

#: Dery & Yau (2001) Table II / (2002) Table 1: a0..a9.
DERY_YAU_COEFFICIENTS = (
    3.78407e-1, -8.64089e-2, -1.60570e-2, 7.25516e-4, -1.25650e-1,
    2.48430e-2, -9.56871e-4, 1.24600e-2, 1.56862e-3, -2.93002e-4)

LS = 2.838e6          # J kg-1, latent heat of sublimation
RV = 461.5
KAIR = 0.024          # W m-1 K-1
RHO_ICE = 900.0
EPS = 0.622
KEEP = 0.1            # kg m-2 of ice left in the top layer (or SNEQV)
NSNOW = 3

_THREADS = 128


def qsi_dery_yau(t, p):
    """Saturation specific humidity over ice, Dery & Yau (2002) (p in Pa)."""
    t = np.asarray(t, dtype=np.float64)
    return (3.8 / (np.asarray(p, dtype=np.float64) / 100.0)) * np.exp(
        21.87 * (t - 273.16) / (t - 7.66))


def threshold_li_pomeroy(t, wet=False):
    """Li & Pomeroy (1997) 10 m transport threshold, m s-1 (t in K)."""
    tc = np.asarray(t, dtype=np.float64) - 273.15
    return np.where(wet, 9.9, 9.43 + 0.18 * tc + 0.0033 * tc * tc)


def sublimation_rate_reference(u10, t, rhi, p):
    """The paper formulas in float64: Qs in mm day-1 SWE, clamped at zero,
    before the occurrence test."""
    u = np.asarray(u10, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    esi = qsi_dery_yau(t, p) * p / EPS
    diff = 2.21e-5 * (t / 273.15) ** 1.94 * (101325.0 / p)
    fk = (LS / (RV * t) - 1.0) * LS / (KAIR * t)
    fd = RV * t / (diff * esi)
    xi = (np.asarray(rhi, dtype=np.float64) - 1.0) / (2.0 * RHO_ICE * (fk + fd))
    x = -xi * 1.0e12
    a = DERY_YAU_COEFFICIENTS
    qs = (a[0] + a[1] * x + a[2] * x * x + a[3] * x ** 3 + a[4] * u
          + a[5] * x * u + a[6] * x * x * u + a[7] * u * u + a[8] * x * u * u
          + a[9] * u ** 3)
    return np.maximum(qs, 0.0)


def active(cfg) -> bool:
    """True when the run asks for blowing-snow sublimation."""
    return getattr(cfg, "blowing_snow", "off") != "off"


def _contiguous(fields, name, dtype):
    import cupy as cp
    a = fields[name]
    if getattr(a, "dtype", None) == dtype and a.flags.c_contiguous:
        return a, False
    return cp.ascontiguousarray(a, dtype=dtype), True


def step(fields, *, dt: float, xice_threshold: float = 0.5) -> None:
    """One blowing-snow update after the Noah-MP call.  Mutates ``fields``
    (``snow``, ``snowh``, ``snicexy``, ``zsnsoxy``, ``qfx``, ``hfx``,
    ``lh``, ``acbssub``) on the device, in one launch."""
    import cupy as cp
    from woof.core.kernels import get_kernel
    shape = fields["snow"].shape
    if "acbssub" not in fields:
        fields["acbssub"] = cp.zeros(shape, dtype=np.float32)
    names = ("snow", "snowh", "isnowxy", "snicexy", "snliqxy", "zsnsoxy",
             "t2", "q2", "psfc", "u10", "v10", "xland", "xice", "qfx",
             "hfx", "lh", "acbssub")
    written = ("snow", "snowh", "snicexy", "zsnsoxy", "qfx", "hfx", "lh",
               "acbssub")
    arrays = {}
    copied = {}
    for name in names:
        dtype = np.int32 if name == "isnowxy" else np.float32
        arrays[name], copied[name] = _contiguous(fields, name, dtype)
    n = int(np.prod(shape))
    get_kernel("blowing_snow", "blowing_snow_dery_yau")(
        ((n + _THREADS - 1) // _THREADS,), (_THREADS,),
        (*(arrays[name] for name in names), np.float32(dt),
         np.float32(xice_threshold), np.int64(n)))
    for name in written:
        if copied[name]:
            fields[name][...] = arrays[name].reshape(fields[name].shape)
