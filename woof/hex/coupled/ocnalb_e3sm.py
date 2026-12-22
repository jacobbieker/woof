"""E3SM v3.2.0's ocean albedos on the coupler's flux grid, on the GPU, opt-in.

``seq_flux_ocnalb_mct`` (``driver-mct/main/seq_flux_mct.F90``), word for
word:

- with ``flux_albav``: ``So_avsdr``/``So_anidr`` set to the namelist's
  ``seq_flux_mct_albdir`` and ``So_avsdf``/``So_anidf`` to its
  ``seq_flux_mct_albdif``, then the radiative fractions ``ifrad``/``ofrad``
  copied from ``ifrac``/``ofrac``;
- otherwise ``Faox_swdn`` and ``Faox_swup`` from the albedos ``xao`` holds
  and the atmosphere's four shortwave bands (0 where ``So_anidr`` is 1, the
  dark side), and, when ``nextsw_cday`` is below -0.5, nothing else;
- otherwise (``nextsw_cday >= -0.5``) the orbital albedo: ``shr_orb_decl``'s
  declination and, per point, ``shr_orb_cosz`` (``share/util/shr_orb_mod.F90``,
  the default path: no constant zenith angle, ``dt_avg`` or ``uniform_angle``)
  and the albedos (``0.026/(cosz**1.7 + 0.065)`` and the cubic; 1 on the dark
  side, ``cosz <= 0``), then ``ifrad``/``ofrad`` copied. E3SM reads the orbit
  (``orb_eccen``, ``orb_mvelpp``, ``orb_lambm0``, ``orb_obliqr``) from
  infodata each call, and the domain's latitude and longitude (degrees) on
  its first call into saved arrays; the port takes all of them per call
  (``eccen``, ``mvelpp``, ``lambm0``, ``obliqr``, ``lats``, ``lons``).

The orbital branch is glibc's sin, cos and asin (``shr_orb_decl``,
``shr_orb_cosz``) and pow (``cosz**1.7``, the MIT ``glibc_pow``). The trig is
the library's route (:func:`trig_route`): with ``WOOF_GLIBC239_LIBM64=1`` (a
source checkout; LGPL, never in a wheel) glibc 2.39's own words, word-exact to
E3SM; in ``physics_mode='correct'`` without it correctly rounded stand-ins
(``cr_trig64_g239.cuh``), each call within 1 ulp of glibc's, the albedos not
word-exact; in ``physics_mode='exact'`` without it :class:`AlbedoRefusal` by
name. ``eccf`` (``shr_orb_decl``'s second output) is not used by the albedo
and not computed. The non-orbital branches need no trig and run in every mode.

Refused (:class:`AlbedoRefusal`): the orbital branch without its orbit,
``lats`` or ``lons``, and in exact mode without the opt-in. Where E3SM stops
(the namelist's albedos negative: ``shr_sys_abort``) :class:`AlbedoAbort`;
where MCT stops (a field missing) :class:`CouplingAbort`.

This is not called by any default path. ``real(r8)`` only, one task. The
kernel (``ocnalb_e3sm.cu``) is held word for word to the routine cut
verbatim, ``shr_orb_mod`` verbatim and the pinned MCT, built with gfortran
``-O0 -ffp-contract=off`` against glibc's libm (``tools/e3sm_coupler_oracle``,
``tests/test_e3sm_ocnalb_parity.py``).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

E3SM_TAG = "v3.2.0"
E3SM_COMMIT = "648b167b7f95267a159a9fdee25faf604c2bfc4f"
MCT_COMMIT = "82b0071e69d14330b75d23b0bc68543ebea9aadc"
SOURCE_FILES = ("driver-mct/main/seq_flux_mct.F90:seq_flux_ocnalb_mct",
                "share/util/shr_orb_mod.F90:shr_orb_decl,shr_orb_cosz")
COMPILE_OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
_BLOCK = 128
PHYSICS_MODES = ("correct", "exact")
#: gfortran folds these (correctly rounded): SHR_CONST_PI, const_deg2rad = const_pi/180.0_r8, 13.0_r8/12.0_r8
SHR_CONST_PI = 3.14159265358979323846
CONST_DEG2RAD = SHR_CONST_PI / 180.0
R1312 = 13.0 / 12.0
MATH_HEADERS = ("glibc_flt64.cuh",)

#: the lookups, in the Fortran's order
XAO_FIELDS = ("So_anidr", "So_anidf", "So_avsdr", "So_avsdf", "Faox_swdn", "Faox_swup")
A2X_FIELDS = ("Faxa_swndr", "Faxa_swndf", "Faxa_swvdr", "Faxa_swvdf")
FRACTIONS = ("ifrac", "ifrad", "ofrac", "ofrad")
#: the kernel's X_* order
_KERNEL_XAO = ("So_avsdr", "So_anidr", "So_avsdf", "So_anidf", "Faox_swdn", "Faox_swup")


class CouplingAbort(RuntimeError):
    """MCT stopping the coupler (``die``), with its message."""


class AlbedoAbort(RuntimeError):
    """E3SM stopping the coupler (``shr_sys_abort``), with its message."""


class AlbedoRefusal(ValueError):
    """A configuration this port does not reproduce."""


def module_source(trig: str | None = None) -> str:
    """The unit; ``trig`` ('glibc239', 'cr' or None) is the trig the orbital kernel compiles
    (:func:`woof.core.glibc239_gpu.route`); None compiles the non-orbital kernel alone, which needs none."""
    import woof.core.kernels as kernels
    from woof.core import glibc239_gpu
    body = files("woof.hex.coupled").joinpath("ocnalb_e3sm.cu").read_text(encoding="utf-8")
    if not trig:
        return body
    root = Path(kernels.__file__).parent
    math = "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS)
    return glibc239_gpu.header_text(trig) + math + "\n" + body


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...], trig: str | None = None):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(trig), options, None, f"ocnalb_e3sm{'_' + trig if trig else ''}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _options() -> tuple[str, ...]:
    from woof.hex import numerics as _hex_numerics
    return _hex_numerics.options(COMPILE_OPTIONS, keep_ftz=True, numerics=_hex_numerics._bind())


def _device_of(a) -> int:
    return int(a.device.id)


def _av(name, array, fields, n=None):
    import cupy as cp
    if not isinstance(array, cp.ndarray):
        raise TypeError(f"{name} must be a cupy (device) array; it is {type(array).__name__}")
    if array.dtype != np.float64 or not array.flags.c_contiguous or array.ndim != 2:
        raise ValueError(f"{name} must be a C-contiguous float64 (lsize, nflds) array")
    fields = tuple(fields)
    if len(set(fields)) != len(fields) or int(array.shape[1]) != len(fields):
        raise ValueError(f"{name} has {array.shape[1]} fields; its list {fields} must name each once")
    if n is not None and int(array.shape[0]) != n:
        raise ValueError(f"{name} must have {n} points; it has {array.shape[0]}")
    return {f: k for k, f in enumerate(fields)}


def _need(pos, name, av):
    if name not in pos:
        raise CouplingAbort(f'm_AttrVect::indexRA_:: FATAL--attribute not found: "{name}" ({av})')
    return pos[name]


def _overlap(a, b) -> bool:
    if not a.size or not b.size:
        return False
    a0, b0 = int(a.data.ptr), int(b.data.ptr)
    return a0 < b0 + int(b.nbytes) and b0 < a0 + int(a.nbytes)


def trig_route(physics_mode: str) -> str:
    """The sin, cos and asin the orbital kernel compiles: 'glibc239' (the opt-in) or 'cr' (corrected mode
    without it); exact mode without the opt-in is refused by name."""
    from woof.hex.mpas_ice import rkind
    kind = rkind.trig64(corrected=physics_mode == "correct")
    if not kind:
        raise AlbedoRefusal("seq_flux_ocnalb_mct's orbital albedo in exact mode is refused without the opt-in: "
                            + rkind.trig_refusal("shr_orb_decl and shr_orb_cosz call glibc's double sin, cos and asin")
                            + "; physics_mode = 'correct' takes the correctly rounded ones")
    return kind


def _coord(name, array, n, device):
    import cupy as cp
    if not isinstance(array, cp.ndarray):
        raise TypeError(f"{name} must be a cupy (device) array; it is {type(array).__name__}")
    if array.dtype != np.float64 or not array.flags.c_contiguous or array.shape != (n,):
        raise ValueError(f"{name} must be a C-contiguous float64 array of {n} points (degrees)")
    if _device_of(array) != device:
        raise ValueError(f"{name} is on device {_device_of(array)}; the current device is {device}")


def seq_flux_ocnalb(*, a2x, a2x_fields, fractions, fractions_fields, xao, xao_fields, flux_albav: bool,
                    albdif: float, albdir: float, nextsw_cday: float, physics_mode: str = "correct",
                    eccen: float | None = None, mvelpp: float | None = None, lambm0: float | None = None,
                    obliqr: float | None = None, lats=None, lons=None) -> None:
    """``seq_flux_ocnalb_mct`` on the flux grid: updates ``xao`` and (with
    ``flux_albav`` or the orbital branch) ``fractions`` in place. Each is a cupy ``(lsize, nflds)``
    float64 array, MCT's rAttr in memory order. ``albdif``/``albdir`` are
    the namelist's ``seq_flux_mct_albdif``/``albdir``. The orbital branch
    (no ``flux_albav``, ``nextsw_cday >= -0.5``) needs the infodata's orbit (``eccen``,
    ``mvelpp``, ``lambm0``, ``obliqr``: ``orb_*``, radians) and the domain's ``lats`` and ``lons``
    (cupy float64 ``(lsize,)``, degrees); E3SM reads the latter on its first call, here every call.
    ``physics_mode`` ('correct' | 'exact') picks the orbital branch's trig (:func:`trig_route`)."""
    import cupy as cp
    for name, value in (("flux_albav", flux_albav),):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a bool")
    if physics_mode not in PHYSICS_MODES:
        raise ValueError(f"physics_mode {physics_mode!r}: one of {PHYSICS_MODES}")
    xpos = _av("xao", xao, xao_fields)
    n = int(xao.shape[0])
    apos = _av("a2x", a2x, a2x_fields, n)
    fpos = _av("fractions", fractions, fractions_fields, n)
    for x, y in ((xao, a2x), (xao, fractions), (fractions, a2x)):
        if _overlap(x, y):
            raise ValueError("xao, a2x and fractions must be separate arrays; two share memory")
    device = cp.cuda.Device().id
    for a in (xao, a2x, fractions):
        if _device_of(a) != device:
            raise ValueError(f"an array is on device {_device_of(a)}; the current device is {device}")
    # the first call's checks and lookups, in the Fortran's order
    if albdif < 0 or albdir < 0:
        raise AlbedoAbort("(seq_flux_ocnalb_mct) ERROR seq_flux_mct_inparm namelist not initialized")
    for f in XAO_FIELDS:
        _need(xpos, f, "xao")
    for f in A2X_FIELDS:
        _need(apos, f, "a2x")
    orbital = not flux_albav and nextsw_cday >= -0.5
    trig = None
    if orbital:
        missing = [k for k, v in (("eccen", eccen), ("mvelpp", mvelpp), ("lambm0", lambm0), ("obliqr", obliqr),
                                  ("lats", lats), ("lons", lons)) if v is None]
        if missing:
            raise AlbedoRefusal("seq_flux_ocnalb_mct's orbital albedo (flux_albav off, nextsw_cday >= -0.5) needs "
                                f"the orbit and the domain's coordinates: missing {', '.join(missing)}")
        for name, value in (("eccen", eccen), ("mvelpp", mvelpp), ("lambm0", lambm0), ("obliqr", obliqr)):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
                raise TypeError(f"{name} must be a real")
        _coord("lats", lats, n, device)
        _coord("lons", lons, n, device)
    kf = [-1] * 4
    if flux_albav or orbital:
        kf = [_need(fpos, f, "fractions") for f in FRACTIONS]
    if orbital:
        trig = trig_route(physics_mode)
    if n == 0:
        return
    kx = np.array([xpos[f] for f in _KERNEL_XAO], dtype=np.int32)
    ka = np.array([apos[f] for f in A2X_FIELDS], dtype=np.int32)
    dkx, dkf = cp.asarray(kx), cp.asarray(np.array(kf, dtype=np.int32))
    _module_on(device, _options()).get_function("ocnalb")(
        ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
        (xao, np.int32(len(xpos)), dkx, a2x, np.int32(len(apos)), cp.asarray(ka), fractions,
         np.int32(len(fpos)), dkf, np.int32(bool(flux_albav)),
         np.float64(albdif), np.float64(albdir), np.int32(n)))
    if orbital:
        _module_on(device, _options(), trig).get_function("ocnalb_orbital")(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
            (xao, np.int32(len(xpos)), dkx, fractions, np.int32(len(fpos)), dkf, lats, lons,
             np.float64(nextsw_cday), np.float64(eccen), np.float64(mvelpp), np.float64(lambm0),
             np.float64(obliqr), np.float64(albdif), np.float64(SHR_CONST_PI), np.float64(CONST_DEG2RAD),
             np.float64(R1312), np.int32(n)))
