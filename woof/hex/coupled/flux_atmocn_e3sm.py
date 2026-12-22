"""E3SM v3.2.0's atmosphere-ocean flux on the GPU, opt-in.

E3SM's coupler computes the turbulent fluxes between the atmosphere and the
ocean (the ``xao`` attribute vector) on its flux grid with
``seq_flux_atmocn_mct`` (``driver-mct/main/seq_flux_mct.F90``) over
``shr_flux_atmOcn`` (``share/util/shr_flux_mod.F90``). :func:`flux_mask` is
``seq_flux_init_mct``'s mask and :func:`seq_flux_atmocn` the flux, word for
word:

- the points the mask keeps read a2x and o2x (the dead models: E3SM's
  constants everywhere, and the mask set to 1 for good); ``emask`` drops a
  density below the single-precision literal ``1.0e-12`` (float32(1e-12)
  widened) and an ocean temperature below 1 K;
- ``shr_flux_atmOcn``'s E3SMv1 scheme (``ocn_surface_flux_scheme = 0``):
  the neutral drag, Monin-Obukhov iteration (``flux_max_iteration``,
  ``flux_convergence``), with the atmosphere's gustiness
  (``atm_gustiness``), the implicit stress (``atm_flux_method =
  'implicit_stress'``, ``shr_flux_update_stress``) and the cold-air
  outbreak scaling (``coldair_outbreak_mod``); points ``emask`` drops get
  ``shr_const_spval``;
- COARE v3.0 (``ocn_surface_flux_scheme = 1``, ``cor30a`` with ``psiuo``
  and ``psit_30``) with the implicit stress, and UA (2,
  ``shr_flux_atmOcn_UA``) with the explicit one, gustiness and the cold-air
  scaling as E3SM applies them;
- the diurnal cycle (``flux_diurnal``, ``shr_flux_atmOcn_diurnal`` over
  scheme 0 with the explicit stress or COARE with the implicit one): the
  warm layer and cool skin, their state in xao's ``*_diurn`` fields, the
  cold start (``first_call`` and not ``read_restart``), the local time's
  windows from ``tod``, ``dt`` and the longitude, and ``swpen`` and
  ``ocnsal`` folded without a prognostic ocean (``ocn_prognostic``);
- the write into ``xao`` where the mask is not 0: the fluxes, the
  reference-height values, ``So_u10withgusts = sqrt(So_duu10n)``, the ocean's
  ``So_fswpen``, and the diurnal fields: the cycle's state, else as read (0
  with dead models).

Where E3SM stops (``shr_sys_abort``: no iteration done, the vectors' sizes
differ, a scheme other than 0, 1 or 2 (0 or 1 with the diurnal cycle), the
diurnal cycle with the UA scheme)
this raises :class:`FluxAbort` with E3SM's message, and ``xao`` is
unchanged. Where MCT stops (a required field missing) :class:`CouplingAbort`.

Refused (:class:`FluxRefusal`): where E3SM's own result is undefined, COARE
with the explicit stress (cor30a reads wsresp(n) of an absent array) and UA
or the diurnal cycle's scheme 0 with the implicit stress (both multiply by
``vscl``, set only for a cold-air point); not ported, two-way wave coupling
(``wav_atm_coup = 'twoway'``) and an xao with the water isotopes' fluxes.

MAX and MIN in the new schemes are gfortran's (a tie or a NaN gives the
second argument, or the non-constant one). In the E3SMv1 kernel exact mode
(``FluxOptions.physics_mode = 'exact'``) gives the operand the compiled
Fortran gives at each call; otherwise three calls keep their earlier order.
The two differ only where one of those calls meets a NaN.

``psimhu``, ``psiuo``, ``psit_30`` and ``psi_ua`` call glibc's binary64 ``atan``; it is LGPL
and not correctly rounded. With the opt-in transcription
(``WOOF_GLIBC239_LIBM64=1``, :mod:`woof.core.glibc239_gpu`) the flux is
E3SM's word for word in either physics mode. Without it, corrected mode
(``FluxOptions.physics_mode = 'correct'``, the default) takes woof's
correctly rounded ``wcr_atan`` (``cr_trig64_g239.cuh``): each atan within
1 ulp of glibc's, the fields within rounding of E3SM's and not word-exact;
exact mode is refused by name (:func:`flux_mask`, which calls no atan,
sits outside the trig section and runs either way). ``exp``, ``log`` and ``pow`` (``x**0.5``)
are the shared MIT transcriptions of glibc's (``glibc_flt64.cuh``); ``x**3``
and ``x**4`` are libgcc's ``__powidf2`` as gfortran -O0 calls it; the
constant expressions gfortran folds (``log(zref/ztref)``, :func:`folded`)
are folded here on the host.

This is not called by any default path. ``real(r8)`` only, one task. The
kernels (``flux_atmocn_e3sm.cu``) are held word for word to E3SM's
``seq_flux_init_mct`` and ``seq_flux_atmocn_mct`` cut verbatim, over
``shr_flux_mod`` compiled verbatim and the pinned MCT, built with gfortran
``-O0 -ffp-contract=off`` (``tools/e3sm_coupler_oracle``,
``tests/test_e3sm_flux_atmocn_parity.py``).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

E3SM_TAG = "v3.2.0"
E3SM_COMMIT = "648b167b7f95267a159a9fdee25faf604c2bfc4f"
MCT_COMMIT = "82b0071e69d14330b75d23b0bc68543ebea9aadc"
SOURCE_FILES = ("driver-mct/main/seq_flux_mct.F90:seq_flux_init_mct,seq_flux_atmocn_mct",
                "share/util/shr_flux_mod.F90:shr_flux_atmOcn,shr_flux_atmOcn_UA,shr_flux_atmOcn_diurnal,"
                "shr_flux_update_stress,psi_ua,qsat_ua,rough_ua,cuberoot,cor30a,psiuo,psit_30")
COMPILE_OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
MATH_HEADERS = ("glibc_flt64.cuh",)
_BLOCK = 128

# shr_const_mod (v3.2.0), each operation of its parameter expressions rounded
# as gfortran folds them (MPFR at 53 bits: IEEE double, round to nearest)
SHR_CONST_BOLTZ = 1.38065e-23
SHR_CONST_AVOGAD = 6.02214e26
SHR_CONST_RGAS = SHR_CONST_AVOGAD * SHR_CONST_BOLTZ
SHR_CONST_RDAIR = SHR_CONST_RGAS / 28.966
SHR_CONST_RWV = SHR_CONST_RGAS / 18.016
SHR_CONST_ZVIR = (SHR_CONST_RWV / SHR_CONST_RDAIR) - 1.0
SHR_CONST_CPDAIR = 1.00464e3
SHR_CONST_CPVIR = (1.810e3 / SHR_CONST_CPDAIR) - 1.0
SHR_CONST_KARMAN = 0.4
SHR_CONST_G = 9.80616
SHR_CONST_LATVAP = 2.501e6
SHR_CONST_STEBOL = 5.670374419e-8
SHR_CONST_SPVAL = 1.0e30
ZREF, ZTREF = 10.0, 2.0
#: shr_flux_atmOcn's line that stops when a point did no iteration
NO_ITERATION_LINE = 476
#: shr_flux_atmOcn_diurnal's
NO_ITERATION_LINE_DIURNAL = 1930
SHR_CONST_TKFRZ = 273.15
SHR_CONST_ZSRFLYR = 3.0
SHR_CONST_OCN_REF_SAL = 34.7

#: the a2x and o2x fields read, in the kernel's order (None: optional)
A2X_FIELDS = ("Sa_z", "Sa_u", "Sa_v", "Sa_wsresp", "Sa_tau_est", "Sa_ugust", "Sa_ptem", "Sa_shum", "Sa_dens",
              "Sa_tbot", "Sa_pslv", "Faxa_lwdn", "Faxa_rainc", "Faxa_rainl", "Faxa_snowc", "Faxa_snowl")
O2X_FIELDS = ("So_t", "So_u", "So_v", "So_fswpen", "So_s")
#: the xao fields written, in the kernel's order
XAO_OUT = ("Faox_sen", "Faox_lat", "Faox_taux", "Faox_tauy", "Faox_evap", "So_tref", "So_qref", "So_ustar", "So_re",
           "So_ssq", "Faox_lwup", "So_duu10n", "So_u10", "So_u10withgusts", "So_fswpen")
XAO_DIURNAL = ("So_warm_diurn", "So_salt_diurn", "So_speed_diurn", "So_regime_diurn", "So_tskin_diurn",
               "So_tskin_day_diurn", "So_tskin_night_diurn", "So_cskin_diurn", "So_cskin_night_diurn",
               "So_tbulk_diurn", "So_warmmax_diurn", "So_windmax_diurn", "So_qsolavg_diurn", "So_windavg_diurn",
               "So_warmmaxinc_diurn", "So_windmaxinc_diurn", "So_qsolinc_diurn", "So_windinc_diurn",
               "So_ninc_diurn")
XAO_LOOKED_UP = ("Faox_swdn", "Faox_swup")
XAO_ISOTOPES = ("Faox_evap_16O", "Faox_evap_HDO", "Faox_evap_18O")
FLUX_METHODS = ("explicit", "implicit_stress")
PHYSICS_MODES = ("correct", "exact")
WAV_ATM_COUPLINGS = ("none", "twoway")
_F_DEAD, _F_IMPLICIT, _F_GUST, _F_COLDAIR, _F_COLD_START, _F_NOT_PROGNOSTIC, _F_FIRST_CALL = 1, 2, 4, 8, 16, 32, 64
_F_EXACT = 128


class CouplingAbort(RuntimeError):
    """MCT stopping the coupler (``die``), with its message."""


class FluxAbort(RuntimeError):
    """E3SM stopping the coupler (``shr_sys_abort``), with its message."""


class FluxRefusal(ValueError):
    """A configuration this port does not reproduce."""


@dataclass(frozen=True)
class FluxOptions:
    """The switches ``seq_flux_atmocn_mct`` reads: infodata's
    (``dead_comps``, ``ocn_surface_flux_scheme``, ``flux_diurnal``,
    ``coldair_outbreak_mod``, ``flux_convergence``, ``flux_max_iteration``,
    -1 meaning 30 with the implicit stress and 2 otherwise), seq_flds_mod's
    (``atm_flux_method``, ``atm_gustiness``, ``wav_atm_coup``) and the
    namelist's ``seq_flux_atmocn_minwind``. ``physics_mode`` is woof's
    (``config_physics_mode``): 'correct' takes the correctly rounded atan
    without the glibc opt-in; 'exact' needs the opt-in and takes the
    compiled Fortran's MAX and MIN operands in the E3SMv1 scheme."""

    dead_comps: bool = False
    ocn_surface_flux_scheme: int = 0
    flux_diurnal: bool = False
    coldair_outbreak_mod: bool = False
    #: E3SM's default: seq_infodata_mod.F90 and drv's namelist_definition_drv.xml both set 0.0
    flux_convergence: float = 0.0
    flux_max_iteration: int = -1
    atm_flux_method: str = "explicit"
    atm_gustiness: bool = False
    wav_atm_coup: str = "none"
    seq_flux_atmocn_minwind: float = 0.5
    #: infodata's read_restart and ocn_prognostic (the diurnal cycle reads them)
    read_restart: bool = False
    ocn_prognostic: bool = True
    physics_mode: str = "correct"

    def check(self) -> None:
        if self.physics_mode not in PHYSICS_MODES:
            raise ValueError(f"physics_mode {self.physics_mode!r}: one of {PHYSICS_MODES}")
        if self.atm_flux_method not in FLUX_METHODS:
            raise ValueError(f"atm_flux_method {self.atm_flux_method!r}: one of {FLUX_METHODS}")
        if self.wav_atm_coup not in WAV_ATM_COUPLINGS:
            raise ValueError(f"wav_atm_coup {self.wav_atm_coup!r}: one of {WAV_ATM_COUPLINGS}")
        for name in ("dead_comps", "flux_diurnal", "coldair_outbreak_mod", "atm_gustiness", "read_restart",
                     "ocn_prognostic"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f"{name} must be a bool")
        for name in ("ocn_surface_flux_scheme", "flux_max_iteration"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer")
        for name in ("flux_convergence", "seq_flux_atmocn_minwind"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), (int, float, np.floating)):
                raise TypeError(f"{name} must be a real")

    def max_iteration(self) -> int:
        if self.flux_max_iteration == -1:
            return 30 if self.atm_flux_method == "implicit_stress" else 2
        return int(self.flux_max_iteration)


def _refuse(option: str, value, why: str) -> None:
    raise FluxRefusal(f"{option} = {value!r} is not ported: {why}")


@lru_cache(maxsize=None)
def folded_al2() -> float:
    """``log(zref/ztref)``, which gfortran folds (correctly rounded)."""
    from decimal import Context, Decimal
    return float(Context(prec=60).ln(Decimal(ZREF / ZTREF)))


@lru_cache(maxsize=None)
def folded() -> tuple[float, ...]:
    """The constant expressions gfortran folds (MPFR, each operation
    correctly rounded): log(10/1e-4), 2*atan(1), sqrt(3), 4*atan(1)/sqrt(3),
    (-zetam)**(1/3) and (-zetat)**(-1/3) (UA), the diurnal's pexp, and swpen
    and ocnsal without a prognostic ocean."""
    from decimal import Context, Decimal
    c = Context(prec=60)

    def rn(x) -> float:
        return float(x)

    def ln(x: float) -> float:
        return rn(c.ln(Decimal(x)))

    def exp(x: float) -> float:
        return rn(c.exp(Decimal(x)))

    def pow_(x: float, y: float) -> float:
        return rn(c.power(Decimal(x), Decimal(y)))

    atan1 = rn(_pi_over_4(c))
    sqrt3 = rn(c.sqrt(Decimal(3)))
    third = 1.0 / 3.0
    pexp = ln(((1.0 / 0.15) - 0.5) / (1.0 - 0.5)) / ln(10.0)
    swpen = 0.67 * exp((-1.0 * SHR_CONST_ZSRFLYR) / 1.0) + 0.33 * exp((-1.0 * SHR_CONST_ZSRFLYR) / 17.0)
    return (ln(10.0 / 1.0e-4), 2.0 * atan1, sqrt3, (4.0 * atan1) / sqrt3, pow_(1.574, third), pow_(0.465, -third),
            pexp, swpen, SHR_CONST_OCN_REF_SAL / 1000.0)


def _pi_over_4(c):
    """pi/4 to the context's precision (Machin)."""
    from decimal import Decimal, localcontext

    def arctan_inv(x: int):
        with localcontext(c) as lc:
            lc.prec = c.prec + 10
            total, term, k, x2 = Decimal(0), Decimal(1) / x, 0, x * x
            while term:
                total += term / (2 * k + 1) if k % 2 == 0 else -term / (2 * k + 1)
                term /= x2
                k += 1
            return total
    with localcontext(c) as lc:
        lc.prec = c.prec + 10
        return 4 * arctan_inv(5) - arctan_inv(239)


def constants(options: FluxOptions) -> np.ndarray:
    """The kernel's constants array (``flux_atmocn_e3sm.cu``'s C_* order)."""
    return np.array([SHR_CONST_ZVIR, SHR_CONST_CPDAIR, SHR_CONST_CPVIR, SHR_CONST_KARMAN, SHR_CONST_G,
                     SHR_CONST_LATVAP, SHR_CONST_STEBOL, folded_al2(), float(options.seq_flux_atmocn_minwind),
                     float(options.flux_convergence), SHR_CONST_RGAS, SHR_CONST_TKFRZ, *folded()],
                    dtype=np.float64)


def module_source(trig: str | None = None) -> str:
    """The unit; ``trig`` ('glibc239', 'cr' or None) is the atan the flux compiles
    (:func:`woof.core.glibc239_gpu.route`); None compiles the mask alone."""
    import woof.core.kernels as kernels
    from woof.core import glibc239_gpu
    root = Path(kernels.__file__).parent
    math = "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS)
    body = files("woof.hex.coupled").joinpath("flux_atmocn_e3sm.cu").read_text(encoding="utf-8")
    return (glibc239_gpu.header_text(trig) if trig else "") + math + "\n" + body


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...], trig: str | None):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(trig), options, None,
                                   f"flux_atmocn_e3sm{'_' + trig if trig else ''}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _options() -> tuple[str, ...]:
    from woof.hex import numerics as _hex_numerics
    return _hex_numerics.options(COMPILE_OPTIONS, keep_ftz=True, numerics=_hex_numerics._bind())


def _device_of(a) -> int:
    return int(a.device.id)


def _launch(kernel: str, n: int, args, trig: str | None = None) -> None:
    import cupy as cp
    device = cp.cuda.Device().id
    for a in args:
        if isinstance(a, cp.ndarray) and _device_of(a) != device:
            raise ValueError(f"an array of {kernel} is on device {_device_of(a)}; the current device is {device}")
    if n > 0:
        _module_on(device, _options(), trig).get_function(kernel)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), tuple(args))


def _av(name, array, fields, n=None):
    """An attribute vector: a C-contiguous float64 cupy array ``(lsize, nflds)``."""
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


def _span(a):
    start = int(a.data.ptr)
    return start, start + int(a.nbytes)


def _overlap(a, b) -> bool:
    if not a.size or not b.size:
        return False
    (a0, a1), (b0, b1) = _span(a), _span(b)
    return a0 < b1 and b0 < a1


def flux_mask(*, dom, dom_fields, fractions, fractions_fields):
    """``seq_flux_init_mct``'s mask on the flux grid: an int32 cupy array, 0
    where the domain's ``mask`` is below 0.5 or ``ofrac + ifrac <= 0``."""
    import cupy as cp
    dpos = _av("dom", dom, dom_fields)
    n = int(dom.shape[0])
    fpos = _av("fractions", fractions, fractions_fields, n)
    if "mask" not in dpos:
        raise CouplingAbort('m_AttrVect::indexRA_:: FATAL--attribute not found: "mask" (dom)')
    ko, ki = _need(fpos, "ofrac", "fractions"), _need(fpos, "ifrac", "fractions")
    mask = cp.zeros(n, dtype=np.int32)
    # the mask's kernel sits outside the opt-in's #ifdef: no atan, so no refusal
    _launch("flux_init_mask", n, (mask, dom, np.int32(len(dpos)), np.int32(dpos["mask"]), fractions,
                                  np.int32(len(fpos)), np.int32(ko), np.int32(ki), np.int32(n)))
    return mask


def trig_route(options: FluxOptions) -> str:
    """The atan the flux compiles: 'glibc239' (the opt-in) or 'cr' (corrected mode without it); exact
    mode without the opt-in is refused by name."""
    from woof.hex.mpas_ice import rkind
    kind = rkind.trig64(corrected=options.physics_mode == "correct")
    if not kind:
        raise FluxRefusal("seq_flux_atmocn = the E3SMv1 scheme in exact mode is refused without the opt-in: "
                          + rkind.trig_refusal("shr_flux_atmOcn's psimhu calls glibc's double atan")
                          + "; physics_mode = 'correct' takes the correctly rounded atan")
    return kind


def seq_flux_atmocn(*, a2x, a2x_fields, o2x, o2x_fields, xao, xao_fields, mask, options: FluxOptions, tod: int = 0,
                    dt: int = 1800, first_call: bool = True, lons=None) -> None:
    """``seq_flux_atmocn_mct``: updates ``xao`` (a cupy ``(lsize, nflds)``
    float64 array, MCT's rAttr in memory order) in place from ``a2x`` and
    ``o2x`` on the same grid, with :func:`flux_mask`'s ``mask`` (int32; set
    to 1 everywhere with dead models, as E3SM's module mask is). Raises
    :class:`FluxAbort` where E3SM stops, leaving ``xao`` unchanged.

    The diurnal cycle also reads ``tod`` and ``dt`` (s), ``first_call``
    (E3SM's module flag: a cold start where ``read_restart`` is false) and
    ``lons``, the domain's ``lon`` (degrees east; float64 cupy, one per
    point)."""
    import cupy as cp
    if not isinstance(options, FluxOptions):
        raise TypeError("options must be a flux_atmocn_e3sm.FluxOptions")
    options.check()
    xpos = _av("xao", xao, xao_fields)
    n = int(xao.shape[0])
    apos = _av("a2x", a2x, a2x_fields)
    opos = _av("o2x", o2x, o2x_fields)
    if not isinstance(mask, cp.ndarray) or mask.dtype != np.int32 or mask.shape != (n,) \
            or not mask.flags.c_contiguous:
        raise ValueError(f"mask must be flux_mask's C-contiguous int32 cupy array of {n} points")
    for x, y in (("a2x", "xao"), ("o2x", "xao"), ("mask", "xao"), ("mask", "a2x"), ("mask", "o2x")):
        if _overlap({"a2x": a2x, "o2x": o2x, "xao": xao, "mask": mask}[x],
                    {"a2x": a2x, "o2x": o2x, "xao": xao, "mask": mask}[y]):
            raise ValueError(f"{x} and {y} share memory; seq_flux_atmocn needs separate arrays")
    # the indices seq_flux_atmocn_mct looks up on its first call (MCT stops without one)
    kx = [_need(xpos, f, "xao") for f in ("So_tref", "So_qref", "So_ustar", "So_re", "So_ssq", "So_u10",
                                           "So_u10withgusts", "So_duu10n", "Faox_taux", "Faox_tauy", "Faox_lat",
                                           "Faox_sen", "Faox_evap")]
    present = [f for f in XAO_ISOTOPES if f in xpos]
    kx += [_need(xpos, f, "xao") for f in ("Faox_lwup",) + XAO_LOOKED_UP + ("So_fswpen",) + XAO_DIURNAL]
    implicit = options.atm_flux_method == "implicit_stress"
    a_needed = ("Sa_z", "Sa_u", "Sa_v") + (("Sa_wsresp", "Sa_tau_est") if implicit else ()) \
        + (("Sa_ugust",) if options.atm_gustiness else ()) + ("Sa_tbot", "Sa_pslv", "Sa_ptem", "Sa_shum", "Sa_dens",
                                                               "Faxa_lwdn", "Faxa_rainc", "Faxa_rainl", "Faxa_snowc",
                                                               "Faxa_snowl")
    for f in a_needed:
        _need(apos, f, "a2x")
    for f in ("So_t", "So_u", "So_v", "So_fswpen", "So_s"):
        _need(opos, f, "o2x")
    if options.wav_atm_coup == "twoway":
        _refuse("wav_atm_coup", options.wav_atm_coup, "the two-way wave coupling's drag (cdn_wave) is not ported")
    if present:
        _refuse("xao fields", tuple(present), "the water isotopes' fluxes (wiso_flxoce) are not ported")
    if int(a2x.shape[0]) != n or int(o2x.shape[0]) != n:
        raise FluxAbort("(seq_flux_atmocn_mct) ERROR nloc sizes do not match")
    scheme = int(options.ocn_surface_flux_scheme)
    diurnal = bool(options.flux_diurnal)
    if diurnal:
        if scheme == 2:
            raise FluxAbort("(seq_flux_atmocn_mct) ERROR cannot use flux_diurnal with UA flux scheme")
        if scheme == 0 and implicit:
            _refuse("flux_diurnal with atm_flux_method", options.atm_flux_method,
                    "shr_flux_atmOcn_diurnal's scheme 0 multiplies the adjusted wind by vscl, which it sets only "
                    "with coldair_outbreak_mod and a cold point (unset or stale otherwise)")
    if scheme == 1 and not implicit:
        _refuse("ocn_surface_flux_scheme = 1 with atm_flux_method", options.atm_flux_method,
                "E3SM's COARE call passes wsresp(n) and tau_est(n) of absent optional arrays (undefined; it "
                "segfaults in the oracle)")
    if scheme == 2 and implicit:
        _refuse("ocn_surface_flux_scheme = 2 with atm_flux_method", options.atm_flux_method,
                "shr_flux_atmOcn_UA multiplies the adjusted wind by vscl, which it sets only with "
                "coldair_outbreak_mod and a cold point (unset or stale otherwise)")
    if diurnal:
        if isinstance(tod, bool) or not isinstance(tod, (int, np.integer)) or isinstance(dt, bool) \
                or not isinstance(dt, (int, np.integer)):
            raise TypeError("tod and dt must be integers (seconds)")
        if not isinstance(first_call, (bool, np.bool_)):
            raise TypeError("first_call must be a bool")
        if not isinstance(lons, cp.ndarray) or lons.dtype != np.float64 or lons.shape != (n,) \
                or not lons.flags.c_contiguous:
            raise ValueError(f"the diurnal cycle needs lons: the domain's lon, a C-contiguous float64 cupy array "
                             f"of {n} points")
    if not diurnal and scheme not in (0, 1, 2):
        raise FluxAbort("(shr_flux_atmOcn)  subroutine shr_flux_atmOcn requires ocn_surface_flux_scheme = 0 or 1")
    trig = trig_route(options)
    ka = np.array([apos.get(f, -1) if f in a_needed else -1 for f in A2X_FIELDS], dtype=np.int32)
    ko = np.array([opos[f] for f in O2X_FIELDS], dtype=np.int32)
    flags = (_F_DEAD * options.dead_comps) | (_F_IMPLICIT * implicit) | (_F_GUST * options.atm_gustiness) \
        | (_F_COLDAIR * options.coldair_outbreak_mod) | (_F_EXACT * (options.physics_mode == "exact"))
    if n == 0:
        return
    work = cp.empty((n, 14), dtype=np.float64)
    noiter = cp.zeros(n, dtype=np.int32)
    keep = mask.copy()
    kdiurnal = np.array([xpos[f] for f in XAO_DIURNAL], dtype=np.int32)
    kout = np.array([xpos[f] for f in XAO_OUT], dtype=np.int32)
    head = (mask, a2x, np.int32(len(apos)), cp.asarray(ka), o2x, np.int32(len(opos)), cp.asarray(ko))
    cst = cp.asarray(constants(options))
    dstate = cp.empty((n, len(XAO_DIURNAL)), dtype=np.float64) if diurnal else work
    if diurnal:
        flags |= (_F_COLD_START * (bool(first_call) and not options.read_restart)) \
            | (_F_NOT_PROGNOSTIC * (not options.ocn_prognostic)) | (_F_FIRST_CALL * bool(first_call))
        _launch("flux_atmocn_diurnal", n, (work, dstate, noiter) + head + (
            xao, np.int32(len(xpos)), cp.asarray(kout), cp.asarray(kdiurnal), np.int32(xpos["Faox_swdn"]), np.int32(xpos["Faox_swup"]),
            lons, cst, np.int32(options.max_iteration()), np.int32(flags), np.int32(scheme), np.int32(tod),
            np.int32(dt), np.int32(n)), trig)
    elif scheme == 0:
        _launch("flux_atmocn", n, (work, noiter) + head + (cst, np.int32(options.max_iteration()), np.int32(flags),
                                                           np.int32(n)), trig)
    else:
        _launch("flux_atmocn_coare" if scheme == 1 else "flux_atmocn_ua", n,
                (work,) + head + (cst, np.int32(flags), np.int32(n)), trig)
    if bool(noiter.any()):
        mask[...] = keep
        if bool((noiter == 2).any()):
            raise FluxAbort("(shr_flux_atmOcn_diurnal)  shr_flux_atmOcn_diurnal requires ocn_surface_flux_scheme "
                            "= 0 or 1")
        line = NO_ITERATION_LINE_DIURNAL if diurnal else NO_ITERATION_LINE
        raise FluxAbort(f"No iterations performed ERROR in shr_flux_mod.F90 at line {line}")
    _launch("flux_atmocn_write", n, (xao, np.int32(len(xpos)), cp.asarray(kout), cp.asarray(kdiurnal),
                                     np.int32(kdiurnal.size), work, mask, np.int32(bool(options.dead_comps)),
                                     dstate, np.int32(diurnal), np.int32(n)), trig)
