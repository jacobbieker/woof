"""The opt-in glibc 2.39 binary64 ``sin``, ``cos``, ``atan`` and ``asin`` for GPU kernels.

glibc's binary64 ``sin``, ``cos``, ``atan`` and ``asin`` (the IBM Accurate
Mathematical Library) are not correctly rounded, so no permissively licensed
function gives their words, and their code is LGPL-2.1-or-later. Kernels that
must equal a gfortran oracle's binary64 ``sin``/``cos``/``atan``/``asin``
word for word (MALI at RKIND 8: the strain-rate angle ``eTheta``, the
sphere's velocity reconstruction, the SHMIP forcings, 'seroussi' floating
melt; MPAS-Seaice's column package: the ccsm3 albedos, ``ice_atmo`` and the
delta-Eddington shortwave's orbit) therefore refuse those configurations by
name unless this opt-in is on.

The transcription is ``tools/glibc239_libm_gpu/glibc239_trig_flt64.cuh``, in
the form of glibc's x86-64 FMA variants. It is not package data: the
recast-woof and metal-woof wheels and every default build contain none of it
(see NOTICE). Only a source checkout with ``WOOF_GLIBC239_LIBM64=1`` uses it;
``WOOF_GLIBC239_LIBM64_SOURCE`` may name another copy of the header.

It gives glibc 2.39's words (and the oracle host's glibc 2.44 words, which
come from the same sources) for every ``atan`` and ``asin`` argument and every ``sin`` and
``cos`` argument below 105414350 in magnitude; above that glibc 2.44's build
of ``branred.c`` rounds some reductions differently
(``tools/glibc239_libm_gpu/verification.log``).

exact-cr (``WOOF_EXACT_CR=1``, opt-in): exact-mode physics with correctly
rounded binary64 trig in place of glibc's. Wherever this opt-in would
prepend the transcription, :func:`header_text` prepends
``cr_trig64_g239.cuh`` instead: the same ``g239::g239_*`` names over
woof's ``wcr_sin``/``wcr_atan`` (``f64cr.cuh``) and CORE-MATH's ``cr_cos``
(``cr_cos_flt64.cuh``) and ``cr_asin`` (``cr_asin_flt64.cuh``), all
permissive. Each call is within 1 ulp of glibc's word, so a run is within
rounding of exact mode, and NOT word-exact (:data:`CR_LABEL`). It lifts
exactly the refusals this opt-in lifts, and both at once are refused by
name. Corrected-mode routes that have no correctly rounded path of their
own take the same text (:func:`route` with ``corrected=True``).
"""
from __future__ import annotations

import os
from pathlib import Path

VARIABLE = "WOOF_GLIBC239_LIBM64"
SOURCE_VARIABLE = "WOOF_GLIBC239_LIBM64_SOURCE"
#: The macro a kernel unit sees when the transcription is prepended
MACRO = "WOOF_GLIBC239_TRIG64"
#: exact-cr: correctly rounded trig in place of the transcription
CR_VARIABLE = "WOOF_EXACT_CR"
#: The macro a kernel unit sees when the correctly rounded stand-ins are prepended (with :data:`MACRO`)
CR_MACRO = "WOOF_TRIG64_CR"
#: What a receipt and a parity claim say about an exact-cr run
CR_LABEL = "exact-cr: exact-mode physics, correctly rounded binary64 trig (within 1 ulp per call), not word-exact"
#: The kernel headers :func:`cr_header_text` composes, in order
CR_HEADERS = ("f64cr.cuh", "cr_cos_flt64.cuh", "cr_asin_flt64.cuh", "cr_trig64_g239.cuh")


def enabled() -> bool:
    """True when ``WOOF_GLIBC239_LIBM64=1`` (the opt-in), False when unset or 0."""
    value = os.environ.get(VARIABLE, "").strip().lower()
    if value in ("", "0", "off", "false"):
        return False
    if value in ("1", "on", "true", "glibc239"):
        return True
    raise ValueError(f"{VARIABLE}={value!r}; expected 1 (opt in) or unset")


def cr_requested(environ=None) -> bool:
    """True when ``WOOF_EXACT_CR=1`` (exact-cr), False when unset or 0."""
    value = (os.environ if environ is None else environ).get(CR_VARIABLE, "").strip().lower()
    if value in ("", "0", "off", "false"):
        return False
    if value in ("1", "on", "true"):
        return True
    raise ValueError(f"{CR_VARIABLE}={value!r}; expected 1 (opt in) or unset")


def route(corrected: bool = False) -> str | None:
    """The binary64 trig a glibc-gated kernel compiles: ``'glibc239'`` (the opt-in transcription),
    ``'cr'`` (exact-cr, or ``corrected`` for a corrected-mode route with no correctly rounded path of its
    own), or None (refused). Both opt-ins at once are refused by name."""
    glibc, cr = enabled(), cr_requested()
    if glibc and cr:
        raise ValueError(f"{VARIABLE}=1 and {CR_VARIABLE}=1 are both set: the first gives glibc's words, the "
                         "second the correctly rounded ones; set one")
    if glibc:
        return "glibc239"
    return "cr" if cr or corrected else None


def cr_header_text() -> str:
    """The correctly rounded stand-ins (permissive, package data), behind :data:`MACRO` and :data:`CR_MACRO`."""
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    return "\n".join((root / name).read_text(encoding="utf-8") for name in CR_HEADERS) + "\n"


def receipt(environ=None) -> dict | None:
    """The block a run receipt carries under exact-cr, else None."""
    if not cr_requested(environ):
        return None
    return {"variable": CR_VARIABLE, "label": CR_LABEL, "exact": False}


def header_path() -> Path:
    return Path(os.environ.get(SOURCE_VARIABLE) or
                Path(__file__).resolve().parents[2] / "tools" / "glibc239_libm_gpu" / "glibc239_trig_flt64.cuh")


def header_text(kind: str | None = None) -> str:
    """The trig ``kind`` names (default :func:`route`): the transcription behind its macro (raises when the
    checkout lacks it), or under exact-cr :func:`cr_header_text`."""
    if (kind or route()) == "cr":
        return cr_header_text()
    path = header_path()
    if not path.is_file():
        raise RuntimeError(
            f"{VARIABLE}=1 needs the opt-in glibc 2.39 transcription, {path}, which only a source "
            f"checkout carries (no wheel or container image does; see NOTICE); {SOURCE_VARIABLE} names another copy")
    return f"#define {MACRO} 1\n" + path.read_text(encoding="utf-8") + "\n"


def atan2_text(kind: str) -> str:
    """``g239::g239_atan2`` to follow :func:`header_text`: the transcription's (``tools/glibc239_libm_gpu/``, the
    same opt-in), or for ``'cr'`` woof's own over the stand-ins' ``g239_atan``, within 2 ulp of glibc's."""
    if kind == "cr":
        return CR_ATAN2
    path = header_path().with_name("glibc239_atan2_flt64.cuh")
    if not path.is_file():
        raise RuntimeError(f"{VARIABLE}=1 needs {path}, which only a source checkout carries "
                           "(no wheel or container image does; see NOTICE)")
    return path.read_text(encoding="utf-8")


CR_ATAN2 = """
namespace g239 {
// atan2 for finite arguments: the ratio's atan, moved to x < 0's half plane
__device__ __forceinline__ double g239_atan2(double y, double x)
{
    const double pi = 0x1.921fb54442d18p+1, low = 0x1.1a62633145c07p-53;
    if (x == 0.0 && y == 0.0) return copysign(__double_as_longlong(x) < 0 ? pi : 0.0, y);
    const bool steep = fabs(y) > fabs(x);
    const double a = g239_atan(steep ? __ddiv_rn(fabs(x), fabs(y)) : __ddiv_rn(fabs(y), fabs(x)));
    double r = a;
    if (steep) r = x < 0.0 ? __dadd_rn(__dmul_rn(0.5, pi), __dadd_rn(a, __dmul_rn(0.5, low)))
                           : __dsub_rn(__dmul_rn(0.5, pi), __dsub_rn(a, __dmul_rn(0.5, low)));
    else if (x < 0.0) r = __dsub_rn(pi, __dsub_rn(a, low));
    return copysign(r, y);
}
}  // namespace g239
"""


def refusal_suffix() -> str:
    """The sentence a refusal ends with: how to opt in."""
    return (f"; set {VARIABLE}=1 in a source checkout to use the opt-in LGPL transcription of glibc's "
            f"(see NOTICE), or {CR_VARIABLE}=1 (exact-cr) for the correctly rounded functions, within 1 ulp "
            "of glibc's and not word-exact")
