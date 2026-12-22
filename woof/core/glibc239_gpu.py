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

Corrected-mode routes with no correctly rounded path of their own (the
E3SM coupler's flux psimhu atan and orbital albedo) take, without this
opt-in, ``cr_trig64_g239.cuh`` (:func:`route` with ``corrected=True``,
:func:`cr_header_text`): the same ``g239::g239_*`` names over woof's
``wcr_sin``/``wcr_atan`` (``f64cr.cuh``) and CORE-MATH's ``cr_cos``
(``cr_cos_flt64.cuh``) and ``cr_asin`` (``cr_asin_flt64.cuh``), all
permissive. Each call is within 1 ulp of glibc's word; not word-exact.
"""
from __future__ import annotations

import os
from pathlib import Path

VARIABLE = "WOOF_GLIBC239_LIBM64"
SOURCE_VARIABLE = "WOOF_GLIBC239_LIBM64_SOURCE"
#: The macro a kernel unit sees when the transcription is prepended
MACRO = "WOOF_GLIBC239_TRIG64"
#: The macro a kernel unit sees when the correctly rounded stand-ins are prepended (with :data:`MACRO`)
CR_MACRO = "WOOF_TRIG64_CR"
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


def route(corrected: bool = False) -> str | None:
    """The binary64 trig a glibc-gated kernel compiles: ``'glibc239'`` (the opt-in transcription),
    ``'cr'`` (``corrected``: a corrected-mode route with no correctly rounded path of its own), or None
    (refused)."""
    if enabled():
        return "glibc239"
    return "cr" if corrected else None


def cr_header_text() -> str:
    """The correctly rounded stand-ins (permissive, package data), behind :data:`MACRO` and :data:`CR_MACRO`."""
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    return "\n".join((root / name).read_text(encoding="utf-8") for name in CR_HEADERS) + "\n"


def header_path() -> Path:
    return Path(os.environ.get(SOURCE_VARIABLE) or
                Path(__file__).resolve().parents[2] / "tools" / "glibc239_libm_gpu" / "glibc239_trig_flt64.cuh")


def header_text(kind: str | None = None) -> str:
    """The trig ``kind`` names (default :func:`route`): the transcription behind its macro (raises when the
    checkout lacks it), or for ``'cr'`` :func:`cr_header_text`."""
    if (kind or route()) == "cr":
        return cr_header_text()
    path = header_path()
    if not path.is_file():
        raise RuntimeError(
            f"{VARIABLE}=1 needs the opt-in glibc 2.39 transcription, {path}, which only a source "
            f"checkout carries (no wheel does; see NOTICE); {SOURCE_VARIABLE} names another copy")
    return f"#define {MACRO} 1\n" + path.read_text(encoding="utf-8") + "\n"


def refusal_suffix() -> str:
    """The sentence a refusal ends with: how to opt in."""
    return (f"; set {VARIABLE}=1 in a source checkout to use the opt-in LGPL transcription of glibc's "
            "(see NOTICE)")
