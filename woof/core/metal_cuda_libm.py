"""The opt-in CUDA-word binary64 libm for woof.ad's derivative units on Metal (``WOOF_METAL_CUDA_LIBM=1``).

By default the Metal translation of a woof.ad derivative unit (the regional adjoint's generated YSU, Noah,
surface-layer tangent-linear and adjoint units, and kin) computes binary64 exp, log, pow, tanh, expm1,
atan and log10 with woof's vendored libm (woof/backend/translate/vendor_libm64.cuh: correctly rounded, or Rust
libm).  CUDA's libdevice gives other last bits, so Metal's adjoint words differ from CUDA's at libm level
(docs/adjoint.md, "On Metal").  ``WOOF_METAL_CUDA_LIBM=1`` makes those seven functions CUDA's: a
transcription of the PTX NVRTC 13.4 emits for them, with the reciprocal-seed table an RTX A6000 (sm_86)
measured (tools/cuda_libm64/; NOTICE, "CUDA binary64 libm transcription").  Such a unit's binary64 is then
soft-float in every numerics mode (the transcription needs IEEE binary64 operations), so with it Metal
gives the A6000's words.

The transcription is NVIDIA-derived, so it is opt-in only: it lives in tools/cuda_libm64/, which no wheel
carries; only a source checkout (or ``WOOF_METAL_CUDA_LIBM_SOURCE`` naming a copy) has it.  It is refused
together with ``WOOF_MAC_NATIVE_LIBM=1``, which asks for the platform's maths instead.  Every adjoint-test
and run receipt of a process with it on carries a ``metal_cuda_libm`` block (:func:`receipt`).

Off (the default; unset or 0) nothing changes.  On CUDA it has no effect (CUDA runs its own libm).
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

VARIABLE = "WOOF_METAL_CUDA_LIBM"
SOURCE_VARIABLE = "WOOF_METAL_CUDA_LIBM_SOURCE"
#: the binary64 functions the transcription gives (CUDA's names)
FUNCTIONS = ("exp", "log", "pow", "tanh", "expm1", "atan", "log10")
LABEL = "CUDA-word binary64 libm (NVIDIA-derived opt-in; RTX A6000 reciprocal seeds)"
#: a unit built on woof.ad's derivative header (its own text includes it)
_AD_UNIT = re.compile(r'#\s*include\s*"ad_(?:gpuwm_compat|dual_rev)\.cuh"')
#: the option every woof.ad derivative module compiles with (woof.numerics), header or not: the Noah
#: surface-diagnostics and held-top YSU adjoints carry their own maths and include neither header
AD_OPTION = "-DGPUWM_AD_NO_CONTRACTION=1"


class CudaLibmRefusal(ValueError):
    """The opt-in combined with one it contradicts."""


def requested(environ=None) -> bool:
    """True when ``WOOF_METAL_CUDA_LIBM=1``; False when unset or 0; anything else is refused by name."""
    value = (os.environ if environ is None else environ).get(VARIABLE, "").strip().lower()
    if value in ("", "0", "off", "false"):
        return False
    if value in ("1", "on", "true"):
        return True
    raise ValueError(f"{VARIABLE}={value!r}; expected 1 (opt in) or unset")


def check(environ=None, platform: str | None = None) -> None:
    """Refuse the opt-in together with ``WOOF_MAC_NATIVE_LIBM=1`` (CUDA's words vs the platform's maths)
    where both would act: on macOS."""
    if (platform or sys.platform) != "darwin" or not requested(environ):
        return
    from woof.core import mac_native_libm
    if mac_native_libm.active(environ, platform):
        raise CudaLibmRefusal(
            f"{VARIABLE}=1 and {mac_native_libm.VARIABLE}=1 are both set: one asks for CUDA's binary64 words, "
            "the other for the native macOS maths. Unset one of them.")


def active(environ=None, platform: str | None = None) -> bool:
    """True when the opt-in is requested on macOS (the Metal backend's host; elsewhere it changes nothing),
    and not refused."""
    check(environ, platform)
    return (platform or sys.platform) == "darwin" and requested(environ)


def is_ad_unit(source: str, options=()) -> bool:
    """A woof.ad derivative unit: compiled with :data:`AD_OPTION`, or built on woof.ad's derivative header."""
    return AD_OPTION in tuple(options or ()) or bool(_AD_UNIT.search(source))


def applies(source: str, options=(), environ=None, platform: str | None = None) -> bool:
    """True when the opt-in is active and ``source`` (compiled with ``options``) is a woof.ad derivative unit."""
    return active(environ, platform) and is_ad_unit(source, options)


def source_path(environ=None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get(SOURCE_VARIABLE) or
                Path(__file__).resolve().parents[2] / "tools" / "cuda_libm64" / "cuda_libm64.cuh")


def source_text(environ=None) -> str:
    """The transcription's text; refused by name when this install has none (no wheel does)."""
    path = source_path(environ)
    if not path.is_file():
        raise RuntimeError(
            f"{VARIABLE}=1 needs the opt-in transcription of CUDA's binary64 libm, {path}, which only a source "
            f"checkout carries (no wheel or container image does; see NOTICE); {SOURCE_VARIABLE} names another copy")
    return path.read_text(encoding="utf-8")


def digest(environ=None) -> str:
    """sha256 of the transcription's text (refused by name when this install has none)."""
    return hashlib.sha256(source_text(environ).encode("utf-8")).hexdigest()


def receipt(environ=None, platform: str | None = None) -> dict | None:
    """The block a receipt carries when the opt-in is on, else None (receipts unchanged)."""
    if not active(environ, platform):
        return None
    path = source_path(environ)
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return {"variable": VARIABLE, "label": LABEL, "functions": list(FUNCTIONS),
            "applies_to": "woof.ad derivative units on Metal (binary64 soft-float)",
            "source": str(path), "sha256": digest}
