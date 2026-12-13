"""The opt-in native macOS maths: Apple's libm on the host, Metal's own maths on the GPU.

By default woof on macOS reproduces the words of the reference hosts: glibc's libm on the CPU and CUDA's on the GPU.
Where it cannot, it refuses by name (the RRFS/hrrrv5 TEMPO tables, framework_init_rrfs.tempo_compute_refusal) or
emulates them (the shipped glibc TEMPO fields of woof.core.tempo_rust; on Metal, the vendored correctly rounded
binary64 libm, glibc's binary32 routines evaluated in soft binary64, and kin).  ``WOOF_MAC_NATIVE_LIBM=1`` trades
those words for the platform's own maths, accepting results that differ in their last bits:

* host: the TEMPO tables tempo_table_compute writes with Apple's libm are used instead of refused, and
  tempo_rust leaves the TEMPO init blob's libm fields as Apple's libm computed them;
* Metal: the translator (woof.backend.translate, :func:`native_routes`) routes binary32 glibc
  emulations (gfk_*, mynn_glibc_*, glibc_*f, the strict powf) to Metal's ``precise::`` functions, and binary64
  libm calls to the df64 libm (woof/backend/metal/f64_df64.h) in every numerics mode, instead of the vendored
  correctly rounded libm (Metal has no binary64 type, so df64 is its native-speed binary64 maths).

Precedence: ``WOOF_TEMPO_GLIBC_TABLES`` (glibc words for the TEMPO tables) wins over this opt-in where both apply.

Exact mode is word-exact by definition, so this opt-in is refused by name there (``--physics-mode exact``,
``physics.mode = 'exact'``, ``GPUWM_WRF_EXACT=1``), as woof.ad refuses its own non-exact derivative under
WRF-exact mode.  Every run receipt (:func:`receipt`) and output file (:func:`output_attributes`) of a run with
the opt-in on says ``not exact: native macOS libm``.

Off (the default; the variable unset or 0), nothing changes: every word is as before.  On a host that is not
macOS the variable has no effect (CUDA and Linux hosts already run their native libm).
"""
from __future__ import annotations

import os
import sys

VARIABLE = "WOOF_MAC_NATIVE_LIBM"
#: what a receipt, an output attribute and a parity claim say about a run with the opt-in on
LABEL = "not exact: native macOS libm"
#: the global attribute an output file carries when the opt-in is on
ATTRIBUTE = "woof_mac_native_libm"


class NativeLibmRefusal(ValueError):
    """The opt-in in a mode that promises words it cannot give (exact mode)."""


def requested(environ=None) -> bool:
    """True when ``WOOF_MAC_NATIVE_LIBM=1``; False when unset or 0; anything else is refused by name."""
    value = (os.environ if environ is None else environ).get(VARIABLE, "").strip().lower()
    if value in ("", "0", "off", "false"):
        return False
    if value in ("1", "on", "true"):
        return True
    raise ValueError(f"{VARIABLE}={value!r}; expected 1 (opt in) or unset")


def active(environ=None, platform: str | None = None) -> bool:
    """True when the opt-in is requested on macOS (the only host where it changes anything)."""
    return (platform or sys.platform) == "darwin" and requested(environ)


def exact_refusal(what: str) -> str:
    return (f"{VARIABLE}=1 is set with {what}: exact mode is word-exact by definition, and the native macOS libm "
            f"gives other last bits ({LABEL}). Unset {VARIABLE} to run exact mode, or run correct mode.")


def refuse_exact_mode(physics_mode: str | None = None, environ=None, platform: str | None = None) -> None:
    """Raise :class:`NativeLibmRefusal` when the opt-in is active and the run is in exact mode: the named
    ``physics_mode`` is ``'exact'``, or the process runs WRF-exact arithmetic (``GPUWM_WRF_EXACT=1``)."""
    if not active(environ, platform):
        return
    env = os.environ if environ is None else environ
    if physics_mode == "exact":
        raise NativeLibmRefusal(exact_refusal("physics mode 'exact'"))
    if str(env.get("GPUWM_WRF_EXACT", "0")).strip() == "1":
        raise NativeLibmRefusal(exact_refusal("GPUWM_WRF_EXACT=1 (WRF-exact arithmetic)"))


def receipt(environ=None, platform: str | None = None) -> dict | None:
    """The block a run receipt carries when the opt-in is active, else None (receipts unchanged)."""
    if not active(environ, platform):
        return None
    env = os.environ if environ is None else environ
    glibc_tables = bool(str(env.get("WOOF_TEMPO_GLIBC_TABLES", "")).strip())
    return {
        "variable": VARIABLE,
        "label": LABEL,
        "exact": False,
        "host": ("Apple libm: TEMPO tables from glibc (WOOF_TEMPO_GLIBC_TABLES wins)" if glibc_tables
                 else "Apple libm: TEMPO tables computed on this host"),
        "metal": "Metal precise:: binary32 maths and the df64 binary64 libm in place of the CUDA/glibc words",
    }


def output_attributes(environ=None, platform: str | None = None) -> dict:
    """``{ATTRIBUTE: LABEL}`` for an output file's global attributes when the opt-in is active, else {}."""
    return {ATTRIBUTE: LABEL} if active(environ, platform) else {}


def stamp_write_request(request: dict, environ=None, platform: str | None = None) -> dict:
    """A stream-bridge write request (woof.hex.restart_v842 / restart_rrfs) with :func:`output_attributes` added to
    its ``global_attrs`` (and ``global_attribute_order``); the request itself when the opt-in is off or the request
    writes no global attributes."""
    extra = output_attributes(environ, platform)
    attrs = request.get("global_attrs")
    if not extra or request.get("operation") != "write" or not isinstance(attrs, dict) or not attrs:
        return request                          # an empty dict: the stream writes no global attributes
    stamped = {**request, "global_attrs": {**attrs, **extra}}
    order = request.get("global_attribute_order")
    if isinstance(order, list):
        stamped["global_attribute_order"] = order + [name for name in extra if name not in order]
    return stamped
