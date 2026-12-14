"""The history codec a forecast can actually write.

Upstream's recipes and defaults name ``deflate-fast`` (libdeflate). The MPAS physics route (every suite but
``tempo_edmf``) writes its histories with the bundled ``rw_mpas_stream``, and a build of that bridge without the
codec stops the run at its first history write. The bridge's own ``--abi`` line says which codecs it writes, so an
unusable ``deflate-fast`` becomes ``deflate`` (the same values, zlib bytes) with a warning, and a bridge that has
the codec is used as before.
"""
from __future__ import annotations

import warnings

ENGINE_COLUMN_SUITE = "tempo_edmf"


def usable_history_codec(requested: str, physics_suite: str) -> str:
    """``requested`` unless it is ``deflate-fast`` and this suite's history writer cannot write it."""
    if requested != "deflate-fast" or str(physics_suite) == ENGINE_COLUMN_SUITE:
        return requested
    try:
        from woof.hex import restart_v842

        written = restart_v842.bridge_codecs()
    except Exception:  # noqa: BLE001 -- no bridge: the door's own refusal names it
        return requested
    if requested in written:
        return requested
    warnings.warn(f"history_codec deflate-fast: the MPAS physics route's rw_mpas_stream writes only "
                  f"{', '.join(sorted(written))}; using deflate (same values, zlib bytes)", stacklevel=2)
    return "deflate"
