"""The snow and sea-ice start settings a prepared start is bound to.

The observed snow (SNODAS, IMS cover), observed sea ice and ice-thickness starts, and hex R1's Noah-MP
snow-pack start are defaults now, each with an environment opt-out or opt-in.  A start prepared under one
setting must not be reused under another, so every prepared-start key (woof.ingest.prepared_cache's
identity, hex's gfs_v17 companion cache) carries :func:`material`: each variable's normalised value, or
None when it is unset (the default).
"""

from __future__ import annotations

import os

ENV_NAMES = (
    "WOOF_SNOW_ANALYSIS",
    "WOOF_SNOW_COVER",
    "WOOF_SEA_ICE_ANALYSIS",
    "WOOF_SEA_ICE_THICKNESS",
    "WOOF_HEX_SNOW_ANALYSIS",
    "WOOF_HEX_SNOW_COVER",
    "WOOF_HEX_SEA_ICE_ANALYSIS",
    "WOOF_HEX_NOAHMP_SNOW_TINIT",
    "WOOF_SNOW_DA",
    "WOOF_HEX_SNOW_DA",
)


def material() -> dict[str, str | None]:
    """``{name: value or None}`` for every variable in :data:`ENV_NAMES`, in that order."""
    out = {name: (os.environ.get(name, "").strip().lower() or None) for name in ENV_NAMES}
    # The snow DA's depths change under the store-QC switch.  Named only when set, so the default key is unchanged.
    qc = os.environ.get("WOOF_WIS2_QC", "").strip().lower()
    if qc not in ("", "0", "off"):
        out["WOOF_WIS2_QC"] = qc
    return out
