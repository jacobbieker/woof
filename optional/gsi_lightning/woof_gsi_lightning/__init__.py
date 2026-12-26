# WOOF-OPTIN: gsi_lightning
"""GSI's lightning-to-reflectivity proxy for WOOF: an explicit opt-in.

``convert_lghtn2ref`` and ``read_Lightning2cld`` from NOAA-EMC/GSI's
``gsdcloud`` (LGPL-3.0), ported exactly (:mod:`.convert`), the adapter from
WOOF's lightning counts (:mod:`.adapter`) and the heating-window writer
(:mod:`.windows`).  See ../LICENSE, ../COPYING.GPL-3 and ../NOTICE.md.  This
package is in no wheel and no default build; it is reached only through
``woof.optin.load("gsi_lightning")`` with ``WOOF_ENABLE_GSI_LIGHTNING=1`` in
a source checkout.
"""

from __future__ import annotations

from pathlib import Path

#: optional/gsi_lightning: LICENSE, NOTICE.md and oracle/.
ROOT = Path(__file__).resolve().parents[1]
#: NOAA-EMC/GSI commit and the files this opt-in ports, by sha256.
GSI_COMMIT = "f5be29ce1ac3a1c89f88f4e67f4153e2092c982b"
GSI_PINS = {
    "src/GSD/gsdcloud/convert_lghtn2ref.f90":
        "6cd2549c610673c020bac57660d4b4d4227f075e4dc5f70bf691bf5516e91247",
    "src/GSD/gsdcloud/read_Lightning_cld.f90":
        "171c3fad46952c2e6687d659e2577b71d315068b2e103c1540d8b285a248eac2",
    "src/GSD/gsdcloud/kinds.f90":
        "fcdd1c0424a1163199888e84cba28f24253319710b7a2f6a63ff1159e80c48bf",
}

from .adapter import (height_agl_from_z_w, lightning_reports,  # noqa: E402
                      proxy_from_lightning_grid, proxy_reflectivity)
from .convert import convert_lghtn2ref, read_lightning2cld  # noqa: E402

__all__ = ["GSI_COMMIT", "GSI_PINS", "ROOT", "convert_lghtn2ref", "height_agl_from_z_w",
           "lightning_reports", "proxy_from_lightning_grid", "proxy_reflectivity",
           "read_lightning2cld"]
