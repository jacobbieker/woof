"""The ocean's books vector layout (arwen_global.ocean_dyn.model.BOOKS, gpuwm-global 0.5.3), for coupling_books."""
from __future__ import annotations

BOOKS = ("steps", "heat_content0_j", "heat_sources_j", "salt_content0", "salt_sources",
         "volume0_m3", "frazil_j", "sponge_heat_j", "restoring_heat_j", "sss_salt",
         "salt_flux_removed", "remap_residual_heat_j", "ab_steps", "sponge_salt", "spare2", "spare3")
