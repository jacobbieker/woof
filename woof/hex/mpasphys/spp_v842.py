"""WRF's SPP for the PBL (``spp_pbl``) on the MPAS suite route (``&spp``).

A WOOF-only option: MPAS-A v8.4.2 fixes ``spp_pbl = 0`` at both MYNN call
sites (mpas_atmphys_driver_pbl.F, mpas_atmphys_driver_sfclayer.F), and its
Registry has no SPP option.  The MYNN PBL and MYNN surface-layer ports
(bl_mynn_v842, sf_mynn_v842) already carry the scheme's own stochastic
branches (module_bl_mynn.F rstoch_col, module_sf_mynn.F rstoch1d), word for
word with the rest of the transcription; this module supplies the pattern
and switches them on, as WRF's PBL and surface drivers do when
``spp_pbl = 1`` (both read ``pattern_spp_pbl``).

``&spp`` options (all off by default; a run without the group is
byte-identical to one before it existed):

``config_spp_pbl``
    logical; perturb MYNN (``config_pbl_scheme = 'bl_mynn'``, on its GPU
    port) and, when the surface layer is ``sf_mynn``, its roughness lengths,
    with one pattern, as WRF.
``config_spp_conv`` / ``config_spp_lsm``
    refused by name when true: MPAS v8.4.2's convection and land-surface
    schemes (Grell-Freitas' MPAS version, Kain-Fritsch, Tiedtke, Noah,
    Noah-MP) carry no SPP consumer.  WRF's spp_conv (GF) and spp_lsm (RUC)
    run on the WOOF column route (``--physics spp_conv=1`` / ``spp_lsm=1``,
    woof.hex.spp).  On the RRFS fork route ``config_spp_lsm`` alone is taken
    in correct mode (:func:`resolve_rrfs`): RUC's hydraulic operator, the
    pattern per column at every soil level.

The pattern is the column route's (woof.hex.spp.HexSppPatterns, the same
law, seeds and WRF parameter row): hex's spherical-harmonic AR(1) process at
the cell centres, scaled by WRF's ``stddev`` and clipped at
``stddev * cutoff_sigma``, constant in height, zero in a limited-area mesh's
boundary zone, with the member and seed of the run's ``--stochastic``.  It is
drawn at each physics step's start time, before the surface layer, so the
surface layer and the PBL read the same values, as in WRF.  It is not WRF's
FFT pattern on an (i, j) grid; a Voronoi mesh has none.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

GROUP = "spp"
#: option -> default
OPTIONS: dict[str, bool] = {
    "config_spp_pbl": False,
    "config_spp_conv": False,
    "config_spp_lsm": False,
}
#: WRF's own &stoch keys, refused in &physics with the route's spelling named.
WRF_KEYS = ("spp_pbl", "spp_conv", "spp_lsm")
UNPORTED = {
    "config_spp_conv": "MPAS v8.4.2's convection schemes (its Grell-Freitas, Kain-Fritsch, Tiedtke, New "
                       "Tiedtke) carry no SPP consumer; WRF's spp_conv perturbs WRF's Grell-Freitas, which runs "
                       "on the WOOF column route (--physics-suite arwen_mpas_column --physics spp_conv=1)",
    "config_spp_lsm": "MPAS v8.4.2's land surface schemes (Noah, Noah-MP) carry no SPP consumer; WRF's "
                      "spp_lsm perturbs RUC, which runs on the WOOF column route (--physics spp_lsm=1 with "
                      "sf_surface_physics=3) and on the RRFS fork route in correct mode",
}
#: WRF V3.9.1's RUC hydraulic operator (woof.core.ruc_spp.OPERATOR_ID), the RRFS route's config_spp_lsm.
RUC_SPP_OPERATOR = "wrf-v3.9.1-ruc-hydraulic-spp-v1"


@dataclass(frozen=True)
class SppOptions:
    schemes: tuple[str, ...] = ("pbl",)


def _logical(name, value):
    if isinstance(value, str) and value.strip().strip(".").casefold() in ("true", "t", "false", "f"):
        value = value.strip().strip(".").casefold() in ("true", "t")
    if not isinstance(value, bool):
        raise ValueError(f"&{GROUP} {name} is logical (.true./.false.), not {value!r}")
    return value


def refuse_wrf_keys(groups: Mapping[str, Mapping[str, Any]]) -> None:
    """WRF's ``spp_*`` names in ``&physics``: refused with this route's spelling."""
    for key in groups.get("physics", {}):
        if str(key).casefold() in WRF_KEYS:
            raise ValueError(
                f"{key} is WRF's &stoch switch; on the MPAS suite route SPP is WOOF's &{GROUP} group "
                f"(--physics config_{str(key).casefold()}=true; config_spp_pbl perturbs MYNN only)")


def resolve(groups: Mapping[str, Mapping[str, Any]]) -> SppOptions | None:
    """``&spp`` (None when absent or every switch is off)."""
    refuse_wrf_keys(groups)
    supplied = {str(k).casefold(): v for k, v in groups.get(GROUP, {}).items()}
    unknown = sorted(set(supplied) - set(OPTIONS))
    if unknown:
        raise ValueError(f"&{GROUP} has no option {unknown[0]!r}; its options are " + ", ".join(OPTIONS))
    values = {name: _logical(name, supplied.get(name, default)) for name, default in OPTIONS.items()}
    for name, reason in UNPORTED.items():
        if values[name]:
            raise ValueError(f"&{GROUP} {name}: {reason}")
    if not values["config_spp_pbl"]:
        return None
    return SppOptions(("pbl",))


def check(config: Any) -> None:
    """Refuse ``config_spp_pbl`` where MYNN does not run on its GPU port (WRF: spp_pbl needs bl_pbl_physics = 5)."""
    from .driver_v842 import Backend
    if config.selectors.get("pbl") != "bl_mynn":
        raise ValueError("config_spp_pbl perturbs MYNN (WRF bl_pbl_physics = 5, the scheme WRF's spp_pbl needs): "
                         "it needs config_pbl_scheme = 'bl_mynn'")
    if config.backends.get("pbl") != Backend.HEX_CUDA:
        raise ValueError("config_spp_pbl runs inside the PBL slot's GPU port; put the pbl slot on hex-cuda")
    if (config.selectors.get("surface_layer") == "sf_mynn"
            and config.backends.get("surface_layer") != Backend.HEX_CUDA):
        raise ValueError("config_spp_pbl also perturbs the MYNN surface layer, as WRF's surface driver does; put "
                         "the surface_layer slot on hex-cuda")


def resolve_rrfs(groups: Mapping[str, Mapping[str, Any]], mode: str) -> SppOptions | None:
    """``&spp`` on the RRFS fork route: ``config_spp_lsm`` only, correct mode only.

    RUC 8c9f1a8 copies ``pattern_spp_lsm`` into ``rstoch`` and never reads it; correct mode applies WRF V3.9.1's
    hydraulic operator (``RUC_SPP_OPERATOR``).  Exact mode is the pinned fork word for word, so it refuses."""
    if not groups.get(GROUP):
        return None
    supplied = {str(k).casefold(): v for k, v in groups[GROUP].items()}
    unknown = sorted(set(supplied) - set(OPTIONS))
    if unknown:
        raise ValueError(f"&{GROUP} has no option {unknown[0]!r}; its options are " + ", ".join(OPTIONS))
    values = {name: _logical(name, supplied.get(name, default)) for name, default in OPTIONS.items()}
    if values["config_spp_pbl"] or values["config_spp_conv"]:
        raise ValueError(f"&{GROUP} config_spp_pbl/config_spp_conv (WRF's spp_pbl on MYNN) are not available on the "
                         "RRFS fork route; config_spp_pbl is an MPAS-A v8.4.2 suite-route option")
    if not values["config_spp_lsm"]:
        return None
    if mode != "correct":
        raise ValueError(f"&{GROUP} config_spp_lsm is a correct-mode extension on the RRFS fork route: RUC 8c9f1a8 "
                         "copies the pattern and never reads it, and exact mode runs that fork word for word; use "
                         "--physics-mode correct")
    return SppOptions(("lsm",))


def check_rrfs(config: Any) -> None:
    """Refuse ``config_spp_lsm`` where RUC does not run on its GPU port (WRF: spp_lsm needs sf_surface_physics = 3)."""
    if config.selectors.get("land_surface") != "sf_ruc":
        raise ValueError("config_spp_lsm perturbs RUC's hydraulic conductivity (WRF sf_surface_physics = 3): it needs "
                         "config_lsm_scheme = 'sf_ruc'")
    if str(config.backends.get("land_surface")) != "hex-cuda":
        raise ValueError("config_spp_lsm runs inside the RUC land slot's GPU port; put the land_surface slot on "
                         "hex-cuda")


class MpasSpp:
    """One run's spp_pbl pattern at its owned cells (``nCellsSolve``)."""

    def __init__(self, options: SppOptions, mesh, *, n_solve: int, levels: int, stochastic=None):
        from woof.hex.spp import HexSppPatterns
        from woof.hex.stochastic import StochasticConfig
        self.options = options
        self.n_solve = int(n_solve)
        a = mesh.arrays
        lat = np.asarray(a["latCell"], dtype=np.float64).reshape(-1)[:self.n_solve]
        lon = np.asarray(a["lonCell"], dtype=np.float64).reshape(-1)[:self.n_solve]
        active = np.ones(self.n_solve, dtype=bool)
        if "bdyMaskCell" in a:
            mask = np.asarray(a["bdyMaskCell"]).reshape(-1)[:self.n_solve]
            active[:mask.size] &= mask == 0
        radius = getattr(mesh, "attrs", {}).get("sphere_radius")
        config = StochasticConfig.parse(stochastic)
        shapes = {"pbl": (int(levels), 1, self.n_solve), "lsm": (1, 1, self.n_solve)}
        self.source = HexSppPatterns(options.schemes, latitude_rad=lat, longitude_rad=lon,
                                     shapes={name: shapes[name] for name in options.schemes}, active=active,
                                     member=config.member, seed=config.seed,
                                     radius=None if radius is None else float(radius))

    def receipt(self) -> dict:
        consumers = {"pbl": ["bl_mynn (rstoch_col)", "sf_mynn (rstoch1d)"],
                     "lsm": [f"sf_ruc (hydro, {RUC_SPP_OPERATOR})"]}
        return dict(self.source.receipt, route="mpas_suite",
                    consumers=[c for name in self.options.schemes for c in consumers[name]])

    def cells(self, time_seconds: float, columns: int, scheme: str = "pbl"):
        """The (columns,) float32 pattern at ``time_seconds``; cells beyond nCellsSolve read zero."""
        import cupy as cp
        value = self.source.advance(time_seconds)[scheme]
        columns = int(columns)
        if columns == self.n_solve:
            return value
        out = cp.zeros(columns, dtype=cp.float32)
        out[:min(columns, self.n_solve)] = value[:columns]
        return out

    def column_grid(self, time_seconds: float, columns: int, levels: int):
        """(columns, levels) Fortran-ordered, the MYNN driver's ``pattern_spp`` operand."""
        import cupy as cp
        value = self.cells(time_seconds, columns)
        out = cp.empty((int(columns), int(levels)), dtype=cp.float32, order="F")
        out[...] = value[:, None]
        return out

    def lsm_cells(self, time_seconds: float, cells: slice):
        """The lsm pattern at ``cells``, one value per column (RUC reads it at every soil level)."""
        return self.cells(time_seconds, max(self.n_solve, cells.stop), "lsm")[cells]

    def restart_state(self):
        return self.source.snapshot()

    def restore_restart_state(self, payload):
        self.source.restore(payload)


def provider_of(session):
    return getattr(session, "spp", None)
