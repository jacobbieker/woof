"""The hex atmosphere as an E3SM-style coupler component, with MPAS-Ocean (``--ocean-mode mpas-ocean``, X1), opt-in.

The hex atmosphere on the MPAS physics route and the MPAS v8.4.2 ocean under
E3SM v3.2.0's coupler (:class:`.hybrid_ocean.HybridOcean`) run on the SAME
mesh, coupled through the coupling spine (:func:`.run_e3sm.couple_step`,
:class:`.interval_e3sm.CouplerInterval`, RASM_OPTION1's phases) with flux
path B (``flux_path="atmosphere"``): the atmosphere's own surface-layer
fluxes (sfclay/MYNN over water, at the ocean's SST) are the coupler's
``xao``, so ``seq_flux_atmocn`` (and ``seq_flux_ocnalb``) do not run and the
hex physics route is unchanged.

- Each physics step (the MPAS driver's OML slot: after the surface layer,
  before the land surface, once per ``dt_pbl``) the atmosphere accumulates
  its surface export on device in one fixed order (:data:`EXPORT_ORDER`:
  wind stress, sensible, latent and evaporation, longwave and shortwave,
  rain, the states, surface pressure last), each field times the step
  (:func:`woof.hex.mpasphys.ocean_coupled_v842.extract_mpas_step_fluxes`,
  ``e3sm=True``).
- At the window's end the means (the sums over the window's length) fill
  ``a2x`` and ``xao`` on the ocean's cells (:class:`CopyMapper`), with
  E3SM's signs (positive down, into the ocean): ``Faox_sen = -hfx``,
  ``Faox_lat = -lh``, ``Faox_evap = -qfx``, ``Faox_lwup = -(emiss sigma
  Tsk^4 + (1 - emiss) glw)``, ``Faxa_lwdn = glw``, the absorbed shortwave
  (``gsw``) in ``Faxa_swvdr`` with the ocean's albedos 0 (so the merge's
  ``Foxx_swnet`` is ``gsw``, word for word), the stress along the lowest
  wind, ``Sa_pslv = Sa_pbot = psfc``.
- One coupler step is one coupling window (``Alarms(ocean=1, seaice=1)``):
  ``atmocn_setup``, ``ocn_setup_send`` and the ocean's whole window
  (:meth:`.hybrid_ocean.HybridOcean.run_window`), the sea ice (none: a zero
  ``i2x``, ``Si_ifrac = 0``), ``update_fractions``, the ocean's export. With
  ``afrac = ofrac = 1`` and ``ifrac = 0`` every merge is a copy, so what the
  atmosphere exports is what the ocean imports, word for word.
- The ocean's ``So_t`` comes back as the atmosphere's ``sst`` and
  ``skintemp`` on its water cells (``xland == 2``) for the next window.

Refused by name: sea ice (any ``xice > 0`` on a coupled cell, the ocean's
frazil, ``--coupled-ocean-sea-ice``) without the coupled sea ice (X3, ``--mpas-ocean-sea-ice mpas-seaice``,
which takes the ocean's frazil when a namelist turns it on), a physics step
that does not divide the window, several ranks, a moving-mesh restart. The ocean on a sphere at real(8) runs without the glibc opt-in in corrected
mode (the default): its mesh fit, the reconstruction and the bulk wind stress
take the correctly rounded sin/cos and the platform's asin, within rounding of
glibc's words, not word-exact. Exact mode (``config_physics_mode = 'exact'``)
needs ``WOOF_GLIBC239_LIBM64=1`` for the word-exact words and is refused by
name without it. This path runs no ``seq_flux_atmocn`` (so no glibc atan).
Nothing on a default path imports this module.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from woof.hex.errors import ConfigurationRefusal

#: the door's ``--ocean-mode`` value and the environment it hands the route
MODE = "mpas-ocean"
ENV = "WOOF_HEX_MPAS_OCEAN"
#: ``options['sea_ice']``'s value for the coupled sea ice (:mod:`.seaice_coupled`, X3-a)
SEA_ICE = "mpas-seaice"
#: the run options the door writes (``ENV``'s JSON object)
OPTION_KEYS = ("init", "namelist", "coupling_seconds", "physics_mode", "books", "sea_ice", "sea_ice_dt",
               "sea_ice_obs")
DEFAULT_WINDOW_S = 1800.0

#: E3SM v3.2.0's G-case field lists (seq_flds_mod), the interval's; ``o2x`` the ocean's own export
#: (:data:`woof.hex.coupled.hybrid_ocean`'s O2X, as ``ocn_export_mct`` fills it)
LISTS = {k: tuple(v.split()) for k, v in {
    "dom": "lat lon hgt area aream mask frac",
    "a2x": "Sa_z Sa_topo Sa_u Sa_v Sa_tbot Sa_ptem Sa_shum Sa_pbot Sa_dens Sa_uovern Sa_pslv Faxa_rainc Faxa_rainl "
           "Faxa_snowc Faxa_snowl Faxa_lwdn Faxa_swndr Faxa_swvdr Faxa_swndf Faxa_swvdf Faxa_swnet Faxa_bcphidry "
           "Faxa_bcphodry Faxa_bcphiwet Faxa_ocphidry Faxa_ocphodry Faxa_ocphiwet Faxa_dstwet1 Faxa_dstwet2 "
           "Faxa_dstwet3 Faxa_dstwet4 Faxa_dstdry1 Faxa_dstdry2 Faxa_dstdry3 Faxa_dstdry4 Sa_wsresp Sa_tau_est "
           "Sa_ugust",
    "o2x": "So_u So_t Faoo_h2otemp So_s So_v So_ssh So_dhdx So_dhdy Fioo_q Fioo_frazil So_blt So_bls So_htv So_stv "
           "So_rhoeff",
    "i2x": "Si_avsdr Si_anidr Si_avsdf Si_anidf Si_tref Si_qref Si_t Si_snowh Si_u10 Si_u10withgusts Si_ifrac "
           "Si_bpress Si_ithick Faii_swnet Fioi_swpen Faii_taux Fioi_taux Faii_tauy Fioi_tauy Faii_lat Faii_sen "
           "Faii_lwup Faii_evap Fioi_melth Fioi_meltw PFioi_bergh PFioi_bergw Fioi_salt Fioi_bcphi Fioi_bcpho "
           "Fioi_flxdst",
    "xao": "So_avsdr So_anidr So_avsdf So_anidf So_tref So_qref So_ssq So_re So_u10 So_u10withgusts So_duu10n "
           "So_ustar So_fswpen Faox_taux Faox_tauy Faox_lat Faox_sen Faox_lwup Faox_evap Faox_swdn Faox_swup "
           "So_tbulk_diurn So_tskin_diurn So_tskin_day_diurn So_tskin_night_diurn So_cskin_diurn "
           "So_cskin_night_diurn So_tod_diurn So_qbot_diurn So_fswpen_diurn So_ustar_diurn So_cdbot_diurn "
           "So_dwarm_diurn So_twarm_diurn So_dcool_diurn So_tcool_diurn So_warmmax_diurn So_windmax_diurn "
           "So_qsun_diurn So_ninc_diurn So_warm_diurn So_salt_diurn So_speed_diurn So_regime_diurn "
           "So_qsolavg_diurn So_windavg_diurn So_warmmaxinc_diurn So_windmaxinc_diurn So_qsolinc_diurn "
           "So_windinc_diurn",
    "fractions_o": "afrac ifrac ofrac ifrad ofrad",
    "fractions_i": "afrac ifrac ofrac",
    "fractions_a": "afrac ifrac ofrac lfrac lfrin",
    "r2x_o": "Forr_rofl Forr_rofi Firr_rofi Flrr_flood Flrr_volr Flrr_volrmch Flrr_supply Flrr_deficit",
    "w2x_o": "",
    "g2x_o": "Sg_icemask Sg_icemask_coupled_fluxes Sg_ice_covered Sg_topo Sg_blit Sg_blis Sg_lithop "
             "Sg_icemask_grounded Sg_icemask_floating Sg_tbot Sg_dztbot Fogg_rofl Fogg_rofi Figg_rofi Flgg_hflx "
             "Fogx_qicelo Fogx_qiceho",
    "r2x_i": "Forr_rofl Forr_rofi Firr_rofi Flrr_flood Flrr_volr Flrr_volrmch Flrr_supply Flrr_deficit",
    "g2x_i": "Sg_icemask Sg_icemask_coupled_fluxes Sg_ice_covered Sg_topo Sg_blit Sg_blis Sg_lithop "
             "Sg_icemask_grounded Sg_icemask_floating Sg_tbot Sg_dztbot Fogg_rofl Fogg_rofi Figg_rofi Flgg_hflx "
             "Fogx_qicelo Fogx_qiceho",
    "w2x_i": "",
    "x2o": "Sa_pbot Sa_pslv So_duu10n Si_ifrac Si_bpress Sg_icemask Sg_blit Sg_blis Sg_lithop Sg_icemask_grounded "
           "Sg_icemask_floating Sg_tbot Sg_dztbot Faxa_rain Faxa_snow Faxa_prec Faxa_lwdn Foxx_swnet Faxa_bcphidry "
           "Faxa_bcphodry Faxa_bcphiwet Faxa_ocphidry Faxa_ocphodry Faxa_ocphiwet Faxa_dstwet1 Faxa_dstwet2 "
           "Faxa_dstwet3 Faxa_dstwet4 Faxa_dstdry1 Faxa_dstdry2 Faxa_dstdry3 Faxa_dstdry4 Foxx_taux Foxx_tauy "
           "Foxx_lat Foxx_sen Foxx_lwup Foxx_evap Fioi_melth Fioi_meltw PFioi_bergh PFioi_bergw Fioi_salt "
           "Fioi_bcphi Fioi_bcpho Fioi_flxdst Foxx_rofl Foxx_rofi Fogx_qicelo Fogx_qiceho",
    "x2i": "Sa_z So_s Faxa_lwdn So_t Sa_u So_u Sa_v So_v Fioo_q Faxa_bcphidry Faxa_bcphodry Faxa_bcphiwet "
           "Faxa_ocphidry Faxa_ocphodry Faxa_ocphiwet Faxa_dstdry1 Sa_tbot Sa_ptem So_dhdx Sa_shum So_dhdy Sa_dens "
           "Faxa_rain Fioo_frazil Faxa_snow Faxa_swndr Faxa_swvdr Faxa_swndf Faxa_swvdf Faxa_dstdry2 Faxa_dstdry3 "
           "Faxa_dstdry4 Faxa_dstwet1 Faxa_dstwet2 Faxa_dstwet3 Faxa_dstwet4 Fixx_rofi",
}.items()}

#: the atmosphere's step accumulation, in this order every step (the extract's E3SM parts)
EXPORT_ORDER = ("Faox_taux", "Faox_tauy", "Faox_sen", "Faox_lat", "Faox_evap", "Faox_lwup", "Faxa_lwdn",
                "Faxa_swnet", "Faxa_rainc", "Faxa_rainl", "Sa_u", "Sa_v", "Sa_tbot", "Sa_dens", "Sa_pslv",
                "Faxa_snowc", "Faxa_snowl")
#: where each mean goes: (vector, field) pairs
EXPORT_TARGETS = {
    "Faox_taux": (("xao", "Faox_taux"),), "Faox_tauy": (("xao", "Faox_tauy"),),
    "Faox_sen": (("xao", "Faox_sen"),), "Faox_lat": (("xao", "Faox_lat"),), "Faox_evap": (("xao", "Faox_evap"),),
    "Faox_lwup": (("xao", "Faox_lwup"),), "Faxa_lwdn": (("a2x", "Faxa_lwdn"),),
    "Faxa_swnet": (("a2x", "Faxa_swvdr"), ("a2x", "Faxa_swnet")),
    "Faxa_rainc": (("a2x", "Faxa_rainc"),), "Faxa_rainl": (("a2x", "Faxa_rainl"),),
    "Sa_u": (("a2x", "Sa_u"),), "Sa_v": (("a2x", "Sa_v"),), "Sa_tbot": (("a2x", "Sa_tbot"),),
    "Sa_dens": (("a2x", "Sa_dens"),), "Sa_pslv": (("a2x", "Sa_pslv"), ("a2x", "Sa_pbot")),
    "Faxa_snowc": (("a2x", "Faxa_snowc"),), "Faxa_snowl": (("a2x", "Faxa_snowl"),),
}
#: x2o's fluxes and what the atmosphere exported for each (the exchange's word-for-word books)
X2O_FROM_EXPORT = {"Foxx_taux": "Faox_taux", "Foxx_tauy": "Faox_tauy", "Foxx_sen": "Faox_sen",
                   "Foxx_lat": "Faox_lat", "Foxx_evap": "Faox_evap", "Foxx_lwup": "Faox_lwup",
                   "Faxa_lwdn": "Faxa_lwdn", "Foxx_swnet": "Faxa_swnet", "Sa_pslv": "Sa_pslv"}

#: the ocean's coupled run options under this mode (the namelist may set others; these are what a coupled
#: MPAS-Ocean needs: the bulk forcing packages E3SM's ocean runs with, the absorbed shortwave's profile)
COUPLED_OCEAN_CONFIG = {
    "config_use_bulk_wind_stress": True, "config_use_bulk_thickness_flux": True,
    "config_use_activeTracers_surface_bulk_forcing": True, "config_sw_absorption_type": "jerlov",
    "config_calendar_type": "gregorian",
}
#: the ocean's step and barotropic step unless the namelist names them
DEFAULT_OCEAN_STEPS = {"config_dt": "00:10:00", "config_btr_dt": "00:01:00"}
#: with the ocean's frazil under the coupled sea ice, E3SM's namelist default where v8.4.2's Registry differs and
#: the namelist names none: the frazil's specific heat (namelist_defaults_mpaso.xml 3.996e3; the Registry's
#: 3985 would leave the ocean 3996/3985 of the latent heat it hands the sea ice, as heat the ocean's own
#: bulk forcing counts at 3.996e3)
COUPLED_FRAZIL_DEFAULTS = {"config_specific_heat_sea_water": 3.996e3}
#: E3SM's water and air numbers the books use (shr_const_mod; HybridOcean's 'e3sm' constants)
RHO_SW, CP_SW = 1026.0, 3.996e3


class MpasOceanRefusal(ConfigurationRefusal):
    """``--ocean-mode mpas-ocean`` was asked for in a configuration it does not run."""


def _refuse(knob: str, value, reason: str, declaration: str):
    raise MpasOceanRefusal(knob=knob, value=value, reason=f"--ocean-mode {MODE}: {reason}", declaration=declaration)


def _log(text: str) -> None:
    print(f"woof hex mpas-ocean: {text}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------- the mapper


class CopyMapper:
    """The atmosphere's cells to the ocean's and back, one to one (E3SM's ``copy`` mapping).

    ``ocean_cells[k]`` is the atmosphere's cell (0-based, in its file's order) under ocean cell ``k``; ``None``
    is the identity (an aquaplanet: the ocean on every cell). A culled ocean mesh's map (its new-to-old cell
    map) is :meth:`from_cell_map`. A copy moves each word unchanged, so a flux's area integral is the same on
    both sides when the two meshes' cell areas are the same (:meth:`check_areas`)."""

    kind = "copy"

    def __init__(self, n_atmosphere: int, ocean_cells=None):
        self.n_atmosphere = int(n_atmosphere)
        if ocean_cells is None:
            self.ocean_cells = None
            self.n_ocean = self.n_atmosphere
        else:
            cells = np.asarray(ocean_cells, dtype=np.int64).reshape(-1)
            if cells.size == 0 or cells.min() < 0 or cells.max() >= self.n_atmosphere:
                raise ValueError(f"ocean_cells must be atmosphere cells in [0, {self.n_atmosphere})")
            if np.unique(cells).size != cells.size:
                raise ValueError("ocean_cells repeats an atmosphere cell: a copy maps each cell once")
            self.ocean_cells = cells
            self.n_ocean = int(cells.size)
        self._device_cells = None

    @classmethod
    def from_cell_map(cls, n_atmosphere: int, new_to_old) -> "CopyMapper":
        """From a culler's ``new_to_old`` cell map (ocean cell -> atmosphere cell, 0-based)."""
        return cls(n_atmosphere, new_to_old)

    @property
    def identity(self) -> bool:
        return self.ocean_cells is None

    def _cells(self):
        import cupy as cp
        if self._device_cells is None:
            self._device_cells = cp.asarray(self.ocean_cells)
        return self._device_cells

    def owned(self, xp):
        """The atmosphere's coupled cells (bool, ``n_atmosphere``)."""
        if self.identity:
            return xp.ones(self.n_atmosphere, dtype=bool)
        mask = np.zeros(self.n_atmosphere, dtype=bool)
        mask[self.ocean_cells] = True
        return xp.asarray(mask)

    def to_ocean(self, x):
        """An atmosphere field (leading axis ``n_atmosphere``) on the ocean's cells."""
        return x[: self.n_atmosphere] if self.identity else x[self._cells()]

    def to_atmosphere(self, x_ocean, out, where=None) -> None:
        """Write an ocean field into ``out`` (atmosphere cells) on the coupled cells (``where``: an ocean mask)."""
        import cupy as cp
        dst = out[: self.n_atmosphere]
        if self.identity:
            dst[...] = x_ocean.astype(dst.dtype) if where is None else cp.where(where, x_ocean, dst).astype(dst.dtype)
            return
        cells = self._cells()
        cur = dst[cells]
        dst[cells] = (x_ocean if where is None else cp.where(where, x_ocean, cur)).astype(dst.dtype)

    def check_areas(self, atmosphere_area, ocean_area, *, rtol: float = 1.0e-6) -> float:
        """That the two meshes' cells are one mesh's: the ocean's areas over the atmosphere's are one number on
        every cell (the atmosphere may hold its areas on the unit sphere and at real(4); the ocean's, in m2 at
        real(8), are the ones the books integrate over). Returns the largest relative spread of that ratio;
        refused past ``rtol``."""
        a = np.asarray(atmosphere_area, dtype=np.float64)[: self.n_atmosphere]
        a = a if self.identity else a[self.ocean_cells]
        o = np.asarray(ocean_area, dtype=np.float64)[: self.n_ocean]
        if a.shape != o.shape:
            _refuse("mapper", f"{a.size} atmosphere cells, {o.size} ocean cells", "the copy mapper maps cell to cell",
                    "an ocean mesh culled from the atmosphere's (its cell map), or the atmosphere's own mesh")
        if not a.size:
            return 0.0
        if not (np.all(a > 0) and np.all(o > 0)):
            _refuse("mapper", "a cell area <= 0", "a copy maps cells of positive area", "the meshes' own areas")
        ratio = o / a
        scale = float(np.median(ratio))
        worst = float(np.max(np.abs(ratio / scale - 1.0)))
        if not worst <= rtol:
            _refuse("mapper", f"cell areas differ by {worst:.3e} (relative, after one scale {scale:.6e})",
                    "a copy conserves only between cells of one area", "the same mesh for both components")
        return worst

    def describe(self) -> dict:
        return {"kind": self.kind, "identity": self.identity, "n_atmosphere": self.n_atmosphere,
                "n_ocean": self.n_ocean}


#: the ocean init's cell map (:func:`woof.hex.mpas_ocean.global_init_v842.build_coupled_ocean` writes it): per
#: ocean cell, the atmosphere cell (0-based) it is culled from, and the atmosphere mesh's cell count
CELL_MAP_VARIABLE = "woofAtmosphereCell"
CELL_MAP_ATTRIBUTE = "woof_atmosphere_n_cells"


def mapper_from_init(ocean_init, n_atmosphere: int) -> CopyMapper:
    """The copy mapper an ocean init carries (:data:`CELL_MAP_VARIABLE`), or the identity when it carries
    none (an ocean on the atmosphere's whole mesh, e.g. an aquaplanet)."""
    from woof.hex.mpas_ocean import stream_io_v842
    variables, attributes, _ = stream_io_v842.read_mesh_file(ocean_init, (CELL_MAP_VARIABLE,))
    if CELL_MAP_VARIABLE not in variables:
        return CopyMapper(n_atmosphere)
    n_file = int(attributes.get(CELL_MAP_ATTRIBUTE, -1))
    if n_file != int(n_atmosphere):
        _refuse("--mpas-ocean-init", str(ocean_init), f"its cell map is from a mesh of {n_file} cells, the "
                f"atmosphere has {n_atmosphere}", "an ocean init culled from this atmosphere's mesh")
    return CopyMapper.from_cell_map(n_atmosphere, np.asarray(variables[CELL_MAP_VARIABLE]).reshape(-1))


# ---------------------------------------------------------------------------------------------- the ocean


def ocean_config(*, namelist=None, physics_mode: str | None = None, start_time: str | None = None,
                 sea_ice: bool = False) -> dict:
    """The coupled ocean's v8.4.2 configuration: the Registry defaults, :data:`DEFAULT_OCEAN_STEPS`,
    ``namelist``'s settings, then :data:`COUPLED_OCEAN_CONFIG` (a namelist naming another value for one of
    those is refused), the run's physics mode (``config_physics_mode``) and its start. The ocean's frazil
    (``config_use_frazil_ice_formation``) is refused unless ``sea_ice`` (the coupled sea ice takes it); with it,
    :data:`COUPLED_FRAZIL_DEFAULTS` where the namelist names none."""
    from woof import quirk_corrections as qc
    from woof.hex.mpas_ocean import stream_io_v842
    if namelist is None:
        config = {**stream_io_v842.default_config(), **DEFAULT_OCEAN_STEPS}
    else:
        config = stream_io_v842.read_namelist(namelist)
        defaults = stream_io_v842.default_config()
        for key, value in DEFAULT_OCEAN_STEPS.items():
            if config[key] == defaults[key]:
                config[key] = value
    named = _named_keys(namelist)
    for key, value in COUPLED_OCEAN_CONFIG.items():
        # a namelist that names one of these (the Registry default included) for another value is refused
        # by name; one that leaves it unnamed gets the coupled value
        if key in named and key != "config_calendar_type" and config.get(key) != value:
            _refuse(key, config.get(key), "the coupled ocean runs E3SM's bulk forcing (the namelist names another "
                    "value; the Registry default is overwritten by the coupled one, so it is refused too)",
                    f"{key} = {value!r}, or drop it from the namelist")
        config[key] = value
    if config.get("config_use_frazil_ice_formation"):
        if not sea_ice:
            _refuse("config_use_frazil_ice_formation", True, "frazil makes sea ice, and this mode has none (X3 "
                    "couples MPAS-Seaice)", f"config_use_frazil_ice_formation = .false., or --mpas-ocean-sea-ice "
                    f"{SEA_ICE}")
        for key, value in COUPLED_FRAZIL_DEFAULTS.items():
            if key not in named:
                config[key] = value
        _check_frazil_constants(config)
    if physics_mode is not None:
        config[qc.MODE_KEY] = str(physics_mode)
    if start_time is not None:
        config["config_start_time"] = str(start_time)
    return config


def _check_frazil_constants(config) -> None:
    """Refuse a frazil specific heat other than the books' (:data:`COUPLED_FRAZIL_DEFAULTS`): the ocean's frazil
    turns its latent heat into a temperature tendency at ``config_specific_heat_sea_water``, and the books (and
    the bulk forcing) count the ocean's heat at E3SM's 3.996e3, so another value would leave the frazil's heat
    unclosed by cp/3.996e3 - 1."""
    for key, value in COUPLED_FRAZIL_DEFAULTS.items():
        if float(config.get(key, value)) != float(value):
            _refuse(key, config.get(key), f"the coupled books count the ocean's heat at {value!r} J/(kg K), and the "
                    "ocean's frazil would hand the sea ice heat at another specific heat", f"{key} = {value!r}, or "
                    "drop it from the namelist")


def _named_keys(namelist) -> set:
    """The option names (as :func:`.stream_io_v842.read_namelist` spells them) a namelist file sets."""
    if namelist is None:
        return set()
    from woof.fortran_namelist import parse_namelist
    from woof.hex.mpas_ocean import stream_io_v842
    spelled = {o["name"].lower(): o["name"] for o in stream_io_v842.registry()["options"]}
    return {spelled.get(name, name) for table in parse_namelist(namelist).values() for name in table}


#: the forcing pool's fields E3SM's import and export look up and v8.4.2's forward mode lacks: the index
#: dimensions (the coupled means' columns) and the arrays (absent: None, the import passes them by)
_INDEX_DIMS = {"index_avgSalinitySurfaceValue": 2, "index_avgSurfaceVelocityZonal": 1,
               "index_avgSurfaceVelocityMeridional": 2, "index_landIceInterfaceTemperature": 1,
               "index_landIceInterfaceSalinity": 2}
_BL_DIMS = {"index_landIceBoundaryLayerTemperature": 1, "index_landIceBoundaryLayerSalinity": 2,
            "index_landIceHeatTransferVelocity": 1, "index_landIceSaltTransferVelocity": 2}
_ABSENT = ("seaIceEnergy icebergHeatFlux icebergFreshWaterFlux removedRiverRunoffFlux removedIceRunoffFlux "
           "significantWaveHeight peakWaveFrequency peakWaveDirection z0wav ustarwav charnockSeaState "
           "waveSupportedZonalWindStress waveSupportedMeridionalWindStress waveToOceanZonalWindStress "
           "waveToOceanMeridionalWindStress waveNetOceanZonalWindStress waveNetOceanMeridionalWindStress "
           "windSpeed10m stokesDriftZonalWavenumber stokesDriftMeridionalWavenumber landIceFreshwaterFlux "
           "landIceHeatFlux landIceInterfaceTracers").split()


def _coupled_host_pools(host: dict, *, frazil: bool = False) -> None:
    """Add what E3SM's coupling reads to a v8.4.2 forward start's host pools (in place); with the ocean's frazil
    (``frazil``), its export's ``seaIceEnergy`` (the frazil package's, which v8.4.2's forward mode never
    writes)."""
    nc = int(host["mesh"]["nCells"])
    f, d = host.setdefault("forcing", {}), host.setdefault("diagnostics", {})
    for name, value in _INDEX_DIMS.items():
        f.setdefault(name, value)
    for name, value in _BL_DIMS.items():
        d.setdefault(name, value)
    for name in ("iceFraction", "avgTotalFreshWaterTemperatureFlux") + (("seaIceEnergy",) if frazil else ()):
        if f.get(name) is None:
            f[name] = np.zeros(nc + 1)
    for name in _ABSENT:
        f.setdefault(name, None)


def _check_start(ocean_start, atmosphere_start, what: str) -> None:
    """Refuse an ocean whose start is not the atmosphere run's (both 'YYYY-MM-DD_hh:mm:ss', 'T' allowed)."""
    a, o = (str(t).strip().replace("T", "_") for t in (atmosphere_start, ocean_start))
    if a != o:
        _refuse("config_start_time", o, f"{what} is {o} and the atmosphere run starts at {a}; the coupled ocean "
                "starts with the atmosphere", f"an ocean init and namelist config_start_time = {a!r}")


def build_ocean(ocean_init, *, window_s: float, namelist=None, physics_mode: str | None = None,
                start_time: str | None = None, atmosphere_start_time: str | None = None, sea_ice: bool = False,
                carried=None):
    """The coupled ocean (:class:`.hybrid_ocean.HybridOcean`, real(8)) from the ``ocean_init`` file.
    ``atmosphere_start_time`` (the atmosphere run's, 'YYYY-MM-DD_hh:mm:ss'): when given, the ocean's start (its
    init's ``simulationStartTime`` and the clock's ``config_start_time``) must be it, or the ocean is refused;
    a namelist that does not name ``config_start_time`` (or no namelist) takes it. ``sea_ice``: the coupled sea
    ice runs (the ocean's frazil is allowed, :func:`ocean_config`). ``carried``: a moving run's
    ``carried(host)`` (:func:`.ocean_moving.carrier`), writing the previous member's ocean into the init's host
    pools before they go to the device (None: the init's own state)."""
    from woof.hex.mpas_ocean import mesh_init_v842, stream_io_v842, vmix_v842

    from .hybrid_ocean import HybridOcean
    if start_time is None and atmosphere_start_time is not None and "config_start_time" not in _named_keys(namelist):
        # a namelist that does not name the ocean's start gets the atmosphere's (one that names another is refused)
        start_time = str(atmosphere_start_time).strip().replace("T", "_")
    config = ocean_config(namelist=namelist, physics_mode=physics_mode, start_time=start_time, sea_ice=sea_ice)
    if atmosphere_start_time is not None:
        _check_start(config["config_start_time"], atmosphere_start_time, "the ocean's config_start_time")
    host, geometry = stream_io_v842.read_input(ocean_init, config=config, precision="r8")
    if atmosphere_start_time is not None:
        _check_start(host["diagnostics"]["simulationStartTime"], atmosphere_start_time,
                     "the ocean init's simulationStartTime")
    if not geometry.get("mesh:on_a_sphere"):
        _refuse("ocean_init", str(ocean_init), "the coupled ocean is on the atmosphere's sphere", "a spherical mesh")
    _coupled_host_pools(host, frazil=bool(config.get("config_use_frazil_ice_formation")))
    if carried is not None:
        from woof.hex.mpas_ocean import moving as mv
        mv.check_carried(config)
        carried(host)
    configs = {**config, **geometry, "diagnostics:simulationStartTime": host["diagnostics"]["simulationStartTime"],
               "package:thicknessFilterActive": False, vmix_v842.DEFAULT_REAL_8: True}
    pools = stream_io_v842.device_pools(host)
    mesh_init_v842.mesh_fields(mesh=pools["mesh"], vertical_mesh=pools["verticalMesh"], configs=configs)
    w = float(window_s)
    if w != int(w) or w <= 0:
        _refuse("--coupled-ocean-seconds", window_s, "the ocean's coupling interval is whole seconds",
                "--coupled-ocean-seconds a positive whole number")
    return HybridOcean(pools=pools, configs=configs, x2o_fields=LISTS["x2o"], o2x_fields=LISTS["o2x"],
                       ocn_cpl_dt=int(w))


def _move_summary(moves):
    from .ocean_moving import move_summary
    return move_summary(moves)


def _ice_snapshot(ice) -> dict:
    from .seaice_coupled import ice_snapshot
    return ice_snapshot(ice)


def ocean_snapshot(ocean) -> dict:
    """The coupled ocean's whole state, word for word, on the host (a restart's ocean)."""
    import cupy as cp
    pools = {}
    for pool, fields in ocean.pools.items():
        out = {}
        for name, value in fields.items():
            if value is None or isinstance(value, (str, int, float, np.integer, np.floating, bool)):
                out[name] = value
            elif isinstance(value, np.ndarray):
                out[name] = value.copy()
            elif isinstance(value, cp.ndarray):
                out[name] = cp.asnumpy(value)
        pools[pool] = out
    c = ocean.clock
    return {"pools": pools, "clock": (int(c.start), int(c.now), int(c.step), str(c.calendar)),
            "windows": int(ocean.windows), "o2x": cp.asnumpy(ocean._o2x_vector)}


def ocean_restore(ocean, saved: dict) -> None:
    """Put a :func:`ocean_snapshot` back, in place (every array keeps its identity)."""
    import cupy as cp
    for pool, fields in saved["pools"].items():
        live = ocean.pools[pool]
        for name, value in fields.items():
            cur = live.get(name)
            if isinstance(cur, cp.ndarray) and isinstance(value, np.ndarray):
                if cur.shape != value.shape or cur.dtype != value.dtype:
                    raise ValueError(f"ocean restart: {pool}/{name} is {value.shape} {value.dtype}, the run's "
                                     f"{cur.shape} {cur.dtype}")
                cur[...] = cp.asarray(value)
            elif isinstance(cur, np.ndarray) and isinstance(value, np.ndarray):
                cur[...] = value
            else:
                live[name] = value
    start, now, step, calendar = saved["clock"]
    if (int(ocean.clock.start), int(ocean.clock.step), str(ocean.clock.calendar)) != (start, step, calendar):
        raise ValueError("ocean restart: the clock's start, step or calendar differs from this run's")
    ocean.clock.now = int(now)
    ocean.windows = int(saved["windows"])
    ocean._o2x_vector[...] = cp.asarray(saved["o2x"])
    ocean._o2x = cp.array(ocean._o2x_vector, copy=True)


# ---------------------------------------------------------------------------------------------- the atmosphere


@dataclass
class StepInputs:
    """One physics step's atmosphere surface, the MPAS pools' vectors on the atmosphere's cells."""
    sfc: dict
    dp: dict
    u_bot: Any
    v_bot: Any
    psfc: Any
    #: the sea-ice mode's lowest level and open-water fluxes (:func:`.seaice_coupled.step_fields`), else None
    ice: Any = None

    @classmethod
    def from_pools(cls, pools, n: int, *, ice: bool = False) -> "StepInputs":
        import cupy as cp

        from woof.hex.mpasphys.ocean_coupled_v842 import _vector
        diag = pools["diag"]
        sfc = {k: _vector(pools, "sfc_input", k, n) for k in ("xland", "xice", "sst", "skintemp")}
        dp = {k: _vector(pools, "diag_physics", k, n) for k in ("hfx", "lh", "qfx", "gsw", "glw", "ust", "t2m")}
        for opt in ("sfc_emiss", "swdown", "raincv", "rainncv", "sr"):
            dp[opt] = _vector(pools, "diag_physics", opt, n, required=False)
        fields = None
        if ice:
            from .seaice_coupled import step_fields
            fields = step_fields(pools, n, sfc, dp, cp)
        return cls(sfc, dp, diag["uReconstructZonal"][0, :n], diag["uReconstructMeridional"][0, :n],
                   _vector(pools, "diag", "surface_pressure", n), fields)


class HexAtmosphere:
    """The atmosphere's side of the coupling: its window sums and its export, its import of the ocean's SST."""

    def __init__(self, mapper: CopyMapper, *, ice: bool = False):
        import cupy as cp
        from .seaice_coupled import ICE_EXPORT_ORDER
        self.mapper = mapper
        self.ice = bool(ice)
        self.owned = mapper.owned(cp)
        self.order = EXPORT_ORDER + (ICE_EXPORT_ORDER if self.ice else ())
        self.acc = {k: cp.zeros(mapper.n_atmosphere, dtype=np.float64) for k in self.order}
        self.acc_s = 0.0
        self.steps = 0
        self.last_export = None

    def accumulate(self, step: StepInputs, dt: float) -> None:
        """Add one physics step's surface export (each field times ``dt``), in :data:`EXPORT_ORDER`."""
        import cupy as cp

        from woof.hex.mpasphys.ocean_coupled_v842 import extract_mpas_step_fluxes
        inc = extract_mpas_step_fluxes(step.sfc, step.dp, step.u_bot, step.v_bot, step.psfc, float(dt), self.owned,
                                       cp, e3sm=True)["e3sm"]
        if self.ice:
            from .seaice_coupled import override_increments
            if step.ice is None:
                _refuse("sea ice", "step", "the sea-ice mode's step has no lowest-level state",
                        "StepInputs.from_pools(..., ice=True)")
            override_increments(inc, step.ice, step.sfc, step.dp, float(dt), cp)
        for name in self.order:
            self.acc[name] += inc[name]
        self.acc_s += float(dt)
        self.steps += 1

    def export(self, lists: dict, window_s: float):
        """The window's means as the interval's ``a2x`` and ``xao`` on the ocean's cells; the sums reset."""
        import cupy as cp

        from .interval_e3sm import AtmosphereFluxes
        n = self.mapper.n_ocean
        out = {"a2x": cp.zeros((n, len(lists["a2x"])), dtype=np.float64),
               "xao": cp.zeros((n, len(lists["xao"])), dtype=np.float64)}
        w = np.float64(window_s)
        for name in EXPORT_ORDER:
            mean = self.mapper.to_ocean(self.acc[name]) / w
            for vector, field in EXPORT_TARGETS[name]:
                out[vector][:, lists[vector].index(field)] = mean
        if self.ice:
            # the sea-ice mode's a2x and xao (:func:`.seaice_coupled.export`): the bands replace the absorbed
            # shortwave in Faxa_swvdr, the lowest level's temperature replaces t2m in Sa_tbot
            from .seaice_coupled import ICE_EXPORT_ORDER
            from .seaice_coupled import export as ice_export
            means = {k: self.mapper.to_ocean(self.acc[k]) / w for k in ICE_EXPORT_ORDER + ("Faxa_swnet",)}
            ice_export(out, lists, means)
        # the same means on the atmosphere's own cells, in x2o's names (the books' exchange check)
        mean = {name: self.acc[name] / w for name in EXPORT_ORDER}
        self.last_export = {x: mean[e] for x, e in X2O_FROM_EXPORT.items() if x != "Sa_pslv"}
        self.last_export["Faxa_rain"] = mean["Faxa_rainc"] + mean["Faxa_rainl"]
        self.last_export["Faxa_snow"] = mean["Faxa_snowc"] + mean["Faxa_snowl"]
        for a in self.acc.values():
            a[...] = 0.0
        self.acc_s = 0.0
        return AtmosphereFluxes(a2x=out["a2x"], xao=out["xao"])

    def import_o2x(self, o2x, lists: dict, sfc_input: dict) -> int:
        """The ocean's ``So_t`` (K) into ``sst`` and ``skintemp`` on the coupled water cells; returns how many
        coupled cells the atmosphere holds as land: none, a coupled ocean cell under land is refused."""
        sst = o2x[:, lists["o2x"].index("So_t")]
        xland = self.mapper.to_ocean(sfc_input["xland"])
        water = xland >= 1.5
        for key in ("sst", "skintemp"):
            self.mapper.to_atmosphere(sst, sfc_input[key], where=water)
        land = int(water.size - int(water.sum()))
        if land:
            _refuse("landmask", f"{land} coupled ocean cells under atmosphere land (xland != 2)",
                    "the coupled ocean must lie on the atmosphere's water: its sst could not be imported there",
                    "an ocean culled with the atmosphere's landmask (python -m woof.hex.mpas_ocean.global_init_v842)")
        return land

    def import_ice(self, fractions_a, lists: dict, sfc_input: dict) -> None:
        """The sea ice's fraction (``fractions_a``'s ``ifrac``, ``seq_frac_set``'s from ``Si_ifrac``) into the
        atmosphere's ``xice`` on the coupled cells (user decision D3(a)); the atmosphere's own sea ice takes
        it from the next step."""
        ifrac = fractions_a[:, lists["fractions_a"].index("ifrac")]
        self.mapper.to_atmosphere(ifrac, sfc_input["xice"])

    def sea_ice(self, sfc_input: dict) -> int:
        """How many coupled cells hold sea ice (``xice > 0``)."""
        return int((self.mapper.to_ocean(sfc_input["xice"]) > 0).sum())


# ---------------------------------------------------------------------------------------------- the coupled run


class _Spine:
    """The spine's components (:class:`.run_e3sm.Components`): the atmosphere's export, the ocean, no sea ice."""

    def __init__(self, run: "MpasOceanCoupled"):
        self.run = run

    def atmosphere(self, step: int):
        return self.run._pending

    def inputs(self, step: int):
        r2x_o = self.run._r2x_o
        return None if r2x_o is None else {"r2x_o": r2x_o}

    def ocean_start(self, step: int, x2o):
        self.run.x2o_sent = x2o
        return self.run.ocean.ocean_start(step, x2o)

    def ocean_finish(self, step: int):
        return self.run.ocean.ocean_finish(step)

    def seaice(self, step: int, x2i):
        ice = self.run.ice
        if ice is None:
            return self.run._i2x, x2i
        # ice_run_mct: the window's sea ice from the coupler's x2i (no shortwave forecast: every step's)
        self.run.x2i_sent = x2i
        self.run._i2x = ice.run_window(x2i, -1.0)
        return self.run._i2x, x2i


def _dom(ocean) -> "np.ndarray":
    m = ocean.pools["mesh"]
    import cupy as cp
    n = int(m["nCellsSolve"])
    r = float(ocean.configs.get("mesh:sphere_radius") or 1.0)
    lat = np.degrees(cp.asnumpy(m["latCell"][:n]).astype(np.float64))
    lon = np.degrees(cp.asnumpy(m["lonCell"][:n]).astype(np.float64))
    area = cp.asnumpy(m["areaCell"][:n]).astype(np.float64) / (r * r)
    ones, zeros = np.ones(n), np.zeros(n)
    return np.stack([lat, lon, zeros, area, area, ones, ones], axis=1)


def build_interval(ocean, ice=None):
    """The coupler's interval for the coupled ocean (flux path B; no land, all ocean). ``ice``: the coupled
    sea ice (:class:`.hybrid_seaice.HybridSeaIce`; None: none, every ice switch off). With one, E3SM's
    prognostic sea-ice switches, its first export as i2x and ``seq_frac_set`` from it, as ``cime_init``
    sets the fractions after the components' init, then the radiative fractions
    (:func:`.seaice_coupled.set_radiative_fractions`)."""
    import cupy as cp

    from . import flux_atmocn_e3sm, interval_e3sm, seq_frac_e3sm
    n = int(ocean.n_cells_solve)
    values = {k: np.zeros((n, len(v))) for k, v in LISTS.items() if k != "a2x"}
    values["dom"] = _dom(ocean)
    values["o2x"] = cp.asnumpy(ocean.initial_o2x())
    for key, row in (("fractions_o", (1.0, 0.0, 1.0, 0.0, 1.0)), ("fractions_i", (1.0, 0.0, 1.0)),
                     ("fractions_a", (1.0, 0.0, 1.0, 0.0, 0.0))):
        values[key][...] = np.asarray(row)
    on = ice is not None
    switches = interval_e3sm.Switches(ice_prognostic=on, ice_c2_ocn=on, ocn_c2_ice=on, atm_c2_ice=on)
    if on:
        values["i2x"] = cp.asnumpy(ice.initial_i2x())
    interval = interval_e3sm.CouplerInterval(LISTS, values, n=n, n_a=n, mapper_i2a=seq_frac_e3sm.Mapper("copy"),
                                             flux=flux_atmocn_e3sm.FluxOptions(), switches=switches,
                                             flux_path="atmosphere")
    if on:
        from .seaice_coupled import set_radiative_fractions
        interval.update_fractions()
        set_radiative_fractions(interval)
    return interval


class MpasOceanCoupled:
    """The coupled run in the MPAS physics OML slot (``--ocean-mode mpas-ocean``).

    ``options``: ``init`` (the ocean's start, an MPAS-Ocean input file on the atmosphere's mesh or a mesh
    culled from it), ``namelist`` (an MPAS-Ocean namelist or None), ``coupling_seconds`` (the window),
    ``physics_mode`` (the run's, handed to the ocean), ``books`` (a JSONL file for every window's books, or
    None). ``mapper``: a :class:`CopyMapper` (None: the identity on the atmosphere's cells). ``ocean``: a
    built :class:`.hybrid_ocean.HybridOcean` (None: :func:`build_ocean` from ``init`` at the first step)."""

    #: the moving route hands :meth:`restore_state` the move's overlap map (plan M2), not donors
    moves_with_weights = True

    def __init__(self, options: dict, *, mapper: CopyMapper | None = None, ocean=None, budgets: bool = True):
        self.options = {k: options.get(k) for k in OPTION_KEYS}
        self.window_s = float(options.get("coupling_seconds") or DEFAULT_WINDOW_S)
        self.mapper = mapper
        self.ocean = ocean
        self.budgets = bool(budgets)
        self.atm = None
        self.interval = None
        self._pending = None
        self._i2x = None
        self.x2o_sent = None
        self.windows = 0
        self.books: list[dict] = []
        self.land_cells = 0
        self.area_check = None
        self.ocean_seconds = 0.0
        self.setup_seconds = 0.0
        self._started = False
        self._pending_restore = None
        #: a moving run's carried previous member and the move's map (:meth:`restore_state`); every move's receipt
        self._pending_move = None
        self.moves: list[dict] = []
        self._final_logged = False
        self._tables = None
        #: the land runoff's map (:class:`.runoff_map.Router`; None: the ocean init carries none, nothing routed),
        #: the sources' accumulated runoff at the window's start, this window's r2x_o and its land-side runoff
        self.router = None
        self._runoff_prev = None
        self._r2x_o = None
        self._runoff_land = None
        #: the atmosphere run's start ('YYYY-MM-DD_hh:mm:ss'; ``register`` sets it), None: not checked
        self.atmosphere_start_time: str | None = None
        #: the coupled sea ice (X3-a, :mod:`.seaice_coupled`; ``options['sea_ice']``), its start's receipt,
        #: the last x2i it received; a ThicknessSource for its start (None: the atmosphere's icedepth)
        sea_ice = self.options.get("sea_ice")
        if sea_ice not in (None, False, "none", SEA_ICE):
            _refuse("sea_ice", sea_ice, "the coupled sea ice is MPAS-Seaice v8.4.2 or none", f"{SEA_ICE!r} or none")
        self.sea_ice_on = sea_ice == SEA_ICE
        if self.options.get("sea_ice_dt") is not None and not self.sea_ice_on:
            _refuse("sea_ice_dt", self.options["sea_ice_dt"], "the sea ice's step without the coupled sea ice",
                    f"sea_ice={SEA_ICE!r}")
        obs = self.options.get("sea_ice_obs")
        if obs is not None:
            from .seaice_coupled import NO_ANALYSIS, OBSERVED_CHOICES
            if obs not in OBSERVED_CHOICES:
                _refuse("sea_ice_obs", obs, "the observed sea-ice start is the default chain, an OSI SAF or NSIDC "
                        "analysis, or the prior start", " or ".join(OBSERVED_CHOICES))
            if obs not in NO_ANALYSIS and not self.sea_ice_on:
                _refuse("sea_ice_obs", obs, "an observed start for the coupled sea ice without the coupled sea ice",
                        f"sea_ice={SEA_ICE!r}")
        self.ice = None
        self.ice_receipt = None
        self.x2i_sent = None
        self.ice_thickness = None
        #: the observed start's receipt (``options['sea_ice_obs']``, unset: ``default`` in the corrected mode;
        #: None: the prior start, the atmosphere's xice)
        self.ice_observed = None
        #: the atmosphere's Noah sea-ice inputs from the ice's last export (:func:`.seaice_coupled.ice_surface`),
        #: None until the ice starts; whether the sea-ice slot takes them (:meth:`seaice_slot`)
        self.ice_surface = None
        self.seaice_slot_hooked = False
        #: step B's books: what the sea-ice slot applied of the ice's fluxes and what the ice sent, since the last
        #: window (:func:`.seaice_coupled.new_ice_to_atmosphere`); None: no books, or the slot is not hooked
        self._ice_to_atm = None

    # -- the MPAS slot

    def bind_execution(self, execution) -> None:
        comm = execution.wave_rank_comm() if hasattr(execution, "wave_rank_comm") else getattr(execution, "comm", None)
        if comm is not None and int(comm.Get_size()) > 1:
            _refuse("ranks", int(comm.Get_size()), "the coupled ocean runs on one rank", "one rank")

    def launch_slot(self, call) -> None:
        """One MPAS physics step in the OML slot."""
        pools = call.pools
        n = int(pools["mesh"]["nCellsSolve"])
        self.step(pools, float(call.dt), n=n)

    def seaice_slot(self, callback, descriptor):
        """The sea-ice slot's callback: with the coupled sea ice, MPAS's Noah sea ice takes the ice's thickness,
        snow and albedo on the coupled cells (:func:`.seaice_coupled.launch_seaice_slot`, user decision D3(a));
        without it the callback unchanged."""
        if not self.sea_ice_on:
            return callback
        if descriptor.get("module") != "seaice_v842":
            _refuse("seaice", descriptor.get("module"), "the coupled sea ice feeds MPAS v8.4.2's Noah sea-ice "
                    "driver", "the v8.4.2 sea-ice slot (seaice_v842)")
        self.seaice_slot_hooked = True

        def launch(call):
            if self.ice_surface is None:
                return callback(call)
            from .seaice_coupled import launch_seaice_slot
            return launch_seaice_slot(call, self.ice_surface, books=self._ice_to_atm)
        return launch

    def _update_ice_surface(self) -> None:
        if self.ice is None:
            return
        from .seaice_coupled import ice_surface
        ifrac = self.interval.vector("fractions_a")[:, LISTS["fractions_a"].index("ifrac")]
        self.ice_surface = ice_surface(self._i2x, LISTS, self.mapper, self.mapper.n_atmosphere, ifrac=ifrac)

    def step(self, pools, dt: float, *, n: int | None = None) -> None:
        """One physics step on the atmosphere's pools (``sfc_input``, ``diag_physics``, ``diag``, ``mesh``)."""
        n = int(pools["mesh"]["nCellsSolve"]) if n is None else int(n)
        if not self._started:
            self._start(pools, n)
        ratio = self.window_s / float(dt)
        if abs(ratio - round(ratio)) > 1e-9 or ratio < 1:
            _refuse("dt", float(dt), f"the physics step does not divide the coupling window {self.window_s:g} s",
                        "--coupled-ocean-seconds a whole multiple of the physics step")
        self.atm.accumulate(StepInputs.from_pools(pools, n, ice=self.sea_ice_on), dt)
        if self.atm.acc_s >= self.window_s - 1.0e-6:
            self._couple(pools, n)

    def _start(self, pools, n: int) -> None:
        import cupy as cp
        t0 = time.perf_counter()
        if self.mapper is None:
            self.mapper = (mapper_from_init(self.options["init"], n) if self.options.get("init")
                           else CopyMapper(n))
        if self.mapper.n_atmosphere != n:
            _refuse("mapper", self.mapper.n_atmosphere, f"the atmosphere has {n} cells", "a mapper on its cells")
        if self.ocean is None:
            if not self.options.get("init"):
                _refuse("--mpas-ocean-init", None, "the coupled ocean needs its start", "--mpas-ocean-init FILE")
            carried = move = None
            start = {"atmosphere_start_time": self.atmosphere_start_time}
            if self._pending_move is not None:
                carried, move = self._move_carrier(n)
            carried_run = move["saved"] if move is not None else self._pending_restore
            if carried_run is not None:
                # a moving segment's atmosphere starts at the move or the checkpoint (resume_namelist); the ocean
                # keeps the run's start, its clock the carried one (:meth:`_move_clock`, :func:`ocean_restore`)
                start = {"start_time": self._carried_start(carried_run)}
            self.ocean = build_ocean(self.options["init"], window_s=self.window_s,
                                     namelist=self.options.get("namelist"),
                                     physics_mode=self.options.get("physics_mode"), sea_ice=self.sea_ice_on,
                                     carried=carried, **start)
            if move is not None:
                self._move_clock(move)
        elif self._pending_move is not None:
            _refuse("restart", "moving mesh", "a move carries the ocean into this member's own init, and this run "
                    "was handed a built ocean", "the moving route's coupled ocean built from --mpas-ocean-init")
        if self.ocean.n_cells_solve != self.mapper.n_ocean:
            _refuse("--mpas-ocean-init", self.ocean.n_cells_solve,
                    f"the mapper maps {self.mapper.n_ocean} ocean cells", "an ocean start on the mapper's cells")
        if self.ocean.opts.frazil_ice_active and not self.sea_ice_on:
            _refuse("config_use_frazil_ice_formation", True, "frazil makes sea ice, and this mode has none "
                    "(X3 couples MPAS-Seaice)", f"config_use_frazil_ice_formation = .false., or --mpas-ocean-sea-ice "
                    f"{SEA_ICE}")
        if self.ocean.opts.frazil_ice_active:
            # a prebuilt ocean (``ocean=``) never went through ocean_config's frazil default
            _check_frazil_constants(self.ocean.configs)
        if int(self.ocean.opts.ocn_cpl_dt) != int(self.window_s):
            _refuse("ocn_cpl_dt", self.ocean.opts.ocn_cpl_dt, f"the window is {self.window_s:g} s",
                    "the ocean built for the run's window")
        atm_area = pools["mesh"].get("areaCell")
        if atm_area is None:
            _refuse("areaCell", None, "the atmosphere's mesh pool has no cell areas, so the copy mapper's "
                    "cell-to-cell match cannot be checked", "an atmosphere mesh with areaCell")
        self.area_check = self.mapper.check_areas(cp.asnumpy(atm_area[:n]),
                                                  cp.asnumpy(self.ocean.pools["mesh"]["areaCell"]))
        if self.sea_ice_on and self.ice is None:
            from .seaice_coupled import build_inputs, build_seaice
            inputs = build_inputs(pools, self.mapper, n, thickness=self.ice_thickness)
            from .seaice_coupled import NO_ANALYSIS, observed_choice
            obs = observed_choice(self.options.get("sea_ice_obs"), self.options.get("physics_mode"))
            if obs not in NO_ANALYSIS and self._pending_restore is None:
                # the default (user decision 2026-12-17) or a named analysis: its fraction where it covers a cell,
                # into the ice's start AND the atmosphere's xice there (D3(a): the atmosphere's ice is the coupled
                # ice's from the start); a default start no analysis covers keeps the prior start (logged)
                from .seaice_coupled import observed_inputs
                inputs, covered, self.ice_observed = observed_inputs(
                    inputs, self.ocean.pools["mesh"], str(self.ocean.configs["config_start_time"]), str(obs))
                import dataclasses
                xice = pools["sfc_input"]["xice"]
                # the ice starts from the fraction the atmosphere holds (its xice may be real(4))
                inputs = dataclasses.replace(inputs, fraction=np.asarray(inputs.fraction).astype(
                    np.dtype(xice.dtype)).astype(np.float64))
                self.mapper.to_atmosphere(cp.asarray(inputs.fraction), xice, where=cp.asarray(covered))
                seen = self.ice_observed
                if seen["cells_covered"]:  # a default start no analysis covers has logged its own note
                    _log(f"sea ice: {seen['analysis']} covers {seen['cells_covered']} of {seen['cells']} ocean cells; "
                         f"{seen['iced_cells_after']} iced at the start ({seen['iced_cells_before']} from the "
                         "atmosphere's xice)")
            dt_ice = self.options.get("sea_ice_dt")
            self.ice, self.ice_receipt = build_seaice(
                self.ocean, self.options["init"], inputs, window_s=self.window_s,
                physics_mode=self.options.get("physics_mode"),
                start_time=str(self.ocean.configs["config_start_time"]), lists=LISTS,
                dt=None if dt_ice is None else float(dt_ice))
            if self.ice_observed is not None:
                self.ice_receipt["observed_start"] = self.ice_observed
            if self.budgets:
                # the ice's own books: v8.4.2's conservation-check member, its output each window
                from woof.hex.mpas_seaice.conservation_check_v842 import ConservationCheck
                # with the ocean's frazil, WOOF's frazil rows where the member has none (BL99)
                self.ice.conservation = ConservationCheck(self.ice.configs,
                                                          woof_frazil=self.ocean.opts.frazil_ice_active)
        self.atm = HexAtmosphere(self.mapper, ice=self.sea_ice_on)
        self.interval = build_interval(self.ocean, self.ice)
        self._start_runoff(pools, n)
        self._i2x = (cp.zeros((self.mapper.n_ocean, len(LISTS["i2x"])), dtype=np.float64) if self.ice is None
                     else cp.array(self.ice.initial_i2x(), copy=True))
        self._started = True
        if self.budgets:
            from . import x1_budgets
            self.ocean.track_heat_terms(True)
            self._tables = x1_budgets.BudgetTables(LISTS)
            if self.ice is not None and self.seaice_slot_hooked:
                from .seaice_coupled import new_ice_to_atmosphere
                self._ice_to_atm = new_ice_to_atmosphere(self.mapper.n_atmosphere)
        if self._pending_restore is not None:
            # after the books' tables exist, so a restore before the start puts E3SM's budget tables back too
            saved, self._pending_restore = self._pending_restore, None
            self._apply_restore(saved)
        if self._pending_move is not None:
            (saved, weights), self._pending_move = self._pending_move, None
            self._apply_move_coupler(saved, weights, n)
        self._reset_books_file()
        self._update_ice_surface()
        self._check_ice(pools["sfc_input"])
        self.land_cells = self.atm.import_o2x(self.ocean._o2x, LISTS, pools["sfc_input"])
        self.setup_seconds += time.perf_counter() - t0
        if self.ice is not None and not self.seaice_slot_hooked:
            _log("the sea-ice slot is not on the GPU path here: the atmosphere keeps MPAS's own sea-ice thickness, "
                 "snow and albedo (it imports the ice fraction only)")
        _log(f"ocean {self.mapper.n_ocean} cells ({'identity' if self.mapper.identity else 'culled'} copy mapper), "
             f"window {self.window_s:g} s, {self.ocean.n_steps} ocean steps of {self.ocean.clock.step} s; "
             f"{self.land_cells} coupled cells under atmosphere land")

    def _start_runoff(self, pools, n: int) -> None:
        """The runoff map the ocean init carries (:mod:`.runoff_map`), its sources' runoff so far."""
        from . import runoff_map
        if self.router is None and self.options.get("init"):
            found = runoff_map.read(self.options["init"])
            if found is not None:
                if self.mapper.identity:
                    _refuse("--mpas-ocean-init", str(self.options["init"]), "it routes land runoff, but its ocean "
                            "covers the whole atmosphere mesh (no cell map)", "an init from global_init_v842")
                src, tgt, area = found
                self.router = runoff_map.Router(src, tgt, area, ocean_area=self.ocean.pools["mesh"]["areaCell"][
                    : self.ocean.n_cells_solve], n_atmosphere=n)
        if self.router is not None:
            self._runoff_prev = self.router.accumulated(pools["diag_physics"], n)

    def _route_runoff(self, pools, n: int) -> None:
        """This window's land runoff (the sources' rise since the last window, never negative) into r2x_o."""
        import cupy as cp
        if self.router is None:
            return
        now = self.router.accumulated(pools["diag_physics"], n)
        runoff = cp.maximum(now - self._runoff_prev, 0.0)
        self._runoff_prev = now
        if self._r2x_o is None:
            self._r2x_o = cp.zeros((self.mapper.n_ocean, len(LISTS["r2x_o"])), dtype=np.float64)
        self._r2x_o[:, LISTS["r2x_o"].index("Forr_rofl")] = self.router.route(runoff, self.window_s)
        self._runoff_land = runoff

    def _reset_books_file(self) -> None:
        """The books file holds this run's windows only: empty at a fresh start, the restored windows at a restart."""
        books = self.options.get("books")
        if not books:
            return
        with open(books, "w", encoding="utf-8") as fh:
            for book in self.books:
                fh.write(json.dumps(book, sort_keys=True) + "\n")

    def _check_ice(self, sfc_input) -> None:
        if self.sea_ice_on:
            return
        iced = self.atm.sea_ice(sfc_input)
        if iced:
            _refuse("sea ice", f"{iced} coupled cells with xice > 0", "this mode couples no sea ice (X3 couples "
                    "MPAS-Seaice)", "an ocean start without sea ice under the atmosphere")

    def _couple(self, pools, n: int) -> None:
        from . import run_e3sm, x1_budgets
        sfc_input = pools["sfc_input"]
        if abs(self.atm.acc_s - self.window_s) > 1.0e-6:
            _refuse("dt", self.atm.acc_s, f"the window summed {self.atm.acc_s:g} s for {self.window_s:g} s",
                    "a physics step dividing the window")
        self._check_ice(sfc_input)
        t0 = time.perf_counter()
        start = x1_budgets.window_state(self.ocean) if self.budgets else None
        self._pending = self.atm.export(LISTS, self.window_s)
        self._route_runoff(pools, n)
        # what this window's merge reads besides the atmosphere's export (the books' recomputed exchange)
        merge_in = (None if self.ice is None else
                    {"i2x": self.interval.vector("i2x").copy(), "fractions": self.interval.vector("fractions_o").copy(),
                     "fractions_a": self.interval.vector("fractions_a").copy()})
        run_e3sm.couple_step(self.windows, self.interval, _Spine(self),
                             alarms=run_e3sm.Alarms(ocean=1, seaice=1, startup=False))
        o2x = self.interval.vector("o2x")
        self.land_cells = self.atm.import_o2x(o2x, LISTS, sfc_input)
        if self.ice is not None:
            from .seaice_coupled import set_radiative_fractions
            set_radiative_fractions(self.interval)
            self.atm.import_ice(self.interval.vector("fractions_a"), LISTS, sfc_input)
            self._update_ice_surface()
        self.windows += 1
        self.ocean_seconds += time.perf_counter() - t0
        if self.budgets:
            cells = (np.arange(self.mapper.n_ocean, dtype=np.int64) if self.mapper.identity
                     else self.mapper.ocean_cells)
            atm_export = self.atm.last_export
            if merge_in is not None:
                # with an ice fraction the merge is not a copy: x2o is held to E3SM's merge recomputed from what
                # the atmosphere exported, the sea ice's export and the fractions (seaice_coupled.expected_exchange)
                import cupy as cp

                from .seaice_coupled import expected_exchange
                from .x1_budgets import ICE_BOOK_FIELDS
                want = expected_exchange(self.interval._ocn_plan, a2x=self._pending.a2x, i2x=merge_in["i2x"],
                                         xao=self._pending.xao, r2x=self.interval.vector("r2x_o"),
                                         fractions=merge_in["fractions"], lists=LISTS,
                                         flux_epbalfact=self.interval.flux_epbalfact,
                                         fields=ICE_BOOK_FIELDS)
                atm_export = {}
                for name, col in want.items():
                    full = cp.zeros(self.mapper.n_atmosphere, dtype=np.float64)
                    full[cp.asarray(cells)] = col
                    atm_export[name] = full
            book = x1_budgets.window_books(
                atm_export=atm_export, atm_cells=cells, x2o=self.x2o_sent, lists=LISTS, ocean=self.ocean,
                start=start, window_s=self.window_s,
                runoff=None if self.router is None else (self._runoff_land, self.router.area),
                sea_ice=self.ice is not None,
                ice_conservation=None if self.ice is None else self._ice_report())
            if self.ice is not None:
                book["ice_to_atm_hooked"] = self._ice_to_atm is not None
            if self._ice_to_atm is not None:
                # step B: the ice's fluxes the atmosphere took since the last window against what the ice sent
                from .seaice_coupled import new_ice_to_atmosphere
                book.update(x1_budgets.ice_to_atmosphere_books(self._ice_to_atm, self.mapper,
                                                    self.ocean.pools["mesh"]["areaCell"][: self.mapper.n_ocean]))
                self._ice_to_atm = new_ice_to_atmosphere(self.mapper.n_atmosphere)
            book["window"] = self.windows
            # the window's end on the atmosphere's clock; the ocean's own clock runs one window ahead
            # (ocn_init_mct moves it to the coupling alarm at the start, as E3SM's does)
            from woof.hex.mpas_ocean.forward_v842 import format_time
            clock = self.ocean.clock
            book["time"] = format_time(clock.now - int(round(self.window_s)), clock.calendar)
            book["ocean_clock"] = str(clock.time_stamp)
            # the tables first: an error in them must not mask the check's refusal of the window
            book["seq_diag"] = self._tables.window(
                x1_budgets.clock_of(book["time"]), self.interval, a2x=self._pending.a2x, x2o=self.x2o_sent,
                i2x=self._i2x, atm_ice=None if merge_in is None else (merge_in["i2x"], merge_in["fractions_a"]))
            try:
                x1_budgets.check(book)
            except AssertionError:
                book["gate"] = "failed"
                raise
            finally:
                self.books.append(book)
                books = self.options.get("books")
                if books:
                    with open(books, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(book, sort_keys=True) + "\n")
        self._pending = None

    # -- restart, receipt

    def restart_state(self) -> dict | None:
        if not self._started:
            return None
        import cupy as cp
        return {"mode": MODE, "options": dict(self.options), "windows": int(self.windows),
                "atm_steps": int(self.atm.steps), "acc_s": float(self.atm.acc_s),
                "acc": {k: cp.asnumpy(v) for k, v in self.atm.acc.items()},
                "interval": {k: cp.asnumpy(self.interval.vector(k)) for k in LISTS if k != "a2x"},
                "ocean": ocean_snapshot(self.ocean), "books": list(self.books),
                "runoff_prev": None if self._runoff_prev is None else cp.asnumpy(self._runoff_prev),
                "r2x_o": None if self._r2x_o is None else cp.asnumpy(self._r2x_o),
                "moves": list(self.moves),
                "ice": None if self.ice is None else _ice_snapshot(self.ice),
                "i2x": cp.asnumpy(self._i2x),
                "ice_to_atm": (None if self._ice_to_atm is None else
                               {k: (v if isinstance(v, float) else cp.asnumpy(v))
                                for k, v in self._ice_to_atm.items()}),
                "seq_diag": (None if self._tables is None else
                             [cp.asnumpy(t) for t in (self._tables.diag.budg_dataL, self._tables.diag.budg_dataG,
                                                      self._tables.diag.budg_ns)])}

    def restore_state(self, saved: dict | None, donors=None, weights=None) -> None:
        """A checkpoint of this run (same mesh), or with ``weights`` (the move's atmosphere overlap map) the
        previous member's run carried onto this member (plan M2, :mod:`.ocean_moving`), before the first step."""
        if saved is None:
            return
        if saved.get("mode") != MODE:
            _refuse("restart", saved.get("mode"), "the checkpoint is not an mpas-ocean run's", f"--ocean-mode {MODE}")
        if weights is not None:
            self._check_move(saved)
            self._pending_move = (saved, weights)
            return
        if donors is not None:
            _refuse("restart", "moving mesh", "a move of the coupled ocean needs the move's overlap map, not donors",
                    "the moving route's remap weights")
        if self._started:
            self._apply_restore(saved)
        else:
            self._pending_restore = saved

    # -- a moving run's move (plan M2, :mod:`.ocean_moving`)

    def _check_move(self, saved: dict) -> None:
        if self._started:
            _refuse("restart", "moving mesh", "a move carries the ocean before the member's first step",
                    "the moving route's restore before the run starts")
        if self.sea_ice_on or saved.get("ice") is not None:
            _refuse("restart", "moving mesh", "the coupled sea ice's state is not carried across a move yet",
                    "a moving run without --mpas-ocean-sea-ice")
        keep = ("coupling_seconds", "physics_mode", "namelist")
        if {k: saved["options"].get(k) for k in keep} != {k: self.options.get(k) for k in keep}:
            _refuse("restart", "options", "the previous member's ocean ran another window, physics mode or namelist",
                    "the same --mpas-ocean-* options on every member")
        if saved["options"].get("init") == self.options.get("init"):
            _refuse("--mpas-ocean-init", self.options.get("init"), "a move needs this member's own ocean init "
                    "(culled from its mesh), and this is the previous member's", "each member's ocean init")

    def _move_carrier(self, n: int):
        """``(carried, move)`` for :func:`build_ocean`: the previous member's ocean through the move's map."""
        from . import ocean_moving
        saved, weights = self._pending_move
        n_t, n_s = weights.overlap.shape
        if n_t != n:
            _refuse("restart", "moving mesh", f"the move's map is onto {n_t} cells and this member has {n}",
                    "the move's own weights")
        source = mapper_from_init(saved["options"]["init"], n_s)
        n_saved = int(saved["ocean"]["pools"]["mesh"]["nCells"])
        if source.n_ocean != n_saved:
            _refuse("restart", "moving mesh", f"the previous member's ocean init maps {source.n_ocean} cells and "
                    f"its checkpoint holds {n_saved}", "the carrier's own ocean init")
        carried, receipt = ocean_moving.carrier(saved["ocean"], weights, source_cells=source.ocean_cells,
                                                target_cells=self.mapper.ocean_cells)
        return carried, {"saved": saved, "receipt": receipt}

    @staticmethod
    def _carried_start(saved: dict) -> str:
        stamp = saved["ocean"]["pools"].get("diagnostics", {}).get("simulationStartTime")
        if not isinstance(stamp, str) or not stamp.strip():
            _refuse("restart", "ocean start", "the carried ocean names no simulationStartTime",
                    "a checkpoint of a coupled-ocean run")
        return stamp.strip()

    def _move_clock(self, move: dict) -> None:
        saved = move["saved"]["ocean"]
        start, now, step, calendar = saved["clock"]
        c = self.ocean.clock
        if (int(c.start), int(c.step), str(c.calendar)) != (start, step, calendar):
            _refuse("restart", "moving mesh", "the previous member's ocean clock has another start, step or "
                    "calendar", "one start and ocean step on every member")
        c.now = int(now)
        self.ocean.windows = int(saved["windows"])
        self._move_receipt = move["receipt"]

    def _apply_move_coupler(self, saved: dict, weights, n: int) -> None:
        """The coupler's side of a move: the atmosphere's window sums remapped (intensive), the books, the
        window count and E3SM's budget tables carried, the move's receipt with the drift guard."""
        import cupy as cp

        from woof.hex.mpas_ocean import moving as mv

        from . import ocean_moving
        if set(saved["acc"]) != set(self.atm.acc):
            _refuse("restart", "moving mesh", "the previous member's window sums are of other fields",
                    "the same coupled-ocean options on every member")
        for k, v in saved["acc"].items():
            self.atm.acc[k][...] = cp.asarray(ocean_moving.intensive(weights, v))
        self.atm.acc_s = float(saved["acc_s"])
        self.atm.steps = int(saved["atm_steps"])
        self.windows = int(saved["windows"])
        self.books = list(saved.get("books", []))
        if (saved.get("runoff_prev") is None) != (self.router is None):
            _refuse("restart", "runoff", "the previous member and this one differ in routing land runoff",
                    "ocean inits built alike for every member")
        if self.router is not None:
            self._runoff_prev = cp.asarray(ocean_moving.intensive(weights, saved["runoff_prev"]))
        if self._tables is not None and saved.get("seq_diag") is not None:
            d = self._tables.diag
            for live, value in zip((d.budg_dataL, d.budg_dataG, d.budg_ns), saved["seq_diag"]):
                live[...] = cp.asarray(value)
        receipt = dict(getattr(self, "_move_receipt", None) or {})
        receipt.update(reconcile=ocean_moving.RECONCILE, window=self.windows, ocean_clock=str(self.ocean.clock.time_stamp),
                       source_init=str(saved["options"].get("init")), target_init=str(self.options.get("init")))
        self.moves = list(saved.get("moves") or []) + [receipt]
        receipt["ssh_cumulative_shift_m"] = mv.ssh_drift_check(self.moves)
        rel = receipt.get("relative_change", {})
        _log(f"move {len(self.moves)}: ocean carried onto {self.mapper.n_ocean} cells, volume {rel.get('volume_m3')}, "
             f"heat {rel.get('heat_J')}, salt {rel.get('salinity_content')} relative; band ssh offset "
             f"{receipt.get('ssh_band_offset_m')} m, global mean shift so far {receipt['ssh_cumulative_shift_m']} m")

    def _ice_report(self) -> dict:
        """The ice's conservation-check output for the window just run; a window without one is refused, so
        the books cannot skip the ice's gate."""
        report = self.ice.conservation.report
        if report is None:
            raise AssertionError("mpas-ocean books: the sea ice's conservation check reported nothing this window")
        return report

    def _apply_restore(self, saved: dict) -> None:
        import cupy as cp

        from . import interval_e3sm
        keep = ("init", "coupling_seconds", "physics_mode", "sea_ice", "sea_ice_dt")
        if {k: saved["options"].get(k) for k in keep} != {k: self.options.get(k) for k in keep}:
            _refuse("restart", "options", "the checkpoint's ocean start, window or physics mode differs",
                    "the checkpointed run's options")
        if (saved.get("ice") is None) != (self.ice is None):
            _refuse("restart", "sea ice", "the checkpoint and this run differ in coupling sea ice",
                    "the checkpointed run's --mpas-ocean-sea-ice")
        if self._ice_to_atm is not None and saved.get("ice_to_atm") is None:
            _refuse("restart", "sea ice", "the checkpoint carries no books of the ice's fluxes into the atmosphere",
                    "a checkpoint from a run whose sea-ice slot took the ice's fluxes")
        if self._ice_to_atm is not None:
            got = saved["ice_to_atm"]
            if set(got) != set(self._ice_to_atm) or any(
                    not isinstance(v, float) and tuple(np.shape(got[k])) != tuple(v.shape)
                    for k, v in self._ice_to_atm.items()):
                _refuse("restart", "sea ice", "the checkpoint's books of the ice's fluxes into the atmosphere "
                        "differ in keys or atmosphere cells", "a checkpoint from this run's mesh and slot")
        if self.ice is not None:
            # the ice's checkpoint is checked before the ocean's is written: a refusal leaves the run as it was
            from .seaice_coupled import ice_restore_check
            ice_restore_check(self.ice, saved["ice"])
        ocean_restore(self.ocean, saved["ocean"])
        if self.ice is not None:
            from .seaice_coupled import ice_restore
            ice_restore(self.ice, saved["ice"])
        old = self.interval
        self.interval = interval_e3sm.CouplerInterval(
            LISTS, saved["interval"], n=old.n, n_a=old.n_a, mapper_i2a=old.mapper_i2a, flux=old.flux,
            switches=old.switches, flux_path="atmosphere")
        if saved.get("i2x") is not None:
            # after the interval: the ice surface reads its fractions
            self._i2x = cp.asarray(saved["i2x"])
            self._update_ice_surface()
        if self._ice_to_atm is not None:
            for k, v in saved["ice_to_atm"].items():
                if isinstance(v, float):
                    self._ice_to_atm[k] = v
                else:
                    self._ice_to_atm[k][...] = cp.asarray(v)
        for k, v in saved["acc"].items():
            self.atm.acc[k][...] = cp.asarray(v)
        self.atm.acc_s = float(saved["acc_s"])
        self.atm.steps = int(saved["atm_steps"])
        self.windows = int(saved["windows"])
        self.books = list(saved.get("books", []))
        self.moves = list(saved.get("moves") or [])
        if (saved.get("runoff_prev") is None) != (self.router is None):
            _refuse("restart", "runoff", "the checkpoint and this run differ in routing land runoff",
                    "the checkpointed run's ocean init")
        if self.router is not None:
            self._runoff_prev = cp.asarray(saved["runoff_prev"])
        self._r2x_o = None if saved.get("r2x_o") is None else cp.asarray(saved["r2x_o"])
        if self._tables is not None and saved.get("seq_diag") is not None:
            d = self._tables.diag
            for live, value in zip((d.budg_dataL, d.budg_dataG, d.budg_ns), saved["seq_diag"]):
                live[...] = cp.asarray(value)
        if self._started and self._pending_restore is None:
            # a restore into a running run: its books file holds the restored windows, as at a start
            self._reset_books_file()

    def receipt(self) -> dict:
        from .hybrid_ocean import HYBRID_NAME
        worst = {k: max((abs(b[k]) for b in self.books if k in b), default=None)
                 for k in ("heat_rel", "heat_rel_content", "volume_rel", "volume_rel_content", "salt_rel_content",
                           "runoff_rel")}
        return {"mode": MODE, "experimental": True, "route": "mpas-physics", "coupling": HYBRID_NAME,
                "flux_path": "atmosphere (B)", "slot": "oml (dt_pbl, after the surface layer)",
                "options": dict(self.options), "windows": self.windows,
                "steps": 0 if self.atm is None else self.atm.steps,
                "mapper": None if self.mapper is None else self.mapper.describe(),
                "area_check_rel": self.area_check, "land_cells": self.land_cells,
                "runoff": None if self.router is None else self.router.describe(),
                "sea_ice": (None if self.ice_receipt is None else
                            {**self.ice_receipt, "atmosphere_takes_thickness_snow_albedo": self.seaice_slot_hooked,
                             "atmosphere_takes_ice_fluxes": self.seaice_slot_hooked}),
                "ocean_seconds": self.ocean_seconds, "setup_seconds": self.setup_seconds,
                "books_last": ({k: v for k, v in self.books[-1].items() if k != "seq_diag"} if self.books else None),
                "moves": _move_summary(self.moves),
                "books_worst": worst, "books_content_gated": sum(b.get("gate") == "content" for b in self.books),
                "exchange_exact": all(b.get("exchange_exact") is True for b in self.books) if self.books else None}

    def log_final_books(self) -> None:
        if self._final_logged:
            return
        self._final_logged = True
        r = self.receipt()
        w = r["books_worst"]
        _log(f"final books ({self.windows} windows): exchange word for word {r['exchange_exact']}; worst relative "
             f"to the change: heat {w['heat_rel']}, volume {w['volume_rel']}; to the content: heat "
             f"{w['heat_rel_content']}, volume {w['volume_rel_content']}, salt {w['salt_rel_content']}; "
             f"{r['books_content_gated']} windows passed on the content bound")


# ---------------------------------------------------------------------------------------------- the route


def options(environ=os.environ) -> dict:
    """The door's run options (``ENV``), checked."""
    raw = environ.get(ENV)
    if not raw:
        _refuse(ENV, None, "the door hands the run its options", f"--ocean-mode {MODE} --mpas-ocean-init FILE")
    value = json.loads(raw)
    if not isinstance(value, dict) or not value.get("init"):
        _refuse(ENV, raw, "the ocean's start is missing", "--mpas-ocean-init FILE")
    unknown = set(value) - set(OPTION_KEYS)
    if unknown:
        _refuse(ENV, sorted(unknown), "unknown options", f"only {', '.join(OPTION_KEYS)}")
    value.setdefault("coupling_seconds", DEFAULT_WINDOW_S)
    return {k: value.get(k) for k in OPTION_KEYS}


def window_seconds(environ=os.environ) -> float | None:
    """The coupling window of an mpas-ocean run, None for every other run."""
    if environ.get("WOOF_HEX_OCEAN_MODE") != MODE:
        return None
    raw = environ.get(ENV)
    value = json.loads(raw) if raw else {}
    return float(value.get("coupling_seconds") or DEFAULT_WINDOW_S)


def configure(config, environ=os.environ):
    """The DriverConfig for ``--ocean-mode mpas-ocean`` on the MPAS physics route."""
    from dataclasses import replace
    if environ.get("WOOF_HEX_OCEAN_MODE") != MODE:
        return config
    if "oml" not in config.selectors:
        _refuse("--ocean-mode", MODE, "this MPAS suite table has no ocean-mixed-layer slot for the coupling",
                "an MPAS suite with the OML slot")
    # the ocean runs the run's resolved physics mode (exact: v8.4.2's words; correct: its corrections)
    return replace(config, ocean_mpas={**options(environ), "physics_mode": str(config.mode)})


def register(config, provider):
    """Install :class:`MpasOceanCoupled` as the OML slot's CUDA callback (``provider.session.ocean_coupled``,
    whose restart, receipt and final books the driver already carries)."""
    from woof.hex.mpasphys.driver_v842 import Backend
    if config.backends.get("oml") != Backend.HEX_CUDA:
        _refuse("oml", config.backends.get("oml"), "the coupling runs on the GPU in the OML slot",
                "the OML slot on the GPU")
    run = MpasOceanCoupled(dict(config.ocean_mpas))
    start = getattr(provider.session, "start_time", None)
    run.atmosphere_start_time = None if start is None else str(start)
    provider.session.ocean_coupled = run
    return run


__all__ = ["CELL_MAP_ATTRIBUTE", "CELL_MAP_VARIABLE", "COUPLED_OCEAN_CONFIG", "CopyMapper", "DEFAULT_WINDOW_S", "ENV",
           "EXPORT_ORDER", "HexAtmosphere", "LISTS", "MODE", "MpasOceanCoupled", "MpasOceanRefusal", "OPTION_KEYS",
           "StepInputs", "build_interval", "build_ocean", "configure", "mapper_from_init", "ocean_config",
           "ocean_restore", "ocean_snapshot", "options", "register", "window_seconds"]
