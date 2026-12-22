"""E3SM v3.2.0 MPAS-Ocean: the bulk surface forcing and the short-wave absorption.

* ``config_use_bulk_wind_stress`` (:func:`wind_stress`,
  ``ocn_surface_bulk_forcing_vel``): the coupler's wind stress averaged to
  the edges over their two cells, or with
  ``config_bulk_wind_stress_interp_isotropic`` over the kites of their two
  vertices; ``config_eke_correction_enable`` adds the eddy-killing correction,
  linear in the 10 m wind, where there is under 5 % ice. The cells'
  correction takes the reconstructed velocity of the last step, as E3SM's.
* ``config_use_bulk_thickness_flux`` (:func:`thickness_flux`,
  ``ocn_surface_bulk_forcing_thick``): v8.4.2's with the icebergs' water.
* ``config_use_activeTracers_surface_bulk_forcing`` (:func:`active_tracers`,
  ``ocn_surface_bulk_forcing_active_tracers``): v8.4.2's with the icebergs'
  heat, and with the thickness flux the four fresh-water temperature fluxes;
  E3SM's sea ice brings no temperature flux (v8.4.2: at the freezing point).
* ``config_sw_absorption_type`` 'jerlov' or 'ohlmann00' (:func:`short_wave`):
  v8.4.2's fractions, the flux left at the column's bottom
  (``bottomLayerShortwaveTemperatureFlux``) and with
  ``config_enable_shortwave_energy_fixer`` its return to the bottom level.
  'ohlmann00' reads the shortwave pool's ``chlorophyllData``, ``zenithAngle``
  and ``clearSkyRadiation``; interpolating their monthly stream
  (``ocn_get_shortWaveData``) is the caller's.

E3SM's 'ohlmann00' sets the surface's fraction of 1 through a cell index it
has not set yet (``weights(minLevelCell(iCell))`` ahead of the cell loop).
Every column of this lane starts at level 1, so any cell gives level 1, which
is what runs here; the oracle is compiled with that index starting at 1.
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ice import rkind
from woof.hex.mpas_ocean import tend_tracer_v842

from . import constants

SHORT_WAVE_TYPES = ("none", "jerlov", "ohlmann00")
WIND_FIELDS = ("windStressZonal", "windStressMeridional")
EKE_FIELDS = ("windSpeed10m", "iceFraction", "ekeCorrection")
THICKNESS_FIELDS = ("snowFlux", "rainFlux", "evaporationFlux", "seaIceFreshWaterFlux", "icebergFreshWaterFlux",
                    "iceRunoffFlux", "riverRunoffFlux")
#: written, then read, by the active tracers' kernel, in its order
TRACER_OUTPUTS = ("penetrativeTemperatureFlux", "rainTemperatureFlux", "evapTemperatureFlux",
                  "seaIceTemperatureFlux", "totalFreshWaterTemperatureFlux")
TRACER_FIELDS = ("latentHeatFlux", "sensibleHeatFlux", "longWaveHeatFluxUp", "longWaveHeatFluxDown",
                 "seaIceHeatFlux", "icebergHeatFlux", "rainFlux", "snowFlux", "shortWaveHeatFlux", "evaporationFlux",
                 "seaIceSalinityFlux", "iceRunoffFlux", "riverRunoffFlux")


def on(configs: dict, knob: str) -> bool:
    return bool(configs.get(knob, False))


def short_wave_type(configs: dict) -> str:
    return str(configs.get("config_sw_absorption_type", "none")).strip()


def check_config(configs: dict) -> None:
    kind = short_wave_type(configs)
    if kind not in SHORT_WAVE_TYPES:  # E3SM's init stops
        raise ConfigurationRefusal(knob="config_sw_absorption_type", value=kind,
                                   reason="E3SM stops: not a short-wave absorption",
                                   declaration="config_sw_absorption_type = " + " | ".join(
                                       repr(v) for v in SHORT_WAVE_TYPES))
    if kind != "none" and not on(configs, "config_use_activeTracers_surface_bulk_forcing"):
        raise ConfigurationRefusal(knob="config_sw_absorption_type", value=kind,
                                   reason="E3SM stops: the short-wave absorption needs the tracers' bulk forcing",
                                   declaration="config_sw_absorption_type = 'none' or "
                                   "config_use_activeTracers_surface_bulk_forcing = .true.")
    water = int(configs.get("config_jerlov_water_type", 3))
    if kind == "jerlov" and not 1 <= water <= len(tend_tracer_v842.JERLOV):
        raise ConfigurationRefusal(knob="config_jerlov_water_type", value=water,
                                   reason="E3SM has no such Jerlov water type",
                                   declaration="config_jerlov_water_type = 1 .. 5")
    if on(configs, "config_use_bulk_wind_stress") and not rkind.trig64() and not quirk_corrections.all_on(configs):
        raise ConfigurationRefusal(knob=quirk_corrections.MODE_KEY, value="exact",
                                   reason=rkind.trig_refusal("the bulk wind stress calls glibc's double cos and sin"),
                                   declaration="config_physics_mode = 'correct' (correctly rounded cos and sin), "
                                   "or WOOF_GLIBC239_LIBM64=1 for word-exact parity")


def _fields(pool: dict, names: tuple, knob: str) -> list:
    """The pool's fields the option reads, or a refusal naming those it lacks."""
    missing = [name for name in names if pool.get(name) is None]
    if missing:
        raise ConfigurationRefusal(knob=knob, value=True, reason="the forcing pool lacks " + ", ".join(missing),
                                   declaration="the option's fields in the forcing pool")
    return [pool[name] for name in names]


def check_pools(*, mesh: dict, forcing: dict, sw_forcing: dict | None, configs: dict) -> None:
    """Refuse, before the step writes anything, an option whose fields the pools lack."""
    if on(configs, "config_use_bulk_wind_stress") and len(mesh["nEdgesArray"]) < 4:
        raise ConfigurationRefusal(knob="config_use_bulk_wind_stress", value=True,
                                   reason="E3SM's wind stress runs to the edges of the third halo",
                                   declaration="config_num_halos = 2 or more, and a mesh with its halo tables")
    for knob, names in (("config_use_bulk_wind_stress", WIND_FIELDS),
                        ("config_use_bulk_thickness_flux", THICKNESS_FIELDS),
                        ("config_use_activeTracers_surface_bulk_forcing", TRACER_OUTPUTS + TRACER_FIELDS)):
        if on(configs, knob):
            _fields(forcing, names, knob)
    if on(configs, "config_use_bulk_wind_stress") and on(configs, "config_eke_correction_enable"):
        _fields(forcing, EKE_FIELDS, "config_eke_correction_enable")
    if short_wave_type(configs) == "ohlmann00":
        _fields(sw_forcing or {}, tend_tracer_v842.SW_FORCING_FIELDS, "config_sw_absorption_type")


def wind_stress(*, mesh: dict, normal_velocity, diagnostics: dict, forcing: dict, configs: dict, launch) -> None:
    """``ocn_surface_bulk_forcing_vel`` onto ``surfaceStress`` and ``surfaceStressMagnitude``."""
    if not on(configs, "config_use_bulk_wind_stress"):
        return
    m, d, f = mesh, diagnostics, forcing
    i32, real = np.int32, np.float64
    nl = int(m["nVertLevels"])
    zonal, meridional = _fields(f, WIND_FIELDS, "config_use_bulk_wind_stress")
    eke = on(configs, "config_eke_correction_enable")
    # unread without the correction
    speed, ice, correction = _fields(f, EKE_FIELDS, "config_eke_correction_enable") if eke \
        else (zonal, zonal, f["surfaceStress"])
    coefs = (real(configs["config_eke_alpha"]), real(configs["config_eke_beta"])) if eke else (real(0), real(0))
    n_edges, n_cells = int(m["nEdgesArray"][3]), int(m["nCellsArray"][2])
    launch("ocn_bulk_wind_stress_edges_e3sm", n_edges, (
        f["surfaceStress"], correction, zonal, meridional, speed, ice, normal_velocity, m["angleEdge"],
        m["kiteAreasOnVertex"], m["cellsOnEdge"], m["verticesOnEdge"], m["cellsOnVertex"], m["minLevelEdgeBot"],
        i32(n_edges), i32(nl), i32(m["cellsOnVertex"].shape[1]),
        i32(on(configs, "config_bulk_wind_stress_interp_isotropic")), i32(eke), *coefs))
    launch("ocn_bulk_wind_stress_cells_e3sm", n_cells, (
        f["surfaceStressMagnitude"], zonal, meridional, speed, ice, d["velocityZonal"] if eke else zonal,
        d["velocityMeridional"] if eke else zonal, m["minLevelCell"], i32(n_cells), i32(nl), i32(eke), *coefs))


def thickness_flux(*, mesh: dict, forcing: dict, configs: dict, launch) -> None:
    """``ocn_surface_bulk_forcing_thick`` onto the two surface thickness fluxes."""
    if not on(configs, "config_use_bulk_thickness_flux"):
        return
    n_cells = int(mesh["nCellsArray"][2])
    launch("ocn_bulk_thickness_flux_e3sm", n_cells, (
        forcing["surfaceThicknessFlux"], forcing["surfaceThicknessFluxRunoff"],
        *_fields(forcing, THICKNESS_FIELDS, "config_use_bulk_thickness_flux"), np.int32(n_cells),
        np.float64(constants.OCEAN["rho_sw"])))


def active_tracers(*, dt: float, mesh: dict, layer_thickness, group, index_temperature: int, index_salinity: int,
                   surface_flux, runoff, removed, forcing: dict, configs: dict, launch) -> None:
    """``ocn_surface_bulk_forcing_active_tracers`` onto the three surface fluxes."""
    knob = "config_use_activeTracers_surface_bulk_forcing"
    if not on(configs, knob):
        return
    i32, real = np.int32, np.float64
    n_cells = int(mesh["nCellsArray"][2])
    launch("ocn_bulk_active_tracers_e3sm", n_cells, (
        surface_flux, runoff, removed, *_fields(forcing, TRACER_OUTPUTS, knob), group, layer_thickness,
        *_fields(forcing, TRACER_FIELDS, knob), mesh["minLevelCell"], i32(n_cells), i32(mesh["nVertLevels"]),
        i32(group.shape[2]), i32(index_temperature), i32(index_salinity),
        i32(on(configs, "config_use_bulk_thickness_flux")), real(dt), real(constants.OCEAN["hflux_factor"]),
        real(1.0), real(constants.OCEAN["latent_heat_fusion_mks"]), real(constants.OCEAN["rho_sw"])))


def short_wave(*, mesh: dict, layer_thickness, tend, index_temperature: int, diagnostics: dict, forcing: dict,
               sw_forcing: dict | None, configs: dict, launch) -> None:
    """``ocn_tracer_short_wave_absorption_tend`` onto the temperature tendency."""
    import cupy as cp
    kind = short_wave_type(configs)
    if kind == "none":
        return
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    n, nl, nt = int(m["nCellsArray"][2]), int(m["nVertLevels"]), int(tend.shape[2])
    flux = forcing["penetrativeTemperatureFlux"]
    depth = real(abs(float(configs.get("config_surface_buoyancy_depth", 1.0))))
    weights = cp.zeros((layer_thickness.shape[0], nl + 1), dtype=real)
    if kind == "jerlov":
        water = tend_tracer_v842.JERLOV[int(configs.get("config_jerlov_water_type", 3)) - 1]
        tend_tracer_v842._launch("r8", "ocn_tt_jerlov_v842", n, (
            tend, d["penetrativeTemperatureFluxOBL"], weights, flux, layer_thickness, m["maxLevelCell"], i32(n),
            i32(nl), i32(nt), i32(index_temperature), *(real(x) for x in water), depth))
    else:
        tend_tracer_v842._launch("r8", "ocn_tt_ohlmann_v842", n, (
            tend, d["penetrativeTemperatureFluxOBL"], weights, flux, layer_thickness,
            *_fields(sw_forcing or {}, tend_tracer_v842.SW_FORCING_FIELDS, "config_sw_absorption_type"),
            m["maxLevelCell"], i32(n), i32(nl), i32(nt), i32(index_temperature),
            real(constants.OCEAN["hflux_factor"]), depth))
    launch("ocn_shortwave_bottom_e3sm", n, (
        tend, d["bottomLayerShortwaveTemperatureFlux"], weights, flux, m["minLevelCell"], m["maxLevelCell"], i32(n),
        i32(nl), i32(nt), i32(index_temperature), i32(on(configs, "config_enable_shortwave_energy_fixer"))))
