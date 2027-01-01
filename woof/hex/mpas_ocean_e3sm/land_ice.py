"""E3SM v3.2.0 MPAS-Ocean: land-ice fluxes and subglacial runoff.

``config_land_ice_flux_mode``:

* 'pressure_only': the ice's weight on the water and its draft in the
  pressure-adjusted SSH;
* 'data': those, the top drag, and the given ``dataLandIceFreshwaterFlux``
  and ``dataLandIceHeatFlux``;
* 'standalone': the melt from the boundary layer under the ice ('ISOMIP',
  'Jenkins' or 'HollandJenkins', the last two with
  ``config_land_ice_flux_useHollandJenkinsAdvDiff``'s heat conduction into the
  ice);
* 'coupled': the coupler's fluxes, the means the ice sheet model takes and
  the effective density in land ice.

``config_subglacial_runoff_mode`` = 'data' puts ``subglacialRunoffFlux`` into
the column at the top, the bottom or uniformly
(``config_sgr_flux_vertical_location``), with a prescribed temperature and
salinity or as fresh water at its freezing point.

Where E3SM calls each piece: :func:`input_fields` in ``ocn_diagnostic_solve``,
:func:`pre_step` ahead of each step (``ocn_forward_mode_run``; the caller
runs it before :func:`.eddy.pre_step`), the fluxes in the tendencies,
:func:`effective_density` and :func:`coupler_means` at the step's end.

The kernels are v8.4.2's (``../mpas_ocean/land_ice_v842.cu``) where E3SM's
arithmetic is the same, with E3SM's floating mask and fraction. E3SM's own
(``land_ice.cu``) differ in: no reference pressure in the freezing point; the
draft (``config_land_ice_draft_mode``); the tide in the friction velocity
(Jourdain et al. 2019); the heat conduction option, which E3SM can run and
v8.4.2 cannot; an effective density over the owned cells.

v8.4.2's corrections apply where E3SM carries the same line:
``woof_land_ice_hj_transfer_velocity`` (the Holland and Jenkins transfer
velocity without its friction velocity) and
``woof_land_ice_isomip_freezing_salinity`` (the freezing point at a
temperature for a salinity).

In 'data' mode E3SM copies the given fluxes in the tendencies, after
``pre_step`` has read them, so ``accumulatedLandIceMass`` and
``landIceFreshwaterFluxTotal`` hold the step before's flux. Both are output
only.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal, MpasPortError
from woof.hex.mpas_ocean import forcing_v842, land_ice_v842, tend_tracer_v842
from woof.hex.mpas_ocean.tend_v842 import COMPILE_OPTIONS, launch_options

from . import constants

MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128
MODES = ("off", "pressure_only", "data", "standalone", "coupled")
DRAFT_MODES = ("pressure-dependent", "data")
FORMULATIONS = {"isomip": "ISOMIP", "jenkins": "Jenkins", "hollandjenkins": "HollandJenkins"}
LOCATIONS = {"top": 1, "uniform": 2, "bottom": 3}
#: the fields each part reads or writes, by pool
_PRESSURE = {"forcing": ("landIcePressure", "landIceFraction", "landIceFloatingMask", "landIceMask"),
             "diagnostics": ("landIceDraftForSsh",)}
_FLUX = {"forcing": ("landIceFreshwaterFlux", "landIceHeatFlux"), "diagnostics": ("topDrag", "topDragMagnitude")}
_LAYER = {"diagnostics": ("landIceFrictionVelocity", "velocityTidalRMS", "landIceBoundaryLayerTracers",
                          "landIceTracerTransferVelocities")}
_MODE_FIELDS = {
    "pressure_only": (_PRESSURE,),
    "data": (_PRESSURE, _FLUX, {
        "forcing": ("dataLandIceFreshwaterFlux", "dataLandIceHeatFlux", "landIceFreshwaterFluxTotal",
                    "avgLandIceFreshwaterFlux", "avgLandIceHeatFlux"),
        "state": ("accumulatedLandIceMass", "accumulatedLandIceMass@2")}),
    "standalone": (_PRESSURE, _FLUX, _LAYER, {
        "forcing": ("landIceFloatingFraction", "landIceInterfaceTracers", "heatFluxToLandIce",
                    "landIceFreshwaterFluxTotal", "avgLandIceFreshwaterFlux", "avgLandIceHeatFlux"),
        "state": ("accumulatedLandIceMass", "accumulatedLandIceMass@2", "accumulatedLandIceHeat",
                  "accumulatedLandIceHeat@2")}),
    "coupled": (_PRESSURE, _FLUX, _LAYER, {
        "forcing": ("avgLandIceBoundaryLayerTracers", "avgLandIceTracerTransferVelocities",
                    "avgEffectiveDensityInLandIce"),
        "state": ("effectiveDensityInLandIce", "effectiveDensityInLandIce@2")}),
}
_RUNOFF = {"forcing": ("subglacialRunoffFlux", "surfaceThicknessFluxSubglacialRunoff",
                       "fractionAbsorbedSubglacialRunoff"),
           "diagnostics": ("surfaceFluxAttenuationCoefficientSubglacialRunoff",),
           "tracersSurfaceFlux": ("activeTracersSurfaceFluxSubglacialRunoff",)}
_TRACER_BULK = "config_use_activeTracers_surface_bulk_forcing"


def mode(configs: dict) -> str:
    return str(configs.get("config_land_ice_flux_mode", "off")).strip()


def pressure_on(configs: dict) -> bool:
    return mode(configs) != "off"


def fluxes_on(configs: dict) -> bool:
    return mode(configs) in ("data", "standalone", "coupled")


def runoff_on(configs: dict) -> bool:
    return str(configs.get("config_subglacial_runoff_mode", "off")).strip() == "data"


def formulation(configs: dict) -> str:
    value = str(configs.get("config_land_ice_flux_formulation", "Jenkins")).strip()
    return FORMULATIONS.get(value.lower(), value)


def location(configs: dict) -> int:
    return LOCATIONS[str(configs.get("config_sgr_flux_vertical_location", "bottom")).strip()]


def kpp_location(configs: dict) -> int:
    """Where KPP's surface salt flux takes the runoff from; 0: E3SM leaves it out."""
    return location(configs) if runoff_on(configs) and configs.get("config_use_sgr_opt_kpp", True) else 0


def _refuse(knob: str, value, reason: str, declaration: str) -> None:
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def _one_of(configs: dict, knob: str, default: str, values, reason: str) -> None:
    value = str(configs.get(knob, default)).strip()
    if value not in values:
        _refuse(knob, value, reason, f"{knob} = " + " | ".join(repr(v) for v in values))


def check_config(configs: dict) -> None:
    """Refuse, by name, what E3SM stops on, applies by halves or ignores."""
    _one_of(configs, "config_land_ice_flux_mode", "off", MODES,
            "not a land-ice mode E3SM's step tests for (its init alone takes other spellings)")
    _one_of(configs, "config_subglacial_runoff_mode", "off", ("off", "data"), "E3SM ignores any other runoff mode")
    if configs.get("config_scale_dismf_by_removed_ice_runoff", False):
        _refuse("config_scale_dismf_by_removed_ice_runoff", True,
                "the running mean of the removed ice runoff it scales by is not carried",
                "config_scale_dismf_by_removed_ice_runoff = .false.")
    # checked in every mode, so a typo is not refused in some of them only
    land_ice_v842.isomip_salinity_corrected(configs)
    land_ice_v842.hj_transfer_velocity_corrected(configs)
    if pressure_on(configs):
        _one_of(configs, "config_land_ice_draft_mode", DRAFT_MODES[0], DRAFT_MODES,
                "E3SM leaves the draft it subtracts from the SSH unset")
    if fluxes_on(configs) and formulation(configs) not in FORMULATIONS.values():
        _refuse("config_land_ice_flux_formulation", formulation(configs), "E3SM stops: not a melt formulation",
                "config_land_ice_flux_formulation = " + " | ".join(repr(v) for v in FORMULATIONS.values()))
    if not runoff_on(configs):
        return
    _one_of(configs, "config_sgr_flux_vertical_location", "bottom", tuple(LOCATIONS),
            "E3SM leaves the runoff's absorbed fractions unset")
    if not configs.get("config_use_bulk_thickness_flux", False) and quirk_corrections.all_on(configs):
        _refuse("config_subglacial_runoff_mode", "data", "E3SM adds no runoff without the bulk thickness flux "
                "(config_physics_mode = 'exact' keeps that)", "config_use_bulk_thickness_flux = .true.")
    for x in ("temp", "salt"):
        knob = f"config_use_sgr_opt_{x}_prescribed"
        if configs.get(knob, False) and not configs.get(_TRACER_BULK, False) and quirk_corrections.all_on(configs):
            _refuse(knob, True, "E3SM ignores the runoff's tracers without the active tracers' bulk forcing "
                    "(config_physics_mode = 'exact' keeps that)", f"{_TRACER_BULK} = .true.")
    if configs.get(_TRACER_BULK, False) and not configs.get("config_use_sgr_opt_temp_prescribed", False) \
            and not pressure_on(configs):
        _refuse("config_use_sgr_opt_temp_prescribed", False, "the runoff's freezing point reads landIcePressure, "
                "which E3SM allocates with a land-ice mode only", "config_use_sgr_opt_temp_prescribed = .true., or "
                "config_land_ice_flux_mode = 'pressure_only' or another mode")


def check_pools(*, pools: dict, configs: dict) -> None:
    """Refuse, before the step writes anything, an option whose fields the pools lack."""
    needed = []
    if pressure_on(configs):
        needed += [("config_land_ice_flux_mode", mode(configs), group) for group in _MODE_FIELDS[mode(configs)]]
        if str(configs.get("config_land_ice_draft_mode", DRAFT_MODES[0])).strip() == "data":
            needed.append(("config_land_ice_draft_mode", "data", {"forcing": ("landIceDraft",)}))
        if advdiff_on(configs):
            needed.append(("config_land_ice_flux_useHollandJenkinsAdvDiff", True,
                           {"forcing": ("landIceSurfaceTemperature",)}))
        if mode(configs) in ("standalone", "coupled") and formulation(configs) == "HollandJenkins":
            needed.append(("config_land_ice_flux_formulation", "HollandJenkins", {"mesh": ("fCell",)}))
    if runoff_on(configs):
        needed.append(("config_subglacial_runoff_mode", "data", _RUNOFF))
    for knob, value, group in needed:
        missing = [f"{pool}/{name}" for pool, names in group.items() for name in names
                   if (pools.get(pool) or {}).get(name) is None]
        if missing:
            _refuse(knob, value, "the pools lack " + ", ".join(missing), "the option's fields in the pools")


def advdiff_on(configs: dict) -> bool:
    return (mode(configs) == "standalone" and formulation(configs) != "ISOMIP"
            and bool(configs.get("config_land_ice_flux_useHollandJenkinsAdvDiff", False)))


def module_source() -> str:
    own = files("woof.hex.mpas_ocean_e3sm").joinpath("land_ice.cu").read_text(encoding="utf-8")
    return land_ice_v842.module_source("r8") + "\n" + own


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "ocn_land_ice_e3sm.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


@lru_cache(maxsize=None)   # a few constant sets a run, on each card: bounded, it thrashes on many cards
def _words_on(device: int, words: tuple[float, ...]):
    import cupy as cp
    return cp.asarray(np.array(words, np.float64))


def words(*values) -> object:
    """A kernel's parameter array, uploaded once for each set of values."""
    import cupy as cp
    return _words_on(cp.cuda.Device().id, tuple(float(v) for v in values))


def _cavity(configs: dict):
    # E3SM has no reference pressure: v8.4.2's formula with 0
    return words(*(configs[f"config_land_ice_cavity_freezing_temperature_coeff_{n}"] for n in ("0", "S", "p", "pS")),
                  0.0)


def _index(pool: dict, *names) -> list:
    return [np.int32(int(pool[f"index_landIce{name}"])) for name in names]


def input_fields(*, mesh: dict, state: dict, tracers: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_compute_land_ice_flux_input_fields``: the draft, the top drag,
    the friction velocity, the boundary layer's temperature and salinity, the
    transfer velocities and the attenuation length under floating ice."""
    import cupy as cp
    if not pressure_on(configs):
        return
    m, d, f = mesh, diagnostics, forcing
    i32, real = np.int32, np.float64
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    gravity = constants.framework_constants(configs)["gravity"]
    from_pressure = str(configs.get("config_land_ice_draft_mode", DRAFT_MODES[0])).strip() == DRAFT_MODES[0]
    rows = nc if from_pressure else nc + 1  # E3SM copies the given draft whole, row nCells+1 included
    _launch("ocn_li_draft_e3sm", rows, (
        d["landIceDraftForSsh"], f["landIcePressure"], f["landIcePressure"] if from_pressure else f["landIceDraft"],
        i32(rows), i32(from_pressure), real(float(configs["config_land_ice_rho_ocean"]) * gravity)))
    if not fluxes_on(configs):
        return
    rho_sw = real(constants.OCEAN["rho_sw"])
    coeff = real(configs["config_implicit_top_drag_coeff" if configs.get("config_use_implicit_top_drag")
                         else "config_land_ice_flux_explicit_topDragCoeff"])
    _launch("ocn_li_top_drag_v842", ne, (
        d["topDrag"], d["kineticEnergyCell"], f["landIceFraction"], state["normalVelocity"], m["cellsOnEdge"],
        i32(ne), i32(nl), rho_sw, coeff))
    _launch("ocn_li_top_drag_magnitude_e3sm", nc, (
        d["topDragMagnitude"], d["kineticEnergyCell"], f["landIceFraction"], i32(nc), i32(nl), rho_sw, coeff))
    if mode(configs) == "data":
        return
    _launch("ocn_li_friction_velocity_e3sm", nc, (
        d["landIceFrictionVelocity"], d["kineticEnergyCell"], d["velocityTidalRMS"], i32(nc), i32(nl), coeff,
        *(real(configs[f"config_land_ice_flux_tidal_Jourdain_{n}"]) for n in ("alpha", "A0", "U0"))))
    group = tracers["activeTracers"]
    bl_t, bl_s = cp.zeros(nc + 1, dtype=real), cp.zeros(nc + 1, dtype=real)
    _launch("ocn_li_boundary_layer_v842", nc, (
        bl_t, bl_s, state["layerThickness"], group, m["maxLevelCell"], i32(nc), i32(nl), i32(group.shape[2]),
        i32(tracers["index_temperature"]), i32(tracers["index_salinity"]),
        real(configs["config_land_ice_flux_boundaryLayerThickness"])))
    _launch("ocn_li_boundary_layer_tracers_v842", nc, (
        d["landIceBoundaryLayerTracers"], bl_t, bl_s, m["cellsOnCell"], m["nEdgesOnCell"], m["cellMask"], i32(nc),
        i32(nl), i32(m["cellsOnCell"].shape[1]),
        *_index(d, "BoundaryLayerTemperature", "BoundaryLayerSalinity"),
        real(configs["config_land_ice_flux_boundaryLayerNeighborWeight"])))
    transfer = _index(d, "HeatTransferVelocity", "SaltTransferVelocity")
    if formulation(configs) == "Jenkins":
        _launch("ocn_li_jenkins_transfer_v842", nc, (
            d["landIceTracerTransferVelocities"], d["landIceFrictionVelocity"], i32(nc), *transfer,
            *(real(configs[f"config_land_ice_flux_jenkins_{n}_transfer_coefficient"]) for n in ("heat", "salt"))))
    elif formulation(configs) == "HollandJenkins":
        _launch("ocn_li_holland_jenkins_transfer_v842", nc, (
            d["landIceTracerTransferVelocities"], d["landIceFrictionVelocity"], m["fCell"], i32(nc), *transfer,
            i32(land_ice_v842.hj_transfer_velocity_corrected(configs))))
    _launch("ocn_li_attenuation_v842", nc, (
        d["surfaceFluxAttenuationCoefficient"], f["landIceFloatingMask"], i32(nc),
        real(configs["config_land_ice_flux_attenuation_coefficient"])))


def pre_step(*, dt: float, mesh: dict, state: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """What ``ocn_forward_mode_run`` builds ahead of a step with land ice or
    subglacial runoff, from time level 1 and its diagnostics: the absorbed
    fractions, the melt fluxes ('standalone') and the accumulated mass and
    heat. Nothing without either; a caller without them builds the fractions
    itself, as before."""
    if not (pressure_on(configs) or runoff_on(configs)):
        return
    from . import frazil
    i32, real = np.int32, np.float64
    if not (configs.get("config_disable_thick_sflux", False) and configs.get("config_disable_tr_sflux", False)):
        forcing_v842.fraction_absorbed(mesh=mesh, layer_thickness=state["layerThickness"], diagnostics=diagnostics,
                                       forcing=forcing)
        if runoff_on(configs):
            n = int(mesh["nCellsArray"][1])
            _launch("ocn_li_runoff_fraction_e3sm", n, (
                forcing["fractionAbsorbedSubglacialRunoff"], state["layerThickness"],
                diagnostics["surfaceFluxAttenuationCoefficientSubglacialRunoff"], mesh["maxLevelCell"], i32(n),
                i32(mesh["nVertLevels"]), i32(location(configs))))
    if mode(configs) not in ("standalone", "data"):
        return
    n = int(mesh["nCells"])
    if mode(configs) == "standalone":
        _melt(n=n, diagnostics=diagnostics, forcing=forcing, configs=configs)
    if frazil.on(configs):
        frazil.land_ice_total(n=n, forcing=forcing)
    else:
        forcing["landIceFreshwaterFluxTotal"][:n] = forcing["landIceFreshwaterFlux"][:n]
    _launch("ocn_li_accumulate_e3sm", n, (
        state["accumulatedLandIceMass@2"], state["accumulatedLandIceMass"], forcing["landIceFreshwaterFlux"], i32(n),
        i32(1), real(dt)))
    if mode(configs) == "standalone":
        _launch("ocn_li_accumulate_e3sm", n, (
            state["accumulatedLandIceHeat@2"], state["accumulatedLandIceHeat"], forcing["heatFluxToLandIce"], i32(n),
            i32(0), real(dt)))


def _melt(*, n: int, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_build_arrays``' three melt formulations."""
    import cupy as cp
    d, f, i32 = diagnostics, forcing, np.int32
    c = constants.OCEAN
    params = words(c["rho_sw"], c["cp_sw"], c["latent_heat_fusion_mks"], configs["config_land_ice_flux_ISOMIP_gammaT"],
                    configs["config_land_ice_flux_cp_ice"], c["rho_fw"])
    cavity = _cavity(configs)
    fluxes = (f["landIceInterfaceTracers"], f["landIceFreshwaterFlux"], f["landIceHeatFlux"], f["heatFluxToLandIce"])
    ice = (f["landIceFloatingFraction"], f["landIceFloatingMask"])
    layer_t, layer_s = _index(d, "BoundaryLayerTemperature", "BoundaryLayerSalinity")
    face = _index(f, "InterfaceTemperature", "InterfaceSalinity")
    if formulation(configs) == "ISOMIP":
        salinity = layer_s if land_ice_v842.isomip_salinity_corrected(configs) else layer_t
        _launch("ocn_li_isomip_v842", n, (
            *fluxes, d["landIceBoundaryLayerTracers"], f["landIcePressure"], *ice, params, cavity, i32(n), layer_t,
            face[0], salinity))
        return
    indices = (layer_t, layer_s, *_index(d, "HeatTransferVelocity", "SaltTransferVelocity"), *face)
    layer = (d["landIceBoundaryLayerTracers"], d["landIceTracerTransferVelocities"], f["landIcePressure"])
    if not advdiff_on(configs):
        _launch("ocn_li_jenkins_melt_v842", n, (*fluxes, *layer, *ice, params, cavity, i32(n), *indices))
        return
    bad = cp.zeros(1, dtype=i32)
    _launch("ocn_li_hj99_melt_v842", n, (
        *fluxes, bad, *layer, f["landIceSurfaceTemperature"], *ice, params, cavity, i32(n), *indices))
    if int(bad[0]):  # one word a step to the host, with this option only: E3SM stops here
        raise MpasPortError("compute_HJ99_melt_fluxes: E3SM stops on an interface salinity that is not positive (a "
                            "boundary-layer salinity at or below zero under the ice)")


def attenuation(*, mesh: dict, diagnostics: dict, configs: dict) -> None:
    """``ocn_diagnostic_solve_surfaceLayer_subglacialRunoff``."""
    if runoff_on(configs):
        diagnostics["surfaceFluxAttenuationCoefficientSubglacialRunoff"][: int(mesh["nCellsArray"][1])] = np.float64(
            configs["config_flux_attenuation_coefficient_subglacial_runoff"])


def vel_tend(*, mesh: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_vel``: the explicit top drag onto the surface stress."""
    if not fluxes_on(configs) or configs.get("config_use_implicit_top_drag", False):
        return
    ne, nc = int(mesh["nEdges"]), int(mesh["nCells"])
    _launch("ocn_li_vel_edges_v842", ne, (forcing["surfaceStress"], diagnostics["topDrag"], np.int32(ne)))
    _launch("ocn_li_vel_cells_v842", nc, (
        forcing["surfaceStressMagnitude"], diagnostics["topDragMagnitude"], np.int32(nc)))


def runoff_thickness_flux(*, mesh: dict, forcing: dict, configs: dict) -> None:
    """``ocn_surface_bulk_forcing_thick_subglacial_runoff``."""
    if not runoff_on(configs) or not configs.get("config_use_bulk_thickness_flux", False):
        return
    n = int(mesh["nCellsArray"][2])
    _launch("ocn_li_runoff_thickness_flux_e3sm", n, (
        forcing["surfaceThicknessFluxSubglacialRunoff"], forcing["subglacialRunoffFlux"], np.int32(n),
        np.float64(constants.OCEAN["rho_sw"])))


def thickness_flux(*, mesh: dict, forcing: dict, configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_thick`` onto ``surfaceThicknessFlux``."""
    if not fluxes_on(configs):
        return
    n = int(mesh["nCells"])
    if mode(configs) == "data":
        _launch("ocn_li_data_flux_e3sm", n, (
            forcing["landIceFreshwaterFlux"], forcing["dataLandIceFreshwaterFlux"], np.int32(n)))
    _launch("ocn_li_thick_v842", n, (
        forcing["surfaceThicknessFlux"], forcing["landIceFreshwaterFlux"], np.int32(n),
        np.float64(constants.OCEAN["rho_sw"])))


def runoff_thickness_tend(*, mesh: dict, forcing: dict, tend, configs: dict) -> None:
    """``ocn_thick_surface_flux_tend_subglacial_runoff``."""
    if not runoff_on(configs) or configs.get("config_disable_thick_sflux", False):
        return
    n = int(mesh["nCellsArray"][0])
    _launch("ocn_li_runoff_thickness_tend_e3sm", n, (
        tend, forcing["fractionAbsorbedSubglacialRunoff"], forcing["surfaceThicknessFluxSubglacialRunoff"],
        mesh["maxLevelCell"], np.int32(n), np.int32(mesh["nVertLevels"])))


def runoff_tracer_flux(*, mesh: dict, forcing: dict, tracers_surface_flux: dict, configs: dict) -> None:
    """The active tracers' runoff flux, zeroed and then, with their bulk
    forcing and the bulk thickness flux, set
    (``ocn_surface_bulk_forcing_active_tracers_subglacial_runoff``)."""
    if not runoff_on(configs):
        return
    flux, i32, real = tracers_surface_flux["activeTracersSurfaceFluxSubglacialRunoff"], np.int32, np.float64
    flux[: int(mesh["nCells"])] = 0
    if not (configs.get(_TRACER_BULK, False) and configs.get("config_use_bulk_thickness_flux", False)):
        return
    n = int(mesh["nCellsArray"][2])
    given_t, given_s = (bool(configs.get(f"config_use_sgr_opt_{x}_prescribed", False)) for x in ("temp", "salt"))
    pressure = forcing["subglacialRunoffFlux"] if given_t else forcing["landIcePressure"]  # unread when given
    _launch("ocn_li_runoff_tracer_flux_e3sm", n, (
        flux, forcing["totalFreshWaterTemperatureFlux"], forcing["subglacialRunoffFlux"], pressure, _cavity(configs),
        i32(n), i32(flux.shape[1]), i32(tracers_surface_flux["index_temperatureSurfaceFlux"]),
        i32(tracers_surface_flux["index_salinitySurfaceFlux"]), i32(given_t), i32(given_s),
        real(configs["config_sgr_temperature_prescribed"]), real(configs["config_sgr_salinity_prescribed"]),
        real(constants.OCEAN["rho_sw"])))


def heat_flux(*, mesh: dict, forcing: dict, surface_flux, configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_active_tracers`` onto the temperature's surface flux."""
    if not fluxes_on(configs):
        return
    n, i32, real = int(mesh["nCells"]), np.int32, np.float64
    if mode(configs) == "data":
        _launch("ocn_li_data_flux_e3sm", n, (forcing["landIceHeatFlux"], forcing["dataLandIceHeatFlux"], i32(n)))
    _launch("ocn_li_tracers_v842", n, (
        surface_flux, forcing["landIceHeatFlux"], i32(n), i32(surface_flux.shape[1]),
        real(constants.OCEAN["rho_sw"]), real(constants.OCEAN["cp_sw"])))


def runoff_tracer_tend(*, mesh: dict, forcing: dict, tracers_surface_flux: dict, tend, configs: dict) -> None:
    """``ocn_tracer_surface_flux_tend_subglacial_runoff``."""
    if not runoff_on(configs) or configs.get("config_disable_tr_sflux", False):
        return
    n, i32 = int(mesh["nCellsArray"][0]), np.int32
    tend_tracer_v842._launch("r8", "ocn_tt_surface_flux_v842", n, (
        tend, tracers_surface_flux["activeTracersSurfaceFluxSubglacialRunoff"],
        forcing["fractionAbsorbedSubglacialRunoff"], mesh["maxLevelCell"], i32(n), i32(mesh["nVertLevels"]),
        i32(tend.shape[2])))


def effective_density(*, mesh: dict, state: dict, forcing: dict, configs: dict) -> None:
    """``ocn_effective_density_in_land_ice_update`` ('coupled') onto time level 2."""
    import cupy as cp
    if mode(configs) != "coupled":
        return
    m, st, i32 = mesh, state, np.int32
    nc, owned = int(m["nCells"]), int(m["nCellsArray"][0])
    scratch = cp.zeros(nc, dtype=np.float64)
    _launch("ocn_li_effective_density_scratch_e3sm", nc, (
        scratch, forcing["landIcePressure"], st["ssh@2"], st["effectiveDensityInLandIce"],
        forcing["landIceFloatingMask"], i32(nc), np.float64(constants.framework_constants(configs)["gravity"])))
    _launch("ocn_li_effective_density_e3sm", owned, (
        st["effectiveDensityInLandIce@2"], scratch, m["cellsOnCell"], m["nEdgesOnCell"], m["cellMask"], i32(owned),
        i32(nc), i32(m["nVertLevels"]), i32(m["cellsOnCell"].shape[1])))


def coupler_means(*, state: dict, diagnostics: dict, forcing: dict, n_cells: int, n_accumulated: int, configs: dict,
                  launch) -> None:
    """The land-ice part of ``ocn_time_average_coupled_accumulate``; ``launch``
    is the split step's kernel launcher."""
    f, i32 = forcing, np.int32
    if mode(configs) == "coupled":
        _launch("ocn_li_coupled_means_v842", n_cells, (
            f["avgLandIceBoundaryLayerTracers"], f["avgLandIceTracerTransferVelocities"],
            f["avgEffectiveDensityInLandIce"], diagnostics["landIceBoundaryLayerTracers"],
            diagnostics["landIceTracerTransferVelocities"], state["effectiveDensityInLandIce@2"], i32(n_cells),
            i32(n_accumulated)))
    elif fluxes_on(configs):
        for name in ("FreshwaterFlux", "HeatFlux"):
            launch("ocn_ss_avg_fw_temperature_flux_e3sm", n_cells, (
                f[f"avgLandIce{name}"], f[f"landIce{name}"], i32(n_cells), i32(n_accumulated)))
