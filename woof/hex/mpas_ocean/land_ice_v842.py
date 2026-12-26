"""MPAS-Ocean v8.4.2: the land-ice flux modes ('standalone', 'coupled') on the GPU.

The pieces, each the v8.4.2 routine for one block, called where MPAS calls them:

- :func:`input_fields` is the flux part of ``ocn_compute_land_ice_flux_input_fields``
  (``mpas_ocn_diagnostics.F``), which ``ocn_diagnostic_solve`` calls after the
  attenuation coefficients and the land-ice mask: the top drag on edges, its
  magnitude and the friction velocity, the boundary layer's mean temperature
  and salinity (with ``config_land_ice_flux_boundaryLayerNeighborWeight``'s
  neighbours), the Jenkins or Holland and Jenkins transfer velocities, and
  the land-ice attenuation coefficient;
- :func:`build_arrays` is ``ocn_surface_land_ice_fluxes_build_arrays``
  (``mpas_ocn_surface_land_ice_fluxes.F``, 'standalone' only), which
  ``ocn_forward_mode_run`` calls before each step: the ISOMIP, Jenkins or
  HollandJenkins melt fluxes (``compute_melt_fluxes`` without the ice's
  temperature, or with ``config_land_ice_flux_useHollandJenkinsAdvDiff``
  ``compute_HJ99_melt_fluxes`` with the freezing solution where it freezes)
  and the accumulated land-ice mass and heat at time level 2;
- :func:`thick_tend`, :func:`vel_tend` and :func:`tracers_tend` are
  ``ocn_surface_land_ice_fluxes_thick``, ``_vel`` and ``_tracers`` (the
  active tracers), the terms ``ocn_tend_thick``, ``ocn_tend_vel`` and
  ``ocn_tend_tracer`` add after the bulk forcing;
- :func:`effective_density_update` is
  ``ocn_effective_density_in_land_ice_update``
  (``mpas_ocn_effective_density_in_land_ice.F``, 'coupled' only), after the
  split step's last ``ocn_diagnostic_solve``;
- :func:`coupled_means` is the land-ice part of
  ``ocn_time_average_coupled_accumulate`` ('coupled' only).

In 'coupled' mode the melt fluxes are the coupler's (the forcing pool's
inputs); only the pieces above run.

The kernels (``land_ice_v842.cu``) are held word for word to v8.4.2, the
modules compiled verbatim with gfortran ``-O0 -ffp-contract=off`` at RKIND 4
and 8 (``tools/mpas_ocean_oracle/run_land_ice.F90`` and ``run_diagnostics.F90``,
``tests/test_mpas_ocean_land_ice_parity.py``; over forward steps,
``tests/test_mpas_ocean_forward_land_ice_parity.py``).

The Holland and Jenkins (1999) transfer velocities call libm's ``log``
(glibc's ``logf``/``log``, the MIT transcriptions in glibc_flt32.cuh and
glibc_flt64.cuh); gfortran folds their ``Pr**(2/3)`` and ``Sc**(2/3)`` at
compile time, so no ``pow`` runs.

Two v8.4.2 quirks, each a correction (woof.quirk_corrections), on in correct
mode and off in exact mode:

- ``woof_land_ice_hj_transfer_velocity``: v8.4.2 writes ``1/(Gamma_turb +
  Gamma_mole)``, a dimensionless coefficient, as the HollandJenkins transfer
  velocity (m/s); Holland and Jenkins (1999) (14) has ``u*/(Gamma_turb +
  Gamma_mole)``, and so does the corrected value ('friction_velocity').
- ``woof_land_ice_hj99_advdiff``: with ``config_land_ice_flux_useHollandJenkinsAdvDiff``
  v8.4.2's ``build_arrays`` looks up its five freezing scratch fields as
  ``freeze{InterfaceSalinity,InterfaceTemperature,FreshwaterFlux,HeatFlux,IceHeatFlux}Scratch``,
  but the Registry declares the last three as
  ``freeze{ThicknessFlux,TemperatureFlux,IceTemperatureFlux}Scratch``: the
  pool hands back null fields and ``mpas_allocate_scratch_field`` dereferences
  them, so v8.4.2 cannot run the option. Exact mode refuses it by name
  ('refuse'); the correction runs it with its scratch ('run'), word for word
  the routines' arithmetic (the oracle supplies the scratch under the names
  the code reads).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal, MpasPortError

from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SOURCE_FILES = (
    "src/core_ocean/shared/mpas_ocn_diagnostics.F:1541-1830",
    "src/core_ocean/shared/mpas_ocn_surface_land_ice_fluxes.F",
    "src/core_ocean/shared/mpas_ocn_effective_density_in_land_ice.F",
    "src/core_ocean/shared/mpas_ocn_time_average_coupled.F:283-302",
    "src/core_ocean/shared/mpas_ocn_equation_of_state.F:ocn_freezing_temperature",
)
MODULE_OPTIONS = COMPILE_OPTIONS
MODES = ("off", "pressure_only", "standalone", "coupled")
FORMULATIONS = ("ISOMIP", "Jenkins", "HollandJenkins")
#: the libm transcriptions prepended at each precision (the HollandJenkins log)
MATH_HEADERS = {"r4": ("glibc_flt32.cuh",), "r8": ("glibc_flt64.cuh",)}
_BLOCK = 128
#: ocn_constants_init's cp_sw and latent_heat_fusion_mks (not configs)
CP_SW = 3.996e3
LATENT_HEAT_FUSION_MKS = 3.337e5
#: ocn_constants_init's rho_fw (compute_HJ99_melt_fluxes)
RHO_FW = 1.0e3
#: the corrections this unit carries and their (exact, corrected) values
HJ_TRANSFER_VELOCITY_KEY = "woof_land_ice_hj_transfer_velocity"
HJ_TRANSFER_VELOCITY_VALUES = ("v842", "friction_velocity")
HJ99_ADVDIFF_KEY = "woof_land_ice_hj99_advdiff"
HJ99_ADVDIFF_VALUES = ("refuse", "run")

#: Registry.xml defaults (v8.4.2) of the configs the land-ice routines read
DEFAULT_CONFIGS = {
    "config_land_ice_flux_mode": "off", "config_land_ice_flux_formulation": "Jenkins",
    "config_land_ice_flux_useHollandJenkinsAdvDiff": False,
    "config_land_ice_flux_attenuation_coefficient": 10.0, "config_land_ice_flux_boundaryLayerThickness": 10.0,
    "config_land_ice_flux_boundaryLayerNeighborWeight": 0.0, "config_land_ice_flux_cp_ice": 2.009e3,
    "config_land_ice_flux_rho_ice": 918.0, "config_land_ice_flux_topDragCoeff": 2.5e-3,
    "config_land_ice_flux_ISOMIP_gammaT": 1.0e-4, "config_land_ice_flux_rms_tidal_velocity": 5.0e-2,
    "config_land_ice_flux_jenkins_heat_transfer_coefficient": 0.011,
    "config_land_ice_flux_jenkins_salt_transfer_coefficient": 3.1e-4,
    "config_density0": 1026.0,
}
#: the state's two-level fields by package: landIceFluxesPKG ('standalone', 'coupled') and landIceCouplingPKG
TWO_LEVEL_FLUXES = ("accumulatedLandIceMass", "accumulatedLandIceHeat")
TWO_LEVEL_COUPLING = ("effectiveDensityInLandIce",)
_FREEZING = ("coeff_0", "coeff_S", "coeff_p", "coeff_pS", "reference_pressure")


def module_source(precision: str = "r4") -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    math = "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS[precision])
    body = files("woof.hex.mpas_ocean").joinpath("land_ice_v842.cu").read_text(encoding="utf-8")
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + math + "\n" + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None, f"ocn_land_ice_v842_{precision}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(precision: str, name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        options = launch_options()
        _module_on(cp.cuda.Device().id, precision, options).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def _config(configs: dict, name: str):
    return configs.get(name, DEFAULT_CONFIGS[name])


def mode(configs: dict) -> str:
    return _config(configs, "config_land_ice_flux_mode")


def fluxes_on(configs: dict) -> bool:
    """``landIceFluxesOn`` as ``ocn_surface_land_ice_fluxes_init`` sets it."""
    return mode(configs) in ("standalone", "coupled")


def check_config(configs: dict) -> None:
    """Refuse, by name, a land-ice configuration this port does not carry."""
    m = mode(configs)
    if m not in MODES:
        raise ConfigurationRefusal(
            knob="config_land_ice_flux_mode", value=m,
            reason="v8.4.2 allocates no land-ice fields for another mode",
            declaration="config_land_ice_flux_mode = 'off' | 'pressure_only' | 'standalone' | 'coupled'")
    # the opt-ins' values are checked under every mode and formulation, so a
    # typo is refused everywhere and not only where its branch reads it
    isomip_salinity_corrected(configs)
    hj_transfer_velocity_corrected(configs)
    hj99_advdiff_runs(configs)
    if not fluxes_on(configs):
        return
    formulation = _config(configs, "config_land_ice_flux_formulation")
    if formulation not in FORMULATIONS:
        raise ConfigurationRefusal(
            knob="config_land_ice_flux_formulation", value=formulation,
            reason="v8.4.2 stops on a formulation other than 'ISOMIP', 'Jenkins' or 'HollandJenkins'",
            declaration="config_land_ice_flux_formulation = 'ISOMIP' | 'Jenkins' | 'HollandJenkins'")
    if advdiff_on(configs) and not hj99_advdiff_runs(configs):
        raise ConfigurationRefusal(
            knob="config_land_ice_flux_useHollandJenkinsAdvDiff", value=True,
            reason="v8.4.2's build_arrays looks its freezing scratch fields up under names its Registry does not "
                   f"declare and dereferences the null fields (exact mode); {HJ99_ADVDIFF_KEY} = 'run' (correct "
                   "mode) runs it",
            declaration=f"config_land_ice_flux_useHollandJenkinsAdvDiff = .false., or {HJ99_ADVDIFF_KEY} = 'run'")


def advdiff_on(configs: dict) -> bool:
    """Whether ``build_arrays`` reaches ``compute_HJ99_melt_fluxes``: 'standalone'
    with the Jenkins or HollandJenkins formulation and the switch on."""
    return (mode(configs) == "standalone"
            and _config(configs, "config_land_ice_flux_formulation") in ("Jenkins", "HollandJenkins")
            and bool(_config(configs, "config_land_ice_flux_useHollandJenkinsAdvDiff")))


def _named_option(configs: dict, key: str, values: tuple[str, str], reason: str):
    value = quirk_corrections.option(configs, key)
    if value not in values:
        raise ConfigurationRefusal(knob=key, value=value, reason=reason,
                                   declaration=f"{key} = " + " | ".join(repr(v) for v in values))
    return value


def hj_transfer_velocity_corrected(configs: dict) -> bool:
    """The corrected HollandJenkins transfer velocity (``woof_land_ice_hj_transfer_velocity``).

    v8.4.2 sets ``landIceTracerTransferVelocities`` to ``1/(Gamma_turb + 12.5 *
    Pr**(2/3) - 6)`` (and Sc for salt): Holland and Jenkins (1999) (14)-(16)
    without their numerator, the friction velocity, so a dimensionless
    coefficient stands where ``compute_melt_fluxes`` takes a velocity (m/s),
    about 1/u* (some 100 times) too large. 'v842' (exact mode) keeps it word
    for word; 'friction_velocity' (correct mode) is ``u*/(Gamma_turb +
    Gamma_mole)``.
    """
    return _named_option(configs, HJ_TRANSFER_VELOCITY_KEY, HJ_TRANSFER_VELOCITY_VALUES,
                         "the HollandJenkins transfer velocity is v8.4.2's bare coefficient or u* times it"
                         ) == "friction_velocity"


def hj99_advdiff_runs(configs: dict) -> bool:
    """Whether ``config_land_ice_flux_useHollandJenkinsAdvDiff`` may run
    (``woof_land_ice_hj99_advdiff = 'run'``, correct mode); v8.4.2 cannot
    run it (its freezing scratch fields are looked up under undeclared names),
    so exact mode ('refuse') refuses it by name."""
    return _named_option(configs, HJ99_ADVDIFF_KEY, HJ99_ADVDIFF_VALUES,
                         "the Holland and Jenkins advection-diffusion fluxes are refused (v8.4.2 cannot run "
                         "them) or run with their scratch") == "run"


def isomip_salinity_corrected(configs: dict) -> bool:
    """The corrected ISOMIP freezing point, opt-in (``woof_land_ice_isomip_freezing_salinity``).

    v8.4.2's ``ocn_surface_land_ice_fluxes_build_arrays`` (ISOMIP) calls
    ``ocn_freezing_temperature`` with ``salinity =
    landIceBoundaryLayerTracers(indexBLT, iCell)``: the boundary layer's
    temperature where its salinity belongs (E3SM v3.2.0 carries the same
    line). The default keeps that, word for word. With
    ``woof_land_ice_isomip_freezing_salinity = 'boundary_layer_salinity'`` the
    freezing point is taken at ``indexBLS``, the boundary layer's salinity, as
    the ISOMIP formulation (Holland and Jenkins 1999's one-equation form)
    means; nothing else changes.
    """
    value = quirk_corrections.option(configs, "woof_land_ice_isomip_freezing_salinity")
    if value not in ("boundary_layer_temperature", "boundary_layer_salinity"):
        raise ConfigurationRefusal(
            knob="woof_land_ice_isomip_freezing_salinity", value=value,
            reason="the ISOMIP freezing point takes the boundary layer's temperature (v8.4.2) or its salinity",
            declaration="woof_land_ice_isomip_freezing_salinity = 'boundary_layer_temperature' | "
                        "'boundary_layer_salinity'")
    return value == "boundary_layer_salinity"


def two_level(configs: dict) -> tuple[str, ...]:
    """The land-ice state fields with two time levels under ``configs``."""
    m = mode(configs)
    return (TWO_LEVEL_FLUXES if m in ("standalone", "coupled") else ()) + (
        TWO_LEVEL_COUPLING if m == "coupled" else ())


def _cavity(configs: dict, real):
    import cupy as cp
    from .eos_v842 import _configs as eos_configs
    c = eos_configs({k: v for k, v in configs.items() if "freezing_temperature" in k})
    return cp.asarray(np.array([c[f"config_land_ice_cavity_freezing_temperature_{n}"] for n in _FREEZING],
                               dtype=real))


def input_fields(*, mesh: dict, state: dict, tracers: dict, diagnostics: dict, forcing: dict,
                 configs: dict) -> None:
    """The flux part of ``ocn_compute_land_ice_flux_input_fields`` ('standalone',
    'coupled'), in place on ``diagnostics``; the land-ice mask is the caller's.

    ``state`` holds the time level's ``normalVelocity`` and ``layerThickness``;
    ``tracers`` its ``activeTracers`` with their indices; ``mesh`` the counts,
    ``cellsOnEdge``, ``cellsOnCell``, ``nEdgesOnCell``, ``maxLevelCell`` and
    ``cellMask`` (and ``fCell`` for 'HollandJenkins').
    """
    import cupy as cp
    if not fluxes_on(configs):
        return
    check_config(configs)
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    i32 = np.int32
    m, d, f = mesh, diagnostics, forcing
    nl = int(m["nVertLevels"])
    n_cells, n_edges = int(m["nCells"]), int(m["nEdges"])
    me = int(m["cellsOnCell"].shape[1])
    act = tracers["activeTracers"]
    rho_sw = real(_config(configs, "config_density0"))
    coeff = real(_config(configs, "config_land_ice_flux_topDragCoeff"))
    _launch(precision, "ocn_li_top_drag_v842", n_edges, (
        d["topDrag"], d["kineticEnergyCell"], f["landIceFraction"], state["normalVelocity"], m["cellsOnEdge"],
        i32(n_edges), i32(nl), rho_sw, coeff))
    _launch(precision, "ocn_li_friction_v842", n_cells, (
        d["topDragMagnitude"], d["landIceFrictionVelocity"], d["kineticEnergyCell"], f["landIceFraction"],
        i32(n_cells), i32(nl), rho_sw, coeff, real(_config(configs, "config_land_ice_flux_rms_tidal_velocity"))))
    # the scratch fields hold every cell and the missing one (zero: its weight is cellMask's 0)
    bl_t = cp.zeros(n_cells + 1, dtype=real)
    bl_s = cp.zeros(n_cells + 1, dtype=real)
    _launch(precision, "ocn_li_boundary_layer_v842", n_cells, (
        bl_t, bl_s, h, act, m["maxLevelCell"], i32(n_cells), i32(nl), i32(act.shape[2]),
        i32(tracers["index_temperature"]), i32(tracers["index_salinity"]),
        real(_config(configs, "config_land_ice_flux_boundaryLayerThickness"))))
    _launch(precision, "ocn_li_boundary_layer_tracers_v842", n_cells, (
        d["landIceBoundaryLayerTracers"], bl_t, bl_s, m["cellsOnCell"], m["nEdgesOnCell"], m["cellMask"],
        i32(n_cells), i32(nl), i32(me), i32(d["index_landIceBoundaryLayerTemperature"]),
        i32(d["index_landIceBoundaryLayerSalinity"]),
        real(_config(configs, "config_land_ice_flux_boundaryLayerNeighborWeight"))))
    formulation = _config(configs, "config_land_ice_flux_formulation")
    if formulation == "Jenkins":
        _launch(precision, "ocn_li_jenkins_transfer_v842", n_cells, (
            d["landIceTracerTransferVelocities"], d["landIceFrictionVelocity"], i32(n_cells),
            i32(d["index_landIceHeatTransferVelocity"]), i32(d["index_landIceSaltTransferVelocity"]),
            real(_config(configs, "config_land_ice_flux_jenkins_heat_transfer_coefficient")),
            real(_config(configs, "config_land_ice_flux_jenkins_salt_transfer_coefficient"))))
    elif formulation == "HollandJenkins":
        if m.get("fCell") is None:
            raise ConfigurationRefusal(
                knob="config_land_ice_flux_formulation", value=formulation,
                reason="the Holland and Jenkins transfer velocities read the mesh's fCell, which this mesh pool "
                       "does not carry",
                declaration="a mesh pool with fCell, or config_land_ice_flux_formulation = 'ISOMIP' | 'Jenkins'")
        _launch(precision, "ocn_li_holland_jenkins_transfer_v842", n_cells, (
            d["landIceTracerTransferVelocities"], d["landIceFrictionVelocity"], m["fCell"], i32(n_cells),
            i32(d["index_landIceHeatTransferVelocity"]), i32(d["index_landIceSaltTransferVelocity"]),
            i32(hj_transfer_velocity_corrected(configs))))
    _launch(precision, "ocn_li_attenuation_v842", n_cells, (
        d["surfaceFluxAttenuationCoefficient"], f["landIceMask"], i32(n_cells),
        real(_config(configs, "config_land_ice_flux_attenuation_coefficient"))))


def build_arrays(*, dt: float, mesh: dict, state: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_build_arrays`` ('standalone' only), in place.

    ``state`` holds ``accumulatedLandIceMass`` and ``accumulatedLandIceHeat``
    at both levels (``NAME``, ``NAME@2``); ``diagnostics`` the boundary-layer
    tracers and transfer velocities with their indices; ``forcing`` the
    land-ice pressure, fraction and mask, the interface tracers (with their
    indices) and the three fluxes (written), and ``landIceSurfaceTemperature``
    under ``config_land_ice_flux_useHollandJenkinsAdvDiff``. ``dt`` is the
    clock's step. A Holland and Jenkins (1999) interface salinity that is not
    positive raises :class:`~woof.hex.errors.MpasPortError` where v8.4.2 logs
    MPAS_LOG_CRIT and stops.
    """
    import cupy as cp
    if mode(configs) != "standalone":
        return
    check_config(configs)
    d, f, st = diagnostics, forcing, state
    precision = _precision_of(f["landIceFreshwaterFlux"])
    real = PRECISIONS[precision]
    i32 = np.int32
    n = int(mesh["nCellsSolve"])
    params = cp.asarray(np.array([
        _config(configs, "config_density0"), CP_SW, LATENT_HEAT_FUSION_MKS,
        _config(configs, "config_land_ice_flux_ISOMIP_gammaT"), _config(configs, "config_land_ice_flux_cp_ice"),
        RHO_FW], dtype=real))
    cavity = _cavity(configs, real)
    fluxes = (f["landIceInterfaceTracers"], f["landIceFreshwaterFlux"], f["landIceHeatFlux"], f["heatFluxToLandIce"])
    if _config(configs, "config_land_ice_flux_formulation") == "ISOMIP":
        _launch(precision, "ocn_li_isomip_v842", n, (
            *fluxes, d["landIceBoundaryLayerTracers"], f["landIcePressure"], f["landIceFraction"], f["landIceMask"],
            params, cavity, i32(n), i32(d["index_landIceBoundaryLayerTemperature"]),
            i32(f["index_landIceInterfaceTemperature"]),
            i32(d["index_landIceBoundaryLayer" + ("Salinity" if isomip_salinity_corrected(configs)
                                                  else "Temperature")])))
    elif advdiff_on(configs):
        if f.get("landIceSurfaceTemperature") is None:
            raise ConfigurationRefusal(
                knob="config_land_ice_flux_useHollandJenkinsAdvDiff", value=True,
                reason="compute_HJ99_melt_fluxes reads landIceSurfaceTemperature, which this forcing pool does not "
                       "carry", declaration="a forcing pool with landIceSurfaceTemperature")
        bad = cp.zeros(1, dtype=np.int32)
        _launch(precision, "ocn_li_hj99_melt_v842", n, (
            *fluxes, bad, d["landIceBoundaryLayerTracers"], d["landIceTracerTransferVelocities"],
            f["landIcePressure"], f["landIceSurfaceTemperature"], f["landIceFraction"], f["landIceMask"], params,
            cavity, i32(n), i32(d["index_landIceBoundaryLayerTemperature"]),
            i32(d["index_landIceBoundaryLayerSalinity"]), i32(d["index_landIceHeatTransferVelocity"]),
            i32(d["index_landIceSaltTransferVelocity"]), i32(f["index_landIceInterfaceTemperature"]),
            i32(f["index_landIceInterfaceSalinity"])))
        if n > 0 and int(bad.get()[0]):
            raise MpasPortError("compute_HJ99_melt_fluxes: interfaceSalinity is negative (v8.4.2 logs "
                                "MPAS_LOG_CRIT and stops): a boundary-layer salinity at or below zero under land ice")
    else:
        _launch(precision, "ocn_li_jenkins_melt_v842", n, (
            *fluxes, d["landIceBoundaryLayerTracers"], d["landIceTracerTransferVelocities"], f["landIcePressure"],
            f["landIceFraction"], f["landIceMask"], params, cavity, i32(n),
            i32(d["index_landIceBoundaryLayerTemperature"]), i32(d["index_landIceBoundaryLayerSalinity"]),
            i32(d["index_landIceHeatTransferVelocity"]), i32(d["index_landIceSaltTransferVelocity"]),
            i32(f["index_landIceInterfaceTemperature"]), i32(f["index_landIceInterfaceSalinity"])))
    _launch(precision, "ocn_li_accumulate_v842", n, (
        st["accumulatedLandIceMass@2"], st["accumulatedLandIceHeat@2"], st["accumulatedLandIceMass"],
        st["accumulatedLandIceHeat"], f["landIceFreshwaterFlux"], f["heatFluxToLandIce"], i32(n), real(dt)))


def thick_tend(*, forcing: dict, surface_thickness_flux, n_cells: int, configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_thick``: the land-ice freshwater flux added
    into ``surface_thickness_flux`` over cells 1..``n_cells`` (the mesh's nCells)."""
    if not fluxes_on(configs):
        return
    precision = _precision_of(surface_thickness_flux)
    real = PRECISIONS[precision]
    _launch(precision, "ocn_li_thick_v842", n_cells, (
        surface_thickness_flux, forcing["landIceFreshwaterFlux"], np.int32(n_cells),
        real(_config(configs, "config_density0"))))


def vel_tend(*, diagnostics: dict, surface_stress, surface_stress_magnitude, n_edges: int, n_cells: int,
             configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_vel``: the top drag added into the surface
    stress (edges 1..``n_edges``) and its magnitude (cells 1..``n_cells``)."""
    if not fluxes_on(configs):
        return
    precision = _precision_of(surface_stress)
    _launch(precision, "ocn_li_vel_edges_v842", n_edges, (surface_stress, diagnostics["topDrag"], np.int32(n_edges)))
    _launch(precision, "ocn_li_vel_cells_v842", n_cells, (
        surface_stress_magnitude, diagnostics["topDragMagnitude"], np.int32(n_cells)))


def tracers_tend(*, forcing: dict, tracers_surface_flux, n_cells: int, configs: dict) -> None:
    """``ocn_surface_land_ice_fluxes_tracers`` for ``activeTracers``: the land-ice
    heat flux added into the first tracer's surface flux, cells 1..``n_cells``."""
    if not fluxes_on(configs):
        return
    precision = _precision_of(tracers_surface_flux)
    real = PRECISIONS[precision]
    _launch(precision, "ocn_li_tracers_v842", n_cells, (
        tracers_surface_flux, forcing["landIceHeatFlux"], np.int32(n_cells), np.int32(tracers_surface_flux.shape[1]),
        real(_config(configs, "config_density0")), real(CP_SW)))


def effective_density_update(*, mesh: dict, forcing: dict, state: dict, configs: dict) -> None:
    """``ocn_effective_density_in_land_ice_update`` ('coupled' only): level 2's
    ``effectiveDensityInLandIce`` from level 2's ``ssh`` and level 1's density."""
    import cupy as cp
    if mode(configs) != "coupled":
        return
    m, st = mesh, state
    cur = st["effectiveDensityInLandIce"]
    precision = _precision_of(cur)
    i32 = np.int32
    n_cells, nl = int(m["nCells"]), int(m["nVertLevels"])
    scratch = cp.zeros(n_cells + 1, dtype=PRECISIONS[precision])
    _launch(precision, "ocn_li_effective_density_scratch_v842", n_cells, (
        scratch, forcing["landIcePressure"], st["ssh@2"], cur, forcing["landIceMask"], i32(n_cells)))
    _launch(precision, "ocn_li_effective_density_v842", n_cells, (
        st["effectiveDensityInLandIce@2"], scratch, m["cellsOnCell"], m["nEdgesOnCell"], m["cellMask"], i32(n_cells),
        i32(nl), i32(m["cellsOnCell"].shape[1])))


def coupled_means(*, diagnostics: dict, forcing: dict, effective_density, n_cells: int, n_accumulated: int,
                  configs: dict) -> None:
    """The land-ice part of ``ocn_time_average_coupled_accumulate`` ('coupled'
    only): the running means over cells 1..``n_cells`` before the count moves."""
    if mode(configs) != "coupled":
        return
    precision = _precision_of(effective_density)
    _launch(precision, "ocn_li_coupled_means_v842", n_cells, (
        forcing["avgLandIceBoundaryLayerTracers"], forcing["avgLandIceTracerTransferVelocities"],
        forcing["avgEffectiveDensityInLandIce"], diagnostics["landIceBoundaryLayerTracers"],
        diagnostics["landIceTracerTransferVelocities"], effective_density, np.int32(n_cells),
        np.int32(n_accumulated)))
