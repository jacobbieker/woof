"""MPAS-Ocean v8.4.2: ``ocn_tend_tracer`` on the GPU.

:func:`tend_tracer` is ``ocn_tend_tracer`` (``mpas_ocn_tendency.F``) on one
block, for every tracer group it carries (``activeTracers`` and
``debugTracers``, in the Registry's order) whose ``config_use_<group>`` is on,
in the Fortran's order:

1. the thickness flux ``normalTransportVelocity * layerThicknessEdge``;
2. per group, the tendency and surface flux zeroed, then the bulk forcing
   (``ocn_surface_bulk_forcing_active_tracers``, with the bulk thickness flux
   and ``ocn_freezing_temperature`` when ``config_use_bulk_thickness_flux``;
   another group's runoff and removed fluxes are zeroed only), the surface
   restoring (``config_use_<group>_surface_restoring``,
   ``ocn_tracer_surface_restoring_compute``, with the active tracers'
   monthly salinity restoring at ``config_salinity_restoring_constant_piston_velocity``, the
   salinity's restoring value then the clipped climatology-less-SSS difference
   ``ocn_get_surfaceSalinityData`` fills, which the caller passes)
   and the land-ice heat flux ('standalone', 'coupled';
   :func:`~woof.hex.mpas_ocean.land_ice_v842.tracers_tend`);
3. the interior restoring, the exponential decay, the ideal-age forcing (the
   tracers masked in place, then the tendency) and the TTD forcing (the top
   layer set to the mask) under ``config_use_<group>_interior_restoring``,
   ``_exponential_decay``, ``_idealAge_forcing`` and ``_ttd_forcing``;
4. advection (:mod:`~woof.hex.mpas_ocean.tracer_advection_v842`) and
   horizontal mixing (:mod:`~woof.hex.mpas_ocean.tracer_hmix_v842`, with
   Redi's isoneutral mixing under ``config_use_standardGM`` on the slopes
   GM left in the diagnostics);
5. the surface flux into the column (``ocn_tracer_surface_flux_tend``, with
   the runoff flux);
6. for the active tracers, short-wave absorption (``config_sw_absorption_type``
   'jerlov', or 'ohlmann00': ``ocn_tracer_short_wave_absorption_variable_tend``
   on swForcing's ``chlorophyllData``, ``zenithAngle`` and
   ``clearSkyRadiation``) or none, and the active-tracer budgets
   (``config_compute_active_tracer_budgets``);
7. under ``config_use_cvmix_kpp``, ``ocn_compute_KPP_input_fields`` (the
   non-local surface fluxes, the surface buoyancy forcing, the surface
   stress magnitude and the friction velocity, after the equation of state
   at the surface-displaced type) and, unless
   ``config_cvmix_kpp_nonlocal_with_implicit_mix``, KPP's non-local tracer
   flux (``ocn_tracer_nonlocalflux_tend``, off under
   ``config_disable_tr_nonlocalflux``; another group's on its own surface
   flux) with its budget;
8. frazil (``ocn_frazil_forcing_tracers``,
   :func:`~woof.hex.mpas_ocean.frazil_v842.active_tracers_tend`) under
   ``config_use_frazil_ice_formation``.

The kernels (``tend_tracer_v842.cu`` and those of the modules above) are held
word for word to the v8.4.2 routines, ``mpas_ocn_tendency.F`` compiled
verbatim with the real tracer modules, with gfortran ``-O0 -ffp-contract=off``
at RKIND 4 and 8 (``tools/mpas_ocean_oracle/run_tend_tracer.F90``,
``tests/test_mpas_ocean_tend_tracer_parity.py`` and
``tests/test_mpas_ocean_tracer_forcing_parity.py``).

The pools are dicts of device arrays named as in MPAS (``mesh``, ``state``,
``tracers``, ``tracersTend``, ``tracersSurfaceFlux``, ``diagnostics``,
``forcing``), with MPAS's missing-neighbour element; dimensions are host
integers, a field whose package is off is ``None``. The restoring, decay,
ideal-age and TTD fields (MPAS's ``tracersSurfaceRestoringFields``, ...,
``tracersTTDFields``: ``<group>PistonVelocity``, ``<group>SurfaceRestoringValue``,
``<group>InteriorRestoringRate``/``Value``, ``<group>ExponentialDecayRate``,
``<group>IdealAgeMask``, ``<group>TTDMask``) are read from the forcing pool.
ohlmann00's swForcing fields are ``sw_forcing``'s, else the forcing pool's;
their monthly observations' interpolation (``ocn_get_shortWaveData``,
``MPAS_forcing``) is the caller's.

v8.4.2's quirks, kept word for word in exact mode, corrected by default
(:mod:`woof.quirk_corrections`):

* ``ocn_tracer_exponential_decay_compute`` takes ``exp(-rate)`` as the decay
  rate: a tracer decays at about 1/s whatever its rate (in s^-1). With
  ``woof_exponential_decay = 'rate'`` the tendency is ``-h * tracer * rate``.
* ``ocn_tracer_ideal_age_compute`` multiplies the tracers by the mask at every
  level, so a masked cell's whole column is reset; the Registry and the
  tendency's comment reset the top layer. ``woof_ideal_age_mask = 'surface'``
  masks the top layer only.
Refused by name, as not ported: the ecosystem, DMS and MacroMolecules groups
(and any other but the two above). Short-wave absorption without the bulk
forcing raises, as v8.4.2's init aborts.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof.hex.errors import ConfigurationRefusal

from . import eos_v842, frazil_v842, land_ice_v842, tracer_advection_v842, tracer_hmix_v842
from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SOURCE_FILES = (
    "src/core_ocean/shared/mpas_ocn_tendency.F:363-893",
    "src/core_ocean/shared/mpas_ocn_surface_bulk_forcing.F:355-500",
    "src/core_ocean/shared/mpas_ocn_tracer_surface_flux_to_tend.F",
    "src/core_ocean/shared/mpas_ocn_tracer_short_wave_absorption.F",
    "src/core_ocean/shared/mpas_ocn_tracer_short_wave_absorption_jerlov.F",
    "src/core_ocean/shared/mpas_ocn_tracer_short_wave_absorption_variable.F:73-196,384-471",
    "src/core_ocean/shared/mpas_ocn_tracer_surface_restoring.F",
    "src/core_ocean/shared/mpas_ocn_tracer_interior_restoring.F",
    "src/core_ocean/shared/mpas_ocn_tracer_exponential_decay.F",
    "src/core_ocean/shared/mpas_ocn_tracer_ideal_age.F",
    "src/core_ocean/shared/mpas_ocn_tracer_TTD.F",
    "src/core_ocean/shared/mpas_ocn_diagnostics.F:1328-1526",
    "src/core_ocean/shared/mpas_ocn_tracer_nonlocalflux.F",
)
MODULE_OPTIONS = COMPILE_OPTIONS
MATH_HEADERS = {"r4": ("glibc_flt32.cuh",), "r8": ("glibc_flt64.cuh",)}
#: ocn_tracer_short_wave_absorption_jerlov's water types: (rfac, depth1, depth2)
JERLOV = ((0.58, 0.35, 23.0), (0.62, 0.60, 20.0), (0.67, 1.00, 17.0), (0.77, 1.50, 14.0), (0.78, 1.40, 7.90))
CP_SW = 3.996e3
#: mpas_constants' gravity
GRAVITY = 9.80616
#: the tracer groups this port carries, in v8.4.2's Registry order (Registry_tracers.xml)
GROUPS = ("activeTracers", "debugTracers")
#: v8.4.2's other groups, refused by name
UNPORTED_GROUPS = ("ecosysTracers", "DMSTracers", "MacroMoleculesTracers")
#: swForcing's fields ohlmann00 reads
SW_FORCING_FIELDS = ("chlorophyllData", "zenithAngle", "clearSkyRadiation")
#: the monthly salinity restoring's Registry default (config_salinity_restoring_constant_piston_velocity)
SALINITY_RESTORING_PISTON_VELOCITY = 1.585e-5
_BLOCK = 128


def module_source(precision: str = "r4") -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    math = "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS[precision])
    body = files("woof.hex.mpas_ocean").joinpath("tend_tracer_v842.cu").read_text(encoding="utf-8")
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + math + "\n" + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None, f"ocn_tend_tracer_v842_{precision}.cu")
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


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def check_config(configs: dict, groups=("activeTracers",)) -> None:
    """Refuse, by name, what this port does not carry or v8.4.2 cannot run."""
    for group in groups:
        if group not in GROUPS:
            _refuse("tracer group", group, "only the active and debug tracers' tendencies are ported",
                    "the tracers pool holds activeTracers and debugTracers alone")
    for group in UNPORTED_GROUPS:
        if configs.get(f"config_use_{group}", False):
            _refuse(f"config_use_{group}", True, "the tracer group is not ported", f"config_use_{group} = .false.")
    land_ice_v842.check_config(configs)
    sw = configs.get("config_sw_absorption_type", "none")
    if sw not in ("none", "jerlov", "ohlmann00"):
        _refuse("config_sw_absorption_type", sw, "v8.4.2 aborts on any other value",
                "config_sw_absorption_type = 'none' | 'jerlov' | 'ohlmann00'")
    if sw != "none" and not configs.get("config_use_activeTracers_surface_bulk_forcing", False):
        raise ValueError("short-wave absorption is on with the bulk forcing off (v8.4.2's init aborts): set "
                         "config_sw_absorption_type to 'none' or enable activeTracers_surface_bulk_forcing")
    if not 1 <= int(configs.get("config_jerlov_water_type", 3)) <= 5:
        raise ValueError("config_jerlov_water_type must lie within 1..5")
    for group in GROUPS:
        if configs.get(f"config_use_{group}_exponential_decay", False):
            exponential_decay_rate(configs)
        if configs.get(f"config_use_{group}_idealAge_forcing", False):
            ideal_age_surface_only(configs)
    tracer_advection_v842.check_config(configs)
    tracer_hmix_v842.check_config(configs)


def _correction(configs: dict, key: str, exact: str, corrected: str, what: str) -> bool:
    from woof import quirk_corrections
    value = quirk_corrections.option(configs, key)
    if value not in (exact, corrected):
        _refuse(key, value, what, f"{key} = '{exact}' | '{corrected}'")
    return value == corrected


def exponential_decay_rate(configs: dict) -> bool:
    """``woof_exponential_decay``: True when the decay tendency is ``-h * tracer * rate``
    ('rate', the correct-mode default), False for v8.4.2's ``-h * tracer * exp(-rate)`` ('v842')."""
    return _correction(configs, "woof_exponential_decay", "v842", "rate",
                       "the exponential decay takes exp(-rate) as v8.4.2 does or the rate itself")


def ideal_age_surface_only(configs: dict) -> bool:
    """``woof_ideal_age_mask``: True when the ideal-age mask resets the top layer only
    ('surface', the correct-mode default), False for v8.4.2's every level ('v842')."""
    return _correction(configs, "woof_ideal_age_mask", "v842", "surface",
                       "the ideal-age mask multiplies every level as v8.4.2 does or the top layer only")


def kpp_surface_flux_current_level(configs: dict) -> bool:
    """FQ14 (``woof_kpp_surface_flux_time_level``): True when ``ocn_compute_KPP_input_fields``
    reads the active tracers at the current time level, False when it reads time level 1.

    v8.4.2 (mpas_ocn_diagnostics.F:1429) fetches ``activeTracers`` at time
    level 1 whatever ``timeLevelIn`` is, so with the split step's second
    stage the non-local surface fluxes' ``fracAbsorbed*surfaceThicknessFlux*T/S``
    terms use the start-of-step surface T/S while alpha/beta use the iterate.
    ``'level1'`` keeps that word for word (exact mode); ``'current'`` (the
    correct-mode default) reads the current level.
    """
    from woof import quirk_corrections
    value = quirk_corrections.option(configs, "woof_kpp_surface_flux_time_level")
    if value not in ("level1", "current"):
        _refuse("woof_kpp_surface_flux_time_level", value,
                "KPP's surface fluxes read the active tracers at time level 1 as v8.4.2 does, or at the current level",
                "woof_kpp_surface_flux_time_level = 'level1' | 'current'")
    return value == "current"


def tend_tracer(*, dt: float, mesh: dict, state: dict, tracers: dict, tracers_tend: dict,
                tracers_surface_flux: dict, diagnostics: dict, forcing: dict, configs: dict,
                tracers_level1: dict | None = None, sw_forcing: dict | None = None,
                active_only: bool = False) -> None:
    """``ocn_tend_tracer`` for the groups ``tracers`` holds (``activeTracers`` and
    ``debugTracers``; the active ones alone with ``active_only``, the
    Fortran's ``activeTracersOnlyIn``), in place on ``tracers_tend``,
    ``tracers_surface_flux``, the forcing's penetrative flux and the budgets,
    and, under the ideal-age and TTD forcing, on the tracers themselves.

    With ``config_use_cvmix_kpp``, ``ocn_compute_KPP_input_fields`` reads
    ``tracers_level1`` (time level 1's tracers, required then; a call with
    one time level passes ``tracers`` again) for its surface fluxes, as the
    Fortran does, and ``tracers`` for its equation of state; with
    ``woof_kpp_surface_flux_time_level = 'current'`` (FQ14, the correct-mode
    default) the surface fluxes read ``tracers`` too and ``tracers_level1`` is
    not needed. As in v8.4.2
    this runs whether or not ``config_use_cvmix`` is on: without CVMix
    nothing builds ``vertNonLocalFlux``, and the flux applied is whatever the
    diagnostics pool holds (word-exact; QUIRKS). The input fields are
    computed again for each group, as the Fortran's loop does."""
    import cupy as cp
    groups = [g for g in GROUPS if tracers.get(g) is not None and (not active_only or g == "activeTracers")]
    check_config(configs, groups=tuple(g for g in tracers if g.endswith("Tracers") and tracers[g] is not None))
    kpp_current = bool(configs.get("config_use_cvmix_kpp", False)) and kpp_surface_flux_current_level(configs)
    if configs.get("config_use_cvmix_kpp", False) and not kpp_current and tracers_level1 is None:
        raise TypeError("tend_tracer: config_use_cvmix_kpp reads time level 1's tracers; pass tracers_level1 "
                        "(the same tracers for a call with one time level)")
    if configs.get("config_disable_tr_all_tend", False):
        return
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    i32 = np.int32
    nl = int(mesh["nVertLevels"])
    n_cells, n_edges = int(mesh["nCells"]), int(mesh["nEdges"])
    cells = [int(x) for x in mesh["nCellsArray"]]
    it, isal = int(tracers["index_temperature"]), int(tracers["index_salinity"])
    budgets = bool(configs.get("config_compute_active_tracer_budgets", False))
    d, f = diagnostics, forcing

    thickness_flux = cp.empty_like(d["normalTransportVelocity"])
    _launch(precision, "ocn_tt_thickness_flux_v842", (n_edges + 1) * nl, (
        thickness_flux, d["normalTransportVelocity"], d["layerThicknessEdge"], i32((n_edges + 1) * nl)))
    # the loop's extent is the mesh's nEdges; the missing edge's row follows
    # the same product (MPAS's scratch field holds it uninitialised)
    rho_sw = real(configs["config_density0"])
    hflux = real(1.0) / (rho_sw * real(CP_SW))
    for name in groups:
        if not configs.get(f"config_use_{name}", name == "activeTracers"):
            continue
        active = name == "activeTracers"
        use = lambda switch: bool(configs.get(f"config_use_{name}_{switch}", False))  # noqa: E731
        group = tracers[name]
        tend = tracers_tend[f"{name}Tend"]
        flux = tracers_surface_flux[f"{name}SurfaceFlux"]
        runoff = tracers_surface_flux.get(f"{name}SurfaceFluxRunoff")
        removed = tracers_surface_flux.get(f"{name}SurfaceFluxRemoved")
        nt = group.shape[2]
        tend[:n_cells] = 0
        flux[:n_cells] = 0
        if use("surface_bulk_forcing"):
            runoff[:n_cells] = 0
            removed[:n_cells] = 0
        if active and use("surface_bulk_forcing"):
            c = eos_v842._configs(configs)
            freeze = [real(c[f"config_open_ocean_freezing_temperature_{x}"])
                      for x in ("coeff_0", "coeff_S", "coeff_p", "coeff_pS", "reference_pressure")]
            names = ("latentHeatFlux", "sensibleHeatFlux", "longWaveHeatFluxUp", "longWaveHeatFluxDown",
                     "seaIceHeatFlux", "rainFlux", "snowFlux", "shortWaveHeatFlux", "evaporationFlux",
                     "seaIceFreshWaterFlux", "seaIceSalinityFlux", "iceRunoffFlux", "riverRunoffFlux")
            _launch(precision, "ocn_tt_bulk_forcing_active_tracers_v842", cells[2], (
                flux, runoff, removed, f["penetrativeTemperatureFlux"], group, h, *(f[x] for x in names),
                i32(cells[2]), i32(nl), i32(nt), i32(it), i32(isal),
                i32(bool(configs.get("config_use_bulk_thickness_flux", False))), real(dt), hflux, real(1.0), rho_sw,
                *freeze))
            capture = f.get(BUDGET_CAPTURE)
            if capture is not None:   # WOOF-only, opt-in (X1's books): the top layer the bulk forcing read
                capture["top_tracers"] = group[:, 0, :].copy()
        if use("surface_restoring"):
            monthly = active and bool(configs.get("config_use_surface_salinity_monthly_restoring", False))
            _launch(precision, "ocn_tt_surface_restoring_v842", n_cells, (
                flux, group, _forcing_field(f, f"{name}PistonVelocity", name, "surface_restoring"),
                _forcing_field(f, f"{name}SurfaceRestoringValue", name, "surface_restoring"), i32(n_cells),
                i32(nl), i32(nt), i32(isal if monthly else 0),
                real(configs.get("config_salinity_restoring_constant_piston_velocity",
                                 SALINITY_RESTORING_PISTON_VELOCITY))))
        if active:
            land_ice_v842.tracers_tend(forcing=f, tracers_surface_flux=flux, n_cells=n_cells, configs=configs)
        mlc = mesh["maxLevelCell"]
        if use("interior_restoring"):
            _launch(precision, "ocn_tt_interior_restoring_v842", n_cells, (
                tend, group, _forcing_field(f, f"{name}InteriorRestoringRate", name, "interior_restoring"),
                _forcing_field(f, f"{name}InteriorRestoringValue", name, "interior_restoring"), h, mlc,
                i32(n_cells), i32(nl), i32(nt)))
        if use("exponential_decay"):
            _launch(precision, "ocn_tt_exponential_decay_v842", n_cells, (
                tend, group, _forcing_field(f, f"{name}ExponentialDecayRate", name, "exponential_decay"), h, mlc,
                i32(n_cells), i32(nl), i32(nt), i32(exponential_decay_rate(configs))))
        if use("idealAge_forcing"):
            _launch(precision, "ocn_tt_ideal_age_v842", n_cells, (
                group, tend, _forcing_field(f, f"{name}IdealAgeMask", name, "idealAge_forcing"), h, mlc,
                i32(n_cells), i32(nl), i32(nt), i32(ideal_age_surface_only(configs))))
        if use("ttd_forcing"):
            _launch(precision, "ocn_tt_ttd_v842", n_cells, (
                group, _forcing_field(f, f"{name}TTDMask", name, "ttd_forcing"), i32(n_cells), i32(nl), i32(nt)))
        tracer_advection_v842.tracer_advection_tend(
            tracers=group, normal_thickness_flux=thickness_flux, w=d["vertAleTransportTop"], layer_thickness=h,
            dt=dt, mesh=mesh, tend=tend, configs=configs,
            horizontal_budget=d.get("activeTracerHorizontalAdvectionTendency") if active else None,
            vertical_budget=d.get("activeTracerVerticalAdvectionTendency") if active else None)
        tracer_hmix_v842.tracer_hmix_tend(tracers=group, layer_thickness_edge=d["layerThicknessEdge"], mesh=mesh,
                                          tend=tend, configs=configs, diagnostics=d)
        if budgets and active:
            d["activeTracerSurfaceFluxTendency"][:n_cells] = tend[:n_cells]
        if not configs.get("config_disable_tr_sflux", False):
            for surface, fraction in ((flux, f["fractionAbsorbed"]), (runoff, f["fractionAbsorbedRunoff"])):
                _launch(precision, "ocn_tt_surface_flux_v842", cells[0], (
                    tend, surface, fraction, mlc, i32(cells[0]), i32(nl), i32(nt)))
        if active:
            _short_wave(precision=precision, configs=configs, mesh=mesh, layer_thickness=h, tend=tend,
                        diagnostics=d, forcing=f, sw_forcing=sw_forcing, budgets=budgets, index_temperature=it,
                        hflux=hflux)
        if configs.get("config_use_cvmix_kpp", False):
            _kpp_input_fields(precision=precision, mesh=mesh, layer_thickness=h, tracers=tracers,
                              tracers_level1=tracers if kpp_current else tracers_level1,
                              tracers_surface_flux=tracers_surface_flux, diagnostics=d, forcing=f, configs=configs)
            if not configs.get("config_cvmix_kpp_nonlocal_with_implicit_mix", False):
                if budgets and active:
                    d["activeTracerNonLocalTendency"][:n_cells] = tend[:n_cells]
                if not configs.get("config_disable_tr_nonlocalflux", False):
                    vnl = d["vertNonLocalFlux"]
                    surface = tracers_surface_flux["nonLocalSurfaceTracerFlux"] if active else flux
                    _launch(precision, "ocn_tt_nonlocal_flux_v842", cells[0], (
                        tend, vnl, surface, mlc, i32(cells[0]), i32(nl), i32(nt), i32(vnl.shape[-1])))
                if budgets and active:
                    nonlocal_tend = d["activeTracerNonLocalTendency"]
                    nonlocal_tend[:n_cells] = tend[:n_cells] - nonlocal_tend[:n_cells]
        if active:
            frazil_v842.active_tracers_tend(mesh=mesh, forcing=f, tend=tend, index_temperature=it,
                                            index_salinity=isal, configs=configs)


#: WOOF-only, opt-in: a dict under this key in the forcing pool receives, each call, the top layer's tracers the
#: bulk forcing read (``top_tracers``, (nCells, nTracers)) and the shortwave fraction left below each column's
#: bottom (``sw_bottom_fraction``, (nCellsArray(3),)); X1's books read them. Absent (the default): nothing is kept.
BUDGET_CAPTURE = "woof_budget_capture"


def _forcing_field(forcing: dict, field: str, group: str, switch: str):
    value = forcing.get(field)
    if value is None:
        knob = f"config_use_{group}_{switch}"
        _refuse(knob, True, f"it reads the forcing pool's {field}, which this caller does not pass",
                f"{knob} = .false., or {field} in the forcing pool")
    return value


def _short_wave(*, precision: str, configs: dict, mesh: dict, layer_thickness, tend, diagnostics: dict,
                forcing: dict, sw_forcing: dict | None, budgets: bool, index_temperature: int, hflux) -> None:
    """``ocn_tracer_short_wave_absorption_tend`` with the budget about it."""
    import cupy as cp
    real = PRECISIONS[precision]
    i32 = np.int32
    d, f, h, it = diagnostics, forcing, layer_thickness, index_temperature
    nl = int(mesh["nVertLevels"])
    n_cells = int(mesh["nCells"])
    n3 = int(mesh["nCellsArray"][2])
    nt = tend.shape[2]
    if budgets:
        sf = d["activeTracerSurfaceFluxTendency"]
        sf[:n_cells] = tend[:n_cells] - sf[:n_cells]
        d["temperatureShortWaveTendency"][:n_cells] = tend[:n_cells, :, it - 1]
    sw = configs.get("config_sw_absorption_type", "none")
    buoyancy_depth = real(abs(real(configs.get("config_surface_buoyancy_depth", 1.0))))
    if sw == "jerlov":
        rfac, depth1, depth2 = (real(x) for x in JERLOV[int(configs.get("config_jerlov_water_type", 3)) - 1])
        weights = cp.zeros((h.shape[0], nl + 1), dtype=real)
        _launch(precision, "ocn_tt_jerlov_v842", n3, (
            tend, d["penetrativeTemperatureFluxOBL"], weights, f["penetrativeTemperatureFlux"], h,
            mesh["maxLevelCell"], i32(n3), i32(nl), i32(nt), i32(it), rfac, depth1, depth2, buoyancy_depth))
    elif sw == "ohlmann00":
        source = sw_forcing if sw_forcing is not None else f
        fields = [source.get(name) for name in SW_FORCING_FIELDS]
        if any(x is None for x in fields):
            _refuse("config_sw_absorption_type", "ohlmann00",
                    "it reads swForcing's chlorophyllData, zenithAngle and clearSkyRadiation, which this caller "
                    "does not pass (their monthly interpolation, MPAS_forcing, is the caller's)",
                    "config_sw_absorption_type = 'none' | 'jerlov', or the swForcing fields passed")
        weights = cp.zeros((h.shape[0], nl + 1), dtype=real)
        _launch(precision, "ocn_tt_ohlmann_v842", n3, (
            tend, d["penetrativeTemperatureFluxOBL"], weights, f["penetrativeTemperatureFlux"], h, *fields,
            mesh["maxLevelCell"], i32(n3), i32(nl), i32(nt), i32(it), hflux, buoyancy_depth))
    capture = f.get(BUDGET_CAPTURE)
    if capture is not None:   # WOOF-only, opt-in (X1's books): the shortwave fraction that leaves the column's bottom
        if sw in ("jerlov", "ohlmann00"):
            top = mesh["maxLevelCell"][:n3].astype(np.int64)
            capture["sw_bottom_fraction"] = weights[cp.arange(n3), top].copy()
        else:   # 'none': the penetrating shortwave is never applied
            capture["sw_bottom_fraction"] = cp.ones(n3, dtype=real)
    if budgets:
        sw_tend = d["temperatureShortWaveTendency"]
        sw_tend[:n_cells] = tend[:n_cells, :, it - 1] - sw_tend[:n_cells]


def _kpp_input_fields(*, precision: str, mesh: dict, layer_thickness, tracers: dict, tracers_level1: dict,
                      tracers_surface_flux: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_compute_KPP_input_fields`` over ``nCellsArray(3)``: the equation
    of state at the surface-displaced type into scratch (with the in-situ
    coefficients), then the non-local surface fluxes, the surface buoyancy
    forcing, the surface stress magnitude and the friction velocity."""
    import cupy as cp
    real = PRECISIONS[precision]
    i32 = np.int32
    d, f = diagnostics, forcing
    nl = int(mesh["nVertLevels"])
    cells = [int(x) for x in mesh["nCellsArray"]]
    group = tracers["activeTracers"]
    nt = group.shape[2]
    it, isal = int(tracers["index_temperature"]), int(tracers["index_salinity"])
    shape = (group.shape[0], nl)
    density, alpha, beta = (cp.zeros(shape, dtype=real) for _ in range(3))
    eos_v842.equation_of_state_density(
        mesh={"maxLevelCell": mesh["maxLevelCell"], "refBottomDepth": mesh["refBottomDepth"]}, active_tracers=group,
        tracers_surface_value=d["tracersSurfaceValue"], index_temperature=it, index_salinity=isal, density=density,
        k_displaced=0, displacement_type="surfaceDisplaced", configs=configs, thermal_expansion_coeff=alpha,
        saline_contraction_coeff=beta, n_cells=cells[2])
    _launch(precision, "ocn_tt_kpp_input_fields_v842", cells[2], (
        tracers_surface_flux["nonLocalSurfaceTracerFlux"], d["surfaceBuoyancyForcing"], f["surfaceStressMagnitude"],
        d["surfaceFrictionVelocity"], tracers_surface_flux["activeTracersSurfaceFlux"],
        tracers_surface_flux["activeTracersSurfaceFluxRunoff"], f["penetrativeTemperatureFlux"],
        d["penetrativeTemperatureFluxOBL"], f["surfaceThicknessFlux"], tracers_level1["activeTracers"],
        layer_thickness, alpha, beta, f["surfaceStress"], mesh["areaCell"],
        mesh["dcEdge"], mesh["dvEdge"], mesh["nEdgesOnCell"], mesh["edgesOnCell"], i32(cells[2]), i32(nl), i32(nt),
        i32(mesh["edgesOnCell"].shape[1]), i32(tracers_surface_flux["index_temperatureSurfaceFlux"]),
        i32(tracers_surface_flux["index_salinitySurfaceFlux"]),
        real(configs.get("config_flux_attenuation_coefficient", 0.001)),
        real(configs.get("config_flux_attenuation_coefficient_runoff", 0.001)), real(GRAVITY),
        real(configs["config_density0"])))
