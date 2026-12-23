"""E3SM v3.2.0 MPAS-Ocean: CVMix's vertical mixing and KPP (RKIND 8).

:func:`coefs_build` is ``ocn_vmix_coefs_cvmix_build`` (E3SM's own
``mpas_ocn_vmix_cvmix.F`` and the CVMix commit its submodule names,
52aac958), :func:`mixing_inputs` ``ocn_compute_mixing_input_fields``
ahead of it, :func:`surface_layer` KPP's part of
``ocn_diagnostic_solve_surfaceLayer``. The kernels are v8.4.2's
(``../mpas_ocean/cvmix_v842.cu``) compiled with ``WOOF_E3SM_OCEAN``, and
``cvmix.cu``. Where E3SM differs from v8.4.2
(:mod:`woof.hex.mpas_ocean.cvmix_v842`):

* the background is a scheme, ``config_cvmix_background_scheme``: 'none',
  'constant', 'BryanLewis' (a profile in depth, the viscosity
  ``config_cvmix_prandtl_number`` times the diffusivity) or
  'latitude-dependent' (the diffusivity falls to zero over the 8 degrees south
  of ``config_cvmix_background_diffusion_max_latitude``, a signed latitude, and
  is at least 98 % of its full value south of those);
* KPP's surface layer means weigh each level by its thickness, and the bulk
  Richardson number's shear takes both velocity components;
* the Ekman limit (``config_cvmix_kpp_EkmanOBL``) acts under stable forcing
  off the equator only;
* the background is not added back inside the boundary layer, and 'MatchBoth'
  interpolates the interior mixing as Large et al. (1994) do;
  'ParabolicNonLocal' gives the non-local flux a parabola that starts at one;
* convection starts below the interface under the boundary layer;
* KPP's non-local surface fluxes take the runoff's salt and leave out its
  heat, and the friction velocity comes from ``surfaceStressMagnitude``.

E3SM reads the tracers of those surface fluxes at time level 1, as v8.4.2
does: ``woof_kpp_surface_flux_time_level = 'current'`` (correct mode) reads
the step's own.

E3SM takes the constant background back out of PP's shear mixing, which never
had it. So 'constant' loses its background wherever PP acts, and 'BryanLewis'
and 'latitude-dependent' can be left with a negative diffusivity:
``woof_e3sm_pp_background = 'keep'`` (correct mode) takes nothing out. The
diffusivity is then a sum of terms that are not negative, if 'BryanLewis'
itself is not (``bl1 >= bl2/2``, as by default).

Langmuir turbulence (off by default) enhances KPP's mixing
(``config_cvmix_kpp_langmuir_mixing_opt`` 'LWF16' or 'RWHGK16') and its
entrainment (``config_cvmix_kpp_langmuir_entrainment_opt`` 'LWF16', 'LF17' or
'RWHGK16'). ``config_cvmix_kpp_use_theory_wave`` takes the waves from
``windSpeed10m``, as a wind sea in equilibrium with it (Li et al. 2017).
``config_cvmix_kpp_use_active_wave`` (with ``config_use_active_wave``) takes
them from a wave model's Stokes drift in 3, 4 or 6 wavenumber partitions (Van
Roekel et al. 2012); exact mode then needs glibc's sin, cos, atan and atan2
(``WOOF_GLIBC239_LIBM64=1``). There are none under land ice or where sea ice
covers 5 %. E3SM's Langmuir number is zero without a friction velocity, which
makes 'LF17', 'RWHGK16' and the wave model's enhancement infinite or not a
number and can drop the boundary layer to the column's foot:
``woof_e3sm_langmuir_calm = 'no waves'`` (correct mode) gives such a cell none.

Refused by name: the enhanced diffusivity off (the pinned CVMix's words there are not those of the Apache-2.0-licensed
CVMix the port is taken under; NOTICE, PROVENANCE), and what E3SM itself
stops on.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof import quirk_corrections
from woof.core import glibc239_gpu
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import cvmix_v842, tend_tracer_v842
from woof.hex.mpas_ocean.tend_v842 import launch_options

from . import constants, land_ice

#: config_cvmix_background_scheme, as ocn_vmix_cvmix_init's cases
BACKGROUNDS = {
    **dict.fromkeys(("none", "None", "NONE"), "none"),
    **dict.fromkeys(("constant", "Constant", "CONSTANT"), "constant"),
    **dict.fromkeys(("bryanlewis", "bryanLewis", "BryanLewis", "BRYANLEWIS"), "BryanLewis"),
    **dict.fromkeys(("latitude-dependent", "latdep", "Latdep", "latdDep", "LatDep", "LATDEP"), "latitude-dependent"),
}
PP_KEY = "woof_e3sm_pp_background"
MATCHINGS = ("SimpleShapes", "MatchBoth", "ParabolicNonLocal")
#: ocn_stokes_drift_init's wavenumbers (1/m), by config_n_stokes_drift_wavenumber_partitions
WAVENUMBERS = {3: (0.04, 0.11, 0.3305), 4: (0.025, 0.08, 0.16, 0.35), 6: (0.01, 0.03, 0.06, 0.10, 0.20, 0.35)}
CALM_KEY = "woof_e3sm_langmuir_calm"
#: Langmuir turbulence's options as cvmix_v842.cu numbers them
WAVE_OPTIONS = {
    "config_cvmix_kpp_langmuir_mixing_opt": {"NONE": 0, "LWF16": 1, "RWHGK16": 2},
    "config_cvmix_kpp_langmuir_entrainment_opt": {"NONE": 0, "LWF16": 1, "RWHGK16": 2, "LF17": 3},
}
#: the fields of config_cvmix_kpp_use_theory_wave
THEORY_WAVE_FIELDS = ("windSpeed10m", "langmuirNumber")
#: config_use_active_wave's, and with them config_cvmix_kpp_use_active_wave's
STOKES_FIELDS = ("stokesDriftZonalWavenumber", "stokesDriftMeridionalWavenumber", "stokesDriftSurfaceZonal",
                 "stokesDriftSurfaceMeridional")
ACTIVE_WAVE_FIELDS = STOKES_FIELDS + ("significantWaveHeight", "windStressZonal", "windStressMeridional",
                                      "langmuirNumber")
#: KPP's own fields: what it reads, and what it leaves in the diagnostics
KPP_FIELDS = {
    "mesh": ("fCell",),
    "forcing": ("iceFraction", "penetrativeTemperatureFlux", "surfaceThicknessFluxRunoff"),
    "tracersSurfaceFlux": ("nonLocalSurfaceTracerFlux",),
    "diagnostics": ("boundaryLayerDepth", "boundaryLayerDepthSmooth", "indexBoundaryLayerDepth",
                    "bulkRichardsonNumber", "bulkRichardsonNumberBuoy", "bulkRichardsonNumberShear",
                    "surfaceBuoyancyForcing", "surfaceFrictionVelocity", "penetrativeTemperatureFluxOBL",
                    "tracersSurfaceLayerValue", "indexSurfaceLayerDepth"),
}
_BLOCK = 128


def on(configs: dict) -> bool:
    return bool(configs.get("config_use_cvmix", False))


def kpp_on(configs: dict) -> bool:
    return bool(configs.get("config_use_cvmix_kpp", False))


def theory_wave(configs: dict) -> bool:
    return kpp_on(configs) and bool(configs.get("config_cvmix_kpp_use_theory_wave", False))


def stokes_drift_on(configs: dict) -> bool:
    return on(configs) and bool(configs.get("config_use_active_wave", False))


def active_wave(configs: dict) -> bool:
    """Whether KPP takes a wave model's waves: E3SM tries the theory wave first."""
    return kpp_on(configs) and bool(configs.get("config_cvmix_kpp_use_active_wave", False)) and not theory_wave(configs)


def trig_kind(configs: dict) -> str:
    """The sin, cos, atan and atan2 the active wave compiles with; exact mode refuses all but glibc's."""
    kind = glibc239_gpu.route(corrected=quirk_corrections.all_on(configs))
    if kind is None:
        _refuse("config_cvmix_kpp_use_active_wave", True, "in exact mode it takes glibc's binary64 sin, cos, atan and "
                "atan2, which are LGPL and not in a default build" + glibc239_gpu.refusal_suffix(),
                f"{glibc239_gpu.VARIABLE}=1, or config_physics_mode = 'correct'")
    return kind


def _wave_option(configs: dict, knob: str) -> int:
    value = _text(configs, knob, "NONE")
    if value not in WAVE_OPTIONS[knob]:
        _refuse(knob, value, "E3SM stops: not an option", f"{knob} = " + " | ".join(map(repr, WAVE_OPTIONS[knob])))
    return WAVE_OPTIONS[knob][value]


def calm_has_no_waves(configs: dict) -> bool:
    """Whether the correction ``woof_e3sm_langmuir_calm`` is on."""
    value = str(quirk_corrections.option(configs, CALM_KEY)).strip()
    if value not in ("e3sm", "no waves"):
        _refuse(CALM_KEY, value, "not an option", f"{CALM_KEY} = 'e3sm' | 'no waves'")
    return value == "no waves"


def _text(configs: dict, knob: str, default: str) -> str:
    return str(configs.get(knob, default)).strip()


def _refuse(knob: str, value, reason: str, declaration: str) -> None:
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def check_config(configs: dict) -> None:
    """Refuse, by name, the CVMix options the lane does not carry or E3SM stops on."""
    if kpp_on(configs) and not on(configs):
        _refuse("config_use_cvmix_kpp", True, "E3SM never builds KPP's coefficients with config_use_cvmix off, "
                "though its tracer tendency still applies the non-local flux", "config_use_cvmix = .true. with KPP")
    if not on(configs):
        return
    for knob, what in cvmix_v842.NO_OP_OPTIONS.items():
        if configs.get(knob, False) and quirk_corrections.all_on(configs):
            _refuse(knob, True, f"E3SM only initialises {what}: turning it on changes nothing "
                    "(config_physics_mode = 'exact' keeps that)", f"{knob} = .false.")
    scheme = _text(configs, "config_cvmix_background_scheme", "constant")
    if scheme not in BACKGROUNDS:
        _refuse("config_cvmix_background_scheme", scheme,
                "E3SM stops: not a background scheme",
                "config_cvmix_background_scheme = 'none' | 'constant' | 'BryanLewis' | 'latitude-dependent'")
    keeps_pp_background(configs)
    shear = _text(configs, "config_cvmix_shear_mixing_scheme", "PP")
    if shear not in cvmix_v842.SHEAR_SCHEMES:
        _refuse("config_cvmix_shear_mixing_scheme", shear, "CVMix stops on a shear scheme other than PP or KPP",
                "config_cvmix_shear_mixing_scheme = 'PP' | 'KPP'")
    if configs.get("config_use_cvmix_shear", False) and shear == "PP" and BACKGROUNDS[scheme] == "none":
        _refuse("config_cvmix_background_scheme", scheme, "E3SM stops: PP shear mixing needs a background",
                "config_cvmix_background_scheme = 'constant' | 'BryanLewis' | 'latitude-dependent' with PP shear mixing")
    if configs.get("config_use_cvmix_convection", False) and not configs.get(
            "config_cvmix_convective_basedOnBVF", True):
        _refuse("config_cvmix_convective_basedOnBVF", False,
                "E3SM stops on convection not based on the Brunt-Vaisala frequency",
                "config_cvmix_convective_basedOnBVF = .true.")
    if configs.get("config_cvmix_kpp_use_active_wave", False) and not configs.get("config_use_active_wave", False):
        _refuse("config_cvmix_kpp_use_active_wave", True, "E3SM stops without config_use_active_wave",
                "config_use_active_wave = .true.")
    if configs.get("config_use_active_wave", False):
        partitions = configs.get("config_n_stokes_drift_wavenumber_partitions", 6)
        if partitions not in WAVENUMBERS:
            _refuse("config_n_stokes_drift_wavenumber_partitions", partitions, "E3SM stops: not a number of partitions",
                    "config_n_stokes_drift_wavenumber_partitions = 3 | 4 | 6")
    if not kpp_on(configs):
        return
    if not configs.get("config_cvmix_kpp_use_enhanced_diff", True):
        _refuse("config_cvmix_kpp_use_enhanced_diff", False,
                "E3SM's CVMix leaves the interface below the boundary layer at zero when the enhancement is off; the "
                "Apache-2.0-licensed CVMix this port is taken under keeps the interior value there",
                "config_cvmix_kpp_use_enhanced_diff = .true.")
    matching = _text(configs, "config_cvmix_kpp_matching", "SimpleShapes")
    if matching not in MATCHINGS:
        _refuse("config_cvmix_kpp_matching", matching, "E3SM stops: not a matching",
                "config_cvmix_kpp_matching = " + " | ".join(repr(k) for k in MATCHINGS))
    interp = _text(configs, "config_cvmix_kpp_interpolationOMLType", "quadratic")
    if interp not in cvmix_v842.INTERPOLATIONS:
        _refuse("config_cvmix_kpp_interpolationOMLType", interp, "CVMix stops on an interpolation it does not know",
                "config_cvmix_kpp_interpolationOMLType = 'linear' | 'quadratic' | 'cubic'")
    calm_has_no_waves(configs)
    for knob in WAVE_OPTIONS:
        if _wave_option(configs, knob) and not (theory_wave(configs) or active_wave(configs)):
            _refuse(knob, _text(configs, knob, "NONE"), "E3SM leaves the enhancement factor undefined without waves",
                    f"config_cvmix_kpp_use_theory_wave or config_cvmix_kpp_use_active_wave = .true., or {knob} = 'NONE'")
    if active_wave(configs):
        trig_kind(configs)
    extent = float(configs.get("config_cvmix_kpp_surface_layer_extent", 0.1))
    if not 0.0 < extent <= 1.0:
        _refuse("config_cvmix_kpp_surface_layer_extent", extent,
                "CVMix stops outside [0, 1] and divides by it in the unresolved shear at 0",
                "0 < config_cvmix_kpp_surface_layer_extent <= 1")
    tend_tracer_v842.kpp_surface_flux_current_level(configs)


def check_pools(*, pools: dict, configs: dict) -> None:
    """Refuse, before the step writes anything, what CVMix would index outside the pools' arrays, and
    KPP and the boundary-layer smoothing without the fields they read."""
    if not on(configs):
        return
    mesh = pools["mesh"]
    if len(mesh["nCellsArray"]) < 3:
        _refuse("config_use_cvmix", True, "E3SM's coefficients run to the cells of the second halo",
                "a mesh with its halo tables")
    empty = int((mesh["maxLevelCell"][: int(mesh["nCellsArray"][2])] < 1).sum())
    if empty:
        _refuse("config_use_cvmix", True, f"{empty} computed cell(s) have maxLevelCell < 1, where E3SM's mixing "
                "indexes level 0, outside the column", "every computed cell with maxLevelCell >= 1")
    if background(configs) == "latitude-dependent" and mesh.get("latCell") is None:
        _refuse("config_cvmix_background_scheme", "latitude-dependent", "the pools lack mesh/latCell",
                "latCell in the mesh")
    if stokes_drift_on(configs):
        names = ACTIVE_WAVE_FIELDS if active_wave(configs) else STOKES_FIELDS
        missing = [f"forcing/{name}" for name in names if pools["forcing"].get(name) is None]
        if missing:
            _refuse("config_use_active_wave", True, "the pools lack " + ", ".join(missing),
                    "the wave model's fields in the pools")
        partitions = int(configs.get("config_n_stokes_drift_wavenumber_partitions", 6))
        for name in STOKES_FIELDS[:2]:
            if pools["forcing"][name].shape[-1] != partitions:
                _refuse("config_n_stokes_drift_wavenumber_partitions", partitions,
                        f"the pools' {name} has shape {pools['forcing'][name].shape}", "one column per partition")
    if kpp_on(configs):
        fields = KPP_FIELDS
        if theory_wave(configs):
            fields = {**fields, "forcing": fields["forcing"] + THEORY_WAVE_FIELDS}
    elif configs.get("config_cvmix_use_BLD_smoothing", True):
        fields = {"diagnostics": ("boundaryLayerDepth", "boundaryLayerDepthSmooth")}
    else:
        return
    for pool, names in fields.items():
        held = pools.get(pool) or {}
        missing = [f"{pool}/{name}" for name in names if held.get(name) is None]
        if missing:
            knob = "config_use_cvmix_kpp" if kpp_on(configs) else "config_cvmix_use_BLD_smoothing"
            _refuse(knob, True, "the pools lack " + ", ".join(missing), "the option's fields in the pools")
    if (theory_wave(configs) or active_wave(configs)) and not configs.get("config_use_cvmix_fixed_boundary_layer", False):
        depth = pools["diagnostics"]["boundaryLayerDepth"][: int(mesh["nCellsArray"][2])]
        if not bool((depth > 0).all()):
            _refuse("config_use_cvmix_kpp", True, "the waves act over the last step's boundary layer, "
                    "and boundaryLayerDepth is not above zero in every computed cell",
                    "boundaryLayerDepth from a restart, or half the top layer on a cold start as E3SM sets it")


def module_source(trig: str = "") -> str:
    """The unit; ``trig`` (:func:`trig_kind`) puts the active wave's functions and kernels in it."""
    own = files("woof.hex.mpas_ocean_e3sm").joinpath("cvmix.cu").read_text(encoding="utf-8")
    tanh, erfc = (files("woof.core.kernels").joinpath(f"cr_{name}_flt64.cuh").read_text(encoding="utf-8")
                  for name in ("tanh", "erfc"))
    waves = (glibc239_gpu.header_text(trig), glibc239_gpu.atan2_text(trig)) if trig else ()
    return "\n".join(("#define WOOF_E3SM_OCEAN 1", cvmix_v842.module_source("r8"), tanh, erfc, *waves, own))


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...], trig: str = ""):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(*filter(None, (trig,))), options, None, "ocn_cvmix_e3sm.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple, trig: str = "") -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options(), trig).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def surface_layer(*, mesh: dict, layer_thickness, normal_velocity, active_tracers, diagnostics: dict,
                  configs: dict) -> None:
    """KPP's surface-layer means: the tracers and the layer's index (owned
    cells) and the normal velocity (owned edges)."""
    m, d = mesh, diagnostics
    i32, depth = np.int32, np.float64(configs["config_cvmix_kpp_surface_layer_averaging"])
    nl, n_cells, n_edges = int(m["nVertLevels"]), int(m["nCellsArray"][0]), int(m["nEdgesArray"][0])
    _launch("ocn_kpp_surface_tracers_e3sm", n_cells, (
        d["tracersSurfaceLayerValue"], d["indexSurfaceLayerDepth"], active_tracers, layer_thickness,
        m["maxLevelCell"], i32(n_cells), i32(nl), i32(active_tracers.shape[2]), depth))
    _launch("ocn_kpp_surface_velocity_e3sm", n_edges, (
        d["normalVelocitySurfaceLayer"], normal_velocity, d["layerThicknessEdgeFlux"], m["maxLevelEdgeTop"],
        i32(n_edges), i32(nl), depth))


def mixing_inputs(*, mesh: dict, layer_thickness, tracers: dict, tracers_level1, tracers_surface_flux: dict,
                  diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_compute_mixing_input_fields``: ``nonLocalSurfaceTracerFlux``,
    ``surfaceBuoyancyForcing`` and ``surfaceFrictionVelocity`` over
    ``nCellsHalo(2)``. ``tracers`` is the step's time level, ``tracers_level1``
    time level 1's ``activeTracers``."""
    from .diagnostics import surface_expansion
    m, d, f, flux = mesh, diagnostics, forcing, tracers_surface_flux
    i32, real = np.int32, np.float64
    n = int(m["nCellsArray"][2])
    alpha, beta = surface_expansion(mesh=m, diagnostics=d, tracers=tracers, configs=configs)
    group = tracers["activeTracers"] if tend_tracer_v842.kpp_surface_flux_current_level(configs) else tracers_level1
    _launch("ocn_mixing_inputs_e3sm", n, (
        flux["nonLocalSurfaceTracerFlux"], d["surfaceBuoyancyForcing"], d["surfaceFrictionVelocity"],
        flux["activeTracersSurfaceFlux"], f["penetrativeTemperatureFlux"], d["penetrativeTemperatureFluxOBL"],
        f["surfaceThicknessFlux"], f["surfaceThicknessFluxRunoff"], group, layer_thickness, alpha, beta,
        f["surfaceStressMagnitude"], i32(n), i32(m["nVertLevels"]), i32(group.shape[2]),
        i32(flux["index_temperatureSurfaceFlux"]), i32(flux["index_salinitySurfaceFlux"]),
        real(configs["config_flux_attenuation_coefficient"]),
        real(configs["config_flux_attenuation_coefficient_runoff"]),
        real(constants.framework_constants(configs)["gravity"]), real(constants.OCEAN["rho_sw"]),
        f["surfaceThicknessFluxSubglacialRunoff"] if land_ice.runoff_on(configs) else f["surfaceThicknessFluxRunoff"],
        m["maxLevelCell"], i32(land_ice.runoff_on(configs)), i32(land_ice.kpp_location(configs)),
        real(configs.get("config_flux_attenuation_coefficient_subglacial_runoff", 0.001))))


def _parameters(configs: dict):
    import cupy as cp
    # Fortran ignores the trailing blanks of a namelist string
    text = {k: v.strip() for k, v in configs.items() if k.startswith("config_cvmix") and isinstance(v, str)}
    # the kernels read the constant background only to take it out of PP's shear mixing
    taken_out = dict.fromkeys(("config_cvmix_background_viscosity", "config_cvmix_background_diffusion"), 0.0) \
        if keeps_pp_background(configs) else {}
    real_words, int_words = cvmix_v842.parameter_words(
        {**configs, **text, "config_density0": constants.OCEAN["rho_sw"], **taken_out})
    own = [constants.framework_constants(configs)["gravity"], *(configs[k] for k in (
        "config_cvmix_prandtl_number", "config_cvmix_BryanLewis_bl1", "config_cvmix_BryanLewis_bl2",
        "config_cvmix_BryanLewis_transitionDepth", "config_cvmix_BryanLewis_transitionWidth"))]
    flags = [bool(configs.get("config_cvmix_kpp_EkmanOBL", False)),
             _text(configs, "config_cvmix_kpp_matching", "SimpleShapes") == "ParabolicNonLocal",
             background(configs) == "BryanLewis", *(_wave_option(configs, knob) for knob in WAVE_OPTIONS)]
    return (cp.asarray(np.concatenate([real_words, np.array(own, np.float64)])),
            cp.asarray(np.concatenate([int_words, np.array(flags, np.int32)])))


def keeps_pp_background(configs: dict) -> bool:
    """Whether the correction ``woof_e3sm_pp_background`` is on."""
    value = str(quirk_corrections.option(configs, PP_KEY)).strip()
    if value not in ("e3sm", "keep"):
        _refuse(PP_KEY, value, "not an option", f"{PP_KEY} = 'e3sm' | 'keep'")
    return value == "keep"


def background(configs: dict) -> str:
    return BACKGROUNDS[_text(configs, "config_cvmix_background_scheme", "constant")]


def coefs_build(*, mesh: dict, state: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_vmix_coefs_cvmix_build`` for one block, in place on the
    diagnostics' ``vertViscTopOfCell``, ``vertDiffTopOfCell``,
    ``vertNonLocalFlux`` and, with KPP, the boundary-layer depth, its index
    and the bulk Richardson numbers."""
    import cupy as cp
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    h, nl, me = state["layerThickness"], int(m["nVertLevels"]), int(m["edgesOnCell"].shape[1])
    cells = [int(x) for x in m["nCellsArray"]]
    visc, diff, nonlocal_flux = d["vertViscTopOfCell"], d["vertDiffTopOfCell"], d["vertNonLocalFlux"]
    for field in (visc, diff, nonlocal_flux):
        field[: cells[-1]] = 0
    if background(configs) == "constant":
        visc[: cells[2]] = real(configs["config_cvmix_background_viscosity"])
        diff[: cells[2]] = real(configs["config_cvmix_background_diffusion"])
    elif background(configs) == "latitude-dependent":
        _launch("ocn_cvmix_latitude_background_e3sm", cells[2], (
            visc, diff, m["latCell"], i32(cells[2]), i32(nl), real(configs["config_cvmix_background_viscosity"]),
            real(configs["config_cvmix_background_diffusion"]),
            real(configs["config_cvmix_background_diffusion_max_latitude"]), real(constants.OCEAN["pi"])))
    rp, ip = _parameters(configs)
    n = cells[2]
    work = cp.zeros(max(n, 1) * cvmix_v842._work_arrays() * (nl + 2), dtype=real)
    bld, fixed = d["boundaryLayerDepth"], configs.get("config_use_cvmix_fixed_boundary_layer", False)
    f, partitions = forcing, int(configs.get("config_n_stokes_drift_wavenumber_partitions", 6))
    if stokes_drift_on(configs):
        _launch("ocn_surface_stokes_drift_e3sm", cells[-1], (
            f["stokesDriftSurfaceZonal"], f["stokesDriftSurfaceMeridional"], f["stokesDriftZonalWavenumber"],
            f["stokesDriftMeridionalWavenumber"], i32(cells[-1]), i32(partitions)))
    number, waves = f.get("langmuirNumber"), theory_wave(configs) or active_wave(configs)
    # nothing reads them without waves
    factor = cp.empty(max(n, 1), dtype=real) if waves else bld
    ice_covered = land_ice.pressure_on(configs)

    def langmuir(stage: int, cells_done: int) -> None:
        if active_wave(configs):
            _launch("ocn_cvmix_active_wave_e3sm", cells_done, (
                number, factor, bld, f["stokesDriftZonalWavenumber"], f["stokesDriftMeridionalWavenumber"],
                cp.asarray(WAVENUMBERS[partitions], dtype=real), f["significantWaveHeight"], f["windStressZonal"],
                f["windStressMeridional"], d["surfaceFrictionVelocity"], f["iceFraction"],
                f["landIceMask"] if ice_covered else m["maxLevelCell"], h, m["maxLevelCell"], i32(cells_done),
                i32(nl), i32(partitions), i32(ice_covered), i32(stage), i32(calm_has_no_waves(configs))),
                trig_kind(configs))
            return
        _launch("ocn_cvmix_theory_wave_e3sm", cells_done, (
            number, factor, bld, forcing["windSpeed10m"], d["surfaceFrictionVelocity"], forcing["iceFraction"],
            forcing["landIceMask"] if ice_covered else m["maxLevelCell"], h, m["maxLevelCell"], i32(cells_done),
            i32(nl), i32(ice_covered), i32(stage), i32(calm_has_no_waves(configs)),
            real(constants.framework_constants(configs)["gravity"])))

    if kpp_on(configs):
        if waves and not fixed:
            langmuir(1, n)
        iwork = cp.zeros(max(n, 1) * (nl + 2), dtype=i32)
        _launch("ocn_cvmix_kpp_stage1_v842", n, (
            d["bulkRichardsonNumber"], d["bulkRichardsonNumberBuoy"], d["bulkRichardsonNumberShear"], bld, work, iwork,
            h, state["normalVelocity"], d["potentialDensity"], d["BruntVaisalaFreqTop"], d["surfaceFrictionVelocity"],
            d["surfaceBuoyancyForcing"], forcing["iceFraction"], m["areaCell"], m["dcEdge"], m["dvEdge"],
            m["nEdgesOnCell"], m["edgesOnCell"], m["maxLevelCell"], i32(n), i32(nl), i32(me), rp, ip,
            d["tangentialVelocity"], d["layerThicknessEdgeMean"], m["maxLevelEdgeTop"], m["fCell"],
            number if waves else bld, factor))
        if number is not None and not waves and not fixed:
            # nothing reads it without waves: E3SM's "no waves" value under the sea and land ice
            open_water = forcing["iceFraction"][:n] < 0.05
            if ice_covered:
                open_water &= forcing["landIceMask"][:n] == 0
            number[:n] = cp.where(open_water, number[:n], 1.0e10)
    if configs.get("config_cvmix_use_BLD_smoothing", True):
        smooth = d["boundaryLayerDepthSmooth"]
        # E3SM's smoothing cuts the loops after it to nCellsArray(2), as v8.4.2's
        n = cells[1]
        _launch("ocn_cvmix_bld_smooth_v842", n, (
            smooth, bld, m["nEdgesOnCell"], m["cellsOnCell"], m["cellMask"], m["areaCell"], i32(n), i32(nl), i32(me)))
        bld[:n] = smooth[:n]
    if waves:
        langmuir(2, n)
    _launch("ocn_cvmix_stage2_v842", n, (
        visc, diff, nonlocal_flux, bld, d["indexBoundaryLayerDepth"], work, h, d["RiTopOfCell"],
        d["BruntVaisalaFreqTop"], d["surfaceFrictionVelocity"], d["surfaceBuoyancyForcing"], m["maxLevelCell"], i32(n),
        i32(nl), i32(nonlocal_flux.shape[-1]), i32(int(d.get("index_vertNonLocalFluxTemp", 1)) - 1), rp, ip,
        factor))


def visc_to_edges(*, mesh: dict, diagnostics: dict) -> None:
    """``ocn_vmix_implicit``'s average of the viscosity onto the owned edges."""
    n, nl = int(mesh["nEdgesArray"][0]), int(mesh["nVertLevels"])
    _launch("ocn_cvmix_visc_edge_e3sm", n * nl, (
        diagnostics["vertViscTopOfEdge"], diagnostics["vertViscTopOfCell"], mesh["cellsOnEdge"],
        mesh["maxLevelEdgeTop"], np.int32(n), np.int32(nl)))


def nonlocal_tend(*, mesh: dict, tend, tracers_surface_flux: dict, diagnostics: dict, configs: dict) -> None:
    """``ocn_tracer_nonlocalflux_tend`` onto the active tracers' tendency (the implicit solve carries
    the flux with ``config_cvmix_kpp_nonlocal_with_implicit_mix``)."""
    if not kpp_on(configs) or configs.get("config_cvmix_kpp_nonlocal_with_implicit_mix", False) \
            or configs.get("config_disable_tr_nonlocalflux", False):
        return
    i32, flux, n = np.int32, diagnostics["vertNonLocalFlux"], int(mesh["nCellsArray"][0])
    tend_tracer_v842._launch("r8", "ocn_tt_nonlocal_flux_v842", n, (
        tend, flux, tracers_surface_flux["nonLocalSurfaceTracerFlux"], mesh["maxLevelCell"], i32(n),
        i32(mesh["nVertLevels"]), i32(tend.shape[2]), i32(flux.shape[-1])))
