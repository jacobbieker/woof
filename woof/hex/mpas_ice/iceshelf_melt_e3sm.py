"""Melting under ice shelves from the ocean's temperature, from E3SM's MALI, on the GPU.

``config_basal_mass_bal_float`` = 'temperature_profile', 'ismip6' or 'ismip7' (E3SM's names; v8.4.2 has none
of them) sets ``floatingBasalMassBal`` from

- 'temperature_profile': one ocean profile with a thermocline, a sill and a plume rising from the mean
  grounding line depth (``config_temperature_profile_*``);
- 'ismip6': Jourdain et al. (2020)'s non-local quadratic melt, from the thermal forcing at the draft and its
  mean over each drainage basin (``ismip6shelfMelt_*``);
- 'ismip7': the local quadratic melt of the ISMIP7 protocol, with the salinity at the draft
  (``ismip7shelfMelt_*``, ``config_ismip7_melt_*``).

Only a shelf the open ocean reaches melts: :func:`connected_ocean` floods from the ice-free ocean through
floating ice (``connectedOceanMask``), so a subglacial lake does not. Ice and ocean densities and sea level are
the run's; heat capacity, latent heat and gravity are E3SM's shared constants, not v8.4.2's
(:data:`CONSTANTS`).

Held word for word to E3SM's Fortran at RKIND 4 and 8 (``tools/mali_oracle/run_e3sm_melt.F90``,
``tests/test_mali_e3sm_parity.py``). E3SM itself builds MALI at RKIND 8 only. At RKIND 8 a thermocline that
varies in time calls glibc's binary64 ``sin``, which needs the opt-in of :mod:`woof.core.glibc239_gpu`.

Melting of the grounded ice front (``config_front_mass_bal_grounded``) is not ported.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof.hex import numerics as _hex_numerics
from woof.hex.errors import ConfigurationRefusal

from . import geometry_v842, rkind

SOURCE_FILES = (
    "components/mpas-albany-landice/src/mode_forward/mpas_li_iceshelf_melt.F:205-1691",
    "components/mpas-albany-landice/src/mode_forward/mpas_li_calving.F:5243-5348",
    "components/mpas-albany-landice/src/mode_forward/mpas_li_ocean_extrap.F:1059-1071",
)
COMPILE_OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
MODULE_OPTIONS = COMPILE_OPTIONS
MATH_HEADERS = ("glibc_flt32.cuh", "glibc_trig_flt32.cuh")
OPTIONS = ("temperature_profile", "ismip6", "ismip7")
#: li_constants of E3SM (share/util/pcd_const.F90)
CONSTANTS = {"cp_seawater": 3996.0, "latent_heat_ice": 3.337e5, "gravity": 9.80665, "scyr": 365.0 * 86400.0,
             "haline_contraction_coeff": 7.86e-4}
#: Registry defaults of the options v8.4.2 lacks
DEFAULTS = {
    "config_front_mass_bal_grounded": "none",
    "config_temperature_profile_melt_scale_factor": 6.0, "config_temperature_profile_sill_elevation": -700.0,
    "config_temperature_profile_plume_thickness": 30.0, "config_temperature_profile_draft_slope": 1.0e-2,
    "config_temperature_profile_thermocline_upper_depth": -200.0,
    "config_temperature_profile_thermocline_upper_temp": -1.0,
    "config_temperature_profile_thermocline_lower_depth": -600.0,
    "config_temperature_profile_thermocline_lower_temp": 1.2,
    "config_temperature_profile_variability_amplitude": 0.0,
    "config_temperature_profile_variability_period": 1.0, "config_temperature_profile_variability_phase": 0.0,
    "config_temperature_profile_GL_depth_fraction": 0.25,
    "config_ismip7_melt_sin_slope": 0.0051117, "config_ismip7_melt_salinity_source": "constant",
    "config_ismip7_melt_salinity": 34.5, "config_ismip7_melt_coriolis": 1.4e-4, "config_invalid_value_TF": 1.0e36,
}
#: the order the kernels read the profile's options in
_PROFILE = tuple("config_temperature_profile_" + name for name in (
    "melt_scale_factor", "sill_elevation", "plume_thickness", "draft_slope", "thermocline_upper_depth",
    "thermocline_upper_temp", "thermocline_lower_depth", "thermocline_lower_temp", "variability_amplitude",
    "variability_period", "variability_phase"))
#: geometry fields each option reads, beyond v8.4.2's ('r' real, 'i' integer; shape; Registry default)
LAYERS = "nISMIP6OceanLayers"
_ISMIP = (("ismip6shelfMelt_3dThermalForcing", "r", ("nCells", LAYERS), 0.0),
          ("ismip6shelfMelt_zOcean", "r", (LAYERS,), 0.0), ("ismip6shelfMelt_deltaT", "r", ("nCells",), 0.0),
          ("ismip6shelfMelt_TFdraft", "r", ("nCells",), 0.0))
FIELDS = {
    "temperature_profile": (("connectedOceanMask", "i", ("nCells",), 0),),
    "ismip6": (("connectedOceanMask", "i", ("nCells",), 0), *_ISMIP,
               ("ismip6shelfMelt_basin", "i", ("nCells",), 1), ("ismip6shelfMelt_offset", "r", ("nCells",), 0.0),
               ("ismip6shelfMelt_gamma0", "r", (), 0.0)),
    "ismip7": (("connectedOceanMask", "i", ("nCells",), 0), *_ISMIP,
               ("ismip7shelfMelt_3dSalinity", "r", ("nCells", LAYERS), 34.5),     # with the salinity source 'data' only
               ("ismip7shelfMelt_Sdraft", "r", ("nCells",), 0.0), ("ismip7shelfMelt_K", "r", (), 0.0)),
}
_MAX_BINS, _BASINS = 500, 32
_SWEEPS = 32
_BLOCK = 128
_STATUS = {
    1: "calc_iceshelf_draft_info found a grounding line below its deepest bin (4000 m)",
    2: "calc_iceshelf_draft_info found a grounding line above sea level",
    16: "iceshelf_melt_param_from_temp_profile found no level between the grounding line and the calving front",
    32: "ismip6shelfMelt_3dThermalForcing is config_invalid_value_TF at the ice draft of a floating cell",
    64: f"ismip6shelfMelt_basin is outside 0..{_BASINS - 1} on a floating cell",
    128: "ismip6shelfMelt_zOcean must hold negative elevations",
}


def module_source(precision: str = "r4") -> str:
    rkind.require(precision)
    body = files("woof.hex.mpas_ice").joinpath("iceshelf_melt_e3sm.cu").read_text(encoding="utf-8")
    if precision == "r8":
        return rkind.r8_prelude() + rkind.r8_trig_prelude() + body
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    return "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS) + "\n" + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...], trig64: bool = False):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None, f"li_iceshelf_melt_e3sm_{precision}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _run(precision: str, name: str, n: int, args: tuple, block: int = _BLOCK) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, precision, _hex_numerics.options(COMPILE_OPTIONS, keep_ftz=True),
                   precision == "r8" and bool(rkind.trig64())) \
            .get_function(name)(((n + block - 1) // block,), (block,), args)


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def option(config: dict, name: str):
    return config.get(name, DEFAULTS[name])


def check_config(config: dict, precision: str) -> None:
    """Refuse what the model stops on and what is not ported (``config_basal_mass_bal_float`` in
    :data:`OPTIONS`; the grounded front's melt under any option)."""
    front = option(config, "config_front_mass_bal_grounded")
    if front != "none":
        _refuse("config_front_mass_bal_grounded", front, "melting of the grounded ice front is not ported (it needs "
                "E3SM's li_apply_front_ablation_velocity)", "config_front_mass_bal_grounded = 'none'")
    melt = config.get("config_basal_mass_bal_float")
    if melt == "temperature_profile":
        if not option(config, "config_temperature_profile_variability_period") > 0.0:
            _refuse("config_temperature_profile_variability_period",
                    option(config, "config_temperature_profile_variability_period"), "it must be positive",
                    "config_temperature_profile_variability_period > 0")
        if np.ceil((float(config["config_sea_level"]) + 4000.0) / 10.0) > _MAX_BINS:
            _refuse("config_sea_level", config["config_sea_level"], "the grounding line's depth bins end at 1000 m",
                    "config_sea_level <= 1000")
        if (precision == "r8" and option(config, "config_temperature_profile_variability_amplitude") != 0.0
                and not rkind.trig64()):
            _refuse("config_temperature_profile_variability_amplitude",
                    option(config, "config_temperature_profile_variability_amplitude"),
                    rkind.trig_refusal("the thermocline's variability calls glibc's binary64 sin"),
                    "config_temperature_profile_variability_amplitude = 0 at RKIND 8")
    elif melt == "ismip7":
        source = option(config, "config_ismip7_melt_salinity_source")
        if source not in ("constant", "data"):
            _refuse("config_ismip7_melt_salinity_source", source, "not an option of the model",
                    "config_ismip7_melt_salinity_source = 'constant' | 'data'")
        for name in ("config_ismip7_melt_coriolis",) + (("config_ismip7_melt_salinity",) if source == "constant" else ()):
            if not option(config, name) > 0.0:
                _refuse(name, option(config, name), "it must be positive", f"{name} > 0")


def fields(config: dict) -> tuple:
    """The rows of :data:`FIELDS` a run carries. The ocean's salinity is one only where it is read, so that a restart
    that turns 'data' on is refused and does not melt with the Registry's default."""
    data = option(config, "config_ismip7_melt_salinity_source") == "data"
    return tuple(row for row in FIELDS.get(config.get("config_basal_mass_bal_float"), ())
                 if data or row[0] != "ismip7shelfMelt_3dSalinity")


def require_fields(geometry: dict, config: dict) -> None:
    """Refuse a geometry pool without the fields the option reads, by name (an input or a restart of a run
    without the option)."""
    kind = config.get("config_basal_mass_bal_float")
    missing = [row[0] for row in fields(config) if row[0] not in geometry]
    if missing:
        _refuse("config_basal_mass_bal_float", kind, "it reads fields this state does not carry: " + ", ".join(missing),
                "a cold start from an input file (absent fields take their Registry defaults)")


def connected_ocean(*, mesh: dict, cell_mask, bed_topography, sea_level: float):
    """``connectedOceanMask``: 1 on open ocean and on floating ice joined to it through floating ice."""
    import cupy as cp
    precision = rkind.precision_of(bed_topography)
    n_cells, max_edges = mesh["cellsOnCell"].shape
    seed, grow = cp.empty(n_cells, cp.int32), cp.empty(n_cells, cp.int32)
    n, me = np.int32(n_cells), np.int32(max_edges)
    _run(precision, "li_ocean_seed_e3sm", n_cells, (
        seed, grow, cell_mask, bed_topography, rkind.PRECISIONS[precision](sea_level), n))
    changed = cp.empty(1, cp.int32)
    while True:
        # one read for a batch of sweeps; a sweep that changes nothing ends the flood
        for _ in range(_SWEEPS):
            changed[...] = 0
            _run(precision, "li_ocean_grow_e3sm", n_cells, (
                seed, changed, grow, mesh["nEdgesOnCell"], mesh["cellsOnCell"], n, me))
        if not int(changed.get()[0]):
            return seed


def _raise(status: int) -> None:
    for bit, message in _STATUS.items():
        if status & bit:
            raise ValueError(message)


def melt(*, mesh: dict, geometry: dict, config: dict, days_since_start: float = 0.0) -> None:
    """``li_basal_melt_floating_ice`` for :data:`OPTIONS`, in place on ``geometry``: ``floatingBasalMassBal``,
    ``connectedOceanMask``, the values at the draft and, with 'temperature_profile', the
    masks. Raises where the model stops."""
    import cupy as cp
    g, m = geometry, mesh
    precision = rkind.precision_of(g["thickness"])
    real = rkind.PRECISIONS[precision]
    check_config(config, precision)
    require_fields(g, config)
    kind = config["config_basal_mass_bal_float"]
    n_cells, max_edges = m["cellsOnCell"].shape
    if int(m["nCellsSolve"]) != n_cells:
        raise ValueError("ice-shelf melt runs on a block that owns every cell: nCellsSolve must be nCells")
    n = np.int32(n_cells)
    sea_level, rhoi = real(config["config_sea_level"]), real(config["config_ice_density"])
    ocean = connected_ocean(mesh=m, cell_mask=g["cellMask"], bed_topography=g["bedTopography"], sea_level=sea_level)
    g["connectedOceanMask"][...] = ocean
    if kind == "temperature_profile":
        p = cp.asarray(np.array([option(config, name) for name in _PROFILE], real))
        profile, status = cp.zeros(8, real), cp.zeros(1, cp.int32)
        _run(precision, "li_temperature_profile_e3sm", 1, (
            profile, status, cp.empty(_MAX_BINS, real), cp.empty(_MAX_BINS, real), g["cellMask"], g["lowerSurface"],
            m["areaCell"], m["nEdgesOnCell"], m["cellsOnCell"], p,
            real(option(config, "config_temperature_profile_GL_depth_fraction")), sea_level, real(days_since_start), n,
            np.int32(max_edges)), block=1)
        flags = int(status.get()[0])
        _raise(flags)
        geometry_v842.calculate_mask(mesh=m, geometry=g, **{name: config[name] for name in (
            "config_ice_density", "config_ocean_density", "config_sea_level", "config_dynamic_thickness",
            "config_velocity_solver")})
        if flags & 4:
            # the model leaves the grounding line's depth unset here: no shelf, no melt; a shelf, no answer
            if flags & 8:
                raise ValueError("'temperature_profile' melt needs a grounding line: floating ice next to grounded ice, "
                                 "within config_temperature_profile_GL_depth_fraction < 1")
            g["floatingBasalMassBal"][...] = 0
            return
        _run(precision, "li_temperature_profile_melt_e3sm", n_cells, (
            g["floatingBasalMassBal"], profile, g["cellMask"], ocean, g["lowerSurface"], p, sea_level, rhoi, n))
        return

    ismip7 = kind == "ismip7"
    data = ismip7 and option(config, "config_ismip7_melt_salinity_source") == "data"
    # the calibration word is the model's input: one read, with the status
    scale = g["ismip7shelfMelt_K" if ismip7 else "ismip6shelfMelt_gamma0"]
    tf = g["ismip6shelfMelt_3dThermalForcing"]
    status = cp.zeros(3, cp.int32)
    _run(precision, "li_ocean_at_draft_e3sm", n_cells, (
        g["ismip6shelfMelt_TFdraft"], g["ismip7shelfMelt_Sdraft"] if ismip7 else g["ismip6shelfMelt_TFdraft"], status,
        g["cellMask"], ocean, g["lowerSurface"], g["bedTopography"],
        g["cellMask"] if ismip7 else g["ismip6shelfMelt_basin"], g["ismip6shelfMelt_zOcean"], tf,
        g["ismip7shelfMelt_3dSalinity"] if data else tf, real(option(config, "config_invalid_value_TF")),
        real(option(config, "config_ismip7_melt_salinity")), np.int32(ismip7), np.int32(data), n,
        np.int32(tf.shape[1])))
    _raise(int(np.bitwise_or.reduce(status.get())))
    scale = real(scale.get().reshape(-1)[0])
    c = {name: real(value) for name, value in CONSTANTS.items()}
    rhosw = real(config["config_ocean_density"])
    if ismip7:
        if not scale > 0.0:
            _refuse("ismip7shelfMelt_K", float(scale), "it is the calibration's input and must be positive",
                    "ismip7shelfMelt_K in the input file")
        heat = c["cp_seawater"] / c["latent_heat_ice"]
        coef = (scale * real(option(config, "config_ismip7_melt_sin_slope")) * (rhosw / rhoi) * (heat * heat)
                * c["haline_contraction_coeff"] * c["gravity"]
                / (real(2.0) * abs(real(option(config, "config_ismip7_melt_coriolis")))) * rhoi)
        _run(precision, "li_ismip7_melt_e3sm", n_cells, (
            g["floatingBasalMassBal"], g["ismip6shelfMelt_TFdraft"], g["ismip7shelfMelt_Sdraft"],
            g["ismip6shelfMelt_deltaT"], g["cellMask"], ocean, coef, n))
        return
    heat = rhosw * c["cp_seawater"] / (rhoi * c["latent_heat_ice"])
    coef = scale * (heat * heat) / c["scyr"] * rhoi
    mean = cp.empty(_BASINS, real)
    _run(precision, "li_basin_mean_e3sm", _BASINS, (
        mean, g["ismip6shelfMelt_TFdraft"], m["areaCell"], g["ismip6shelfMelt_basin"], g["cellMask"], ocean, n),
        block=_BASINS)
    _run(precision, "li_ismip6_melt_e3sm", n_cells, (
        g["floatingBasalMassBal"], g["ismip6shelfMelt_TFdraft"], mean, g["ismip6shelfMelt_deltaT"],
        g["ismip6shelfMelt_offset"], g["ismip6shelfMelt_basin"], g["cellMask"], ocean, coef, n))
