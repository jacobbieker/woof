"""E3SM v3.2.0 MPAS-Ocean: frazil ice formation on the GPU
(``config_use_frazil_ice_formation``, off by default).

:func:`pre_step` is ``ocn_frazil_forcing_build_arrays``
(``mpas_ocn_frazil_forcing.F``), which ``ocn_forward_mode_run`` calls before
each step, ahead of the land-ice fluxes: v8.4.2's column loop
(:mod:`woof.hex.mpas_ocean.frazil_v842`) with E3SM's differences
(``frazil.cu``):

* the open ocean's freezing point has the mushy sea ice's liquidus term, and
  neither has a reference pressure;
* frazil under land ice is off by default, forms under floating ice only, and
  is fresh but for its porosity;
* ``config_use_frazil_ice_porosity`` keeps part of the layer's salt in the
  ice; what is beyond the reference salinity goes back to the top level, and
  what is short of it is ``lowSalinityFrazilIce``;
* melted frazil brings its water in at the freezing point (corrected below:
  with no heat, as water at 0 C);
* ``frazilIceFreshwaterFlux``, which :mod:`.land_ice` adds to
  ``landIceFreshwaterFluxTotal`` under floating ice.

The tendencies join ``ocn_tend_thick`` and ``ocn_tend_tracer`` as v8.4.2's do,
``frazilSurfacePressure`` the surface pressure.

A column that is not looked at (too warm, or masked) keeps time level 2 of its
accumulated mass and salinity as it was, so after the time levels change
places it has the ice of two steps before. Correction
``woof_e3sm_frazil_skipped_columns`` ('carry', correct mode) gives it the
current level's and no freshwater flux; 'e3sm' (exact mode) leaves them. E3SM
writes the frazil mass under land ice and that flux under land ice only, so
'carry' does the same to those two in every open-ocean column.

The heat budget. Per unit area, a mass M of frazil has the enthalpy -L M
(L ``config_frazil_heat_of_fusion``) against liquid water at 0 C. Forming it
gives the ocean + L M, and the coupler hands the sea ice - L M (``Fioo_q``),
from which the sea ice sets the mass it keeps: ocean and ice close, with no
term for the heat of the water that changes places, as in E3SM's own
conservation check. Frazil that melts again on its way up takes L M back, but
E3SM adds its water at the freezing point Tf as well: rho cp Tf (below zero) a
metre, which nothing gave. Correction ``woof_e3sm_frazil_melt_heat`` ('close',
correct mode) leaves that term out, so melted frazil carries no heat of its
own (as water at 0 C) and the layer it melts in ends slightly above Tf; a term
at formation instead would count the ice that is handed on twice. The budgets are in
``config_specific_heat_sea_water`` (3985 by default, where the coupler's
cp_sw is 3996: set it to that for a coupled budget that closes).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import frazil_v842
from woof.hex.mpas_ocean.tend_v842 import launch_options

from . import constants, land_ice

SKIPPED_KEY = "woof_e3sm_frazil_skipped_columns"
MELT_KEY = "woof_e3sm_frazil_melt_heat"
_BLOCK = 128
_MUSHY = "config_open_ocean_freezing_temperature_coeff_mushy_az1_liq"
_FIELDS = {
    "state": tuple(f"{name}{level}" for name in frazil_v842.TWO_LEVEL for level in ("", "@2")),
    "forcing": ("frazilLayerThicknessTendency", "frazilTemperatureTendency", "frazilSalinityTendency",
                "lowSalinityFrazilIce", "frazilIceFreshwaterFlux", "frazilSurfacePressure"),
}


def on(configs: dict) -> bool:
    return bool(configs.get("config_use_frazil_ice_formation", False))


def _corrected(configs: dict, key: str, name: str) -> bool:
    value = str(quirk_corrections.option(configs, key)).strip()
    if value not in ("e3sm", name):
        raise ConfigurationRefusal(knob=key, value=value, reason="not an option",
                                   declaration=f"{key} = 'e3sm' | {name!r}")
    return value == name


def carry_skipped(configs: dict) -> bool:
    """Correction ``woof_e3sm_frazil_skipped_columns``."""
    return _corrected(configs, SKIPPED_KEY, "carry")


def close_melt_heat(configs: dict) -> bool:
    """Correction ``woof_e3sm_frazil_melt_heat``."""
    return _corrected(configs, MELT_KEY, "close")


def check_config(configs: dict) -> None:
    carry_skipped(configs)
    close_melt_heat(configs)
    if on(configs) and configs["config_frazil_in_open_ocean"] and float(configs[_MUSHY]) == 0.0:
        raise ConfigurationRefusal(knob=_MUSHY, value=0.0, reason="E3SM divides by it in the open ocean's freezing "
                                   "point", declaration=f"{_MUSHY} = -18.48 (E3SM's default) or another non-zero value")


def check_pools(*, pools: dict, configs: dict) -> None:
    """Refuse, before the step writes anything, frazil without its fields."""
    if not on(configs):
        return
    missing = [f"{pool}/{name}" for pool, names in _FIELDS.items() for name in names
               if (pools.get(pool) or {}).get(name) is None]
    if missing:
        raise ConfigurationRefusal(knob="config_use_frazil_ice_formation", value=True, reason="the pools lack "
                                   + ", ".join(missing), declaration="the option's fields in the pools")


def module_source() -> str:
    own = files("woof.hex.mpas_ocean_e3sm").joinpath("frazil.cu").read_text(encoding="utf-8")
    return frazil_v842.module_source("r8") + "\n" + own


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "ocn_frazil_e3sm.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def pre_step(*, dt: float, mesh: dict, state: dict, tracers: dict, diagnostics: dict, forcing: dict,
             configs: dict) -> None:
    """``ocn_frazil_forcing_build_arrays`` from time level 1 and its
    diagnostics; call it before :func:`.land_ice.pre_step`."""
    if not on(configs):
        return
    check_pools(pools={"state": state, "forcing": forcing}, configs=configs)
    f, d, i32 = forcing, diagnostics, np.int32
    for name in ("frazilTemperatureTendency", "frazilSalinityTendency", "frazilLayerThicknessTendency",
                 "lowSalinityFrazilIce"):
        f[name][...] = 0
    params = land_ice.words(
        *(configs[f"config_{name}"] for name in (
            "frazil_heat_of_fusion", "frazil_ice_density", "frazil_fractional_thickness_limit",
            "frazil_maximum_depth", "specific_heat_sea_water", "frazil_sea_ice_reference_salinity",
            "frazil_maximum_freezing_temperature")),
        constants.OCEAN["rho_sw"], dt, configs["config_frazil_ice_porosity"])
    freeze = land_ice.words(
        *(configs[f"config_open_ocean_freezing_temperature_coeff_{x}"] for x in ("0", "S", "p", "pS")),
        1.0 / (float(configs[_MUSHY]) or 1.0),  # 0 without open-ocean frazil only (check_config): not read
        *(configs[f"config_land_ice_cavity_freezing_temperature_coeff_{x}"] for x in ("0", "S", "p", "pS")), 0.0)
    ice, bottom = land_ice.pressure_on(configs), mesh["maxLevelCell"]
    n, group = int(mesh["nCellsArray"][1]), tracers["activeTracers"]
    accumulated = [state[f"{name}{level}"] for level in ("@2", "") for name in (
        "accumulatedFrazilIceMass", "accumulatedFrazilIceSalinity", "accumulatedLandIceFrazilMass")]
    _launch("ocn_frazil_build_arrays_e3sm", n, (
        f["frazilLayerThicknessTendency"], f["frazilTemperatureTendency"], f["frazilSalinityTendency"],
        f["lowSalinityFrazilIce"], f["frazilIceFreshwaterFlux"], *accumulated, state["layerThickness"], state["ssh"],
        group, d["zMid"], d["density"], d["pressure"], f["landIceMask"] if ice else bottom,
        f["landIceFloatingMask"] if ice else bottom, bottom, params, freeze, i32(n), i32(mesh["nVertLevels"]),
        i32(group.shape[2]), i32(tracers["index_temperature"]), i32(tracers["index_salinity"]),
        i32(bool(configs["config_frazil_in_open_ocean"])), i32(bool(configs["config_frazil_under_land_ice"])),
        i32(ice), i32(bool(configs["config_use_frazil_ice_porosity"])), i32(carry_skipped(configs)),
        i32(close_melt_heat(configs))))
    if configs["config_frazil_use_surface_pressure"]:
        _launch("ocn_frazil_surface_pressure_e3sm", n, (
            f["frazilSurfacePressure"], state["accumulatedFrazilIceMass@2"], i32(n),
            np.float64(constants.framework_constants(configs)["gravity"])))


def land_ice_total(*, n: int, forcing: dict) -> None:
    """``landIceFreshwaterFluxTotal``: the melt and the frazil under the floating ice."""
    f = forcing
    _launch("ocn_frazil_land_ice_total_e3sm", n, (
        f["landIceFreshwaterFluxTotal"], f["landIceFreshwaterFlux"], f["landIceFloatingMask"],
        f["frazilIceFreshwaterFlux"], np.int32(n)))
