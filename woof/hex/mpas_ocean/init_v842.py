"""MPAS-Ocean v8.4.2: the init mode on the GPU.

:func:`init_mode_run` is ``ocn_init_mode_run``'s case setup
(``mpas_ocn_init_mode.F:257-271``) for one block, for the idealised cases this
port carries (:data:`CASES`); any other ``config_init_configuration`` is
refused by name. The shared machinery the cases and the realistic
configurations call is public too:

- :func:`vertical_grid`: ``ocn_generate_vertical_grid`` (uniform, 60layerPHC,
  42layerWOCE, 100layerACMEv1, 1dCVTgenerator);
- :func:`alter_bottom_depth_for_pbcs`: ``ocn_alter_bottomDepth_for_pbcs`` on
  every column (``config_alter_ICs_for_pbcs``, ``config_pbc_alteration_type``,
  ``config_min_pbc_fraction``);
- :func:`thickness_from_bottom_depth`:
  ``ocn_compute_layerThickness_zMid_from_bottomDepth`` on every column;
- :func:`compute_haney_number`: ``ocn_compute_Haney_number`` (rx1 at edges and
  cells, and its global maximum);
- :func:`vertical_grid_with_max_rx1`: ``ocn_init_vertical_grid_with_max_rx1``
  and its ``constrain_rx1_layer`` (the vertical grid under land ice smoothed
  and thickened until rx1 is at most ``config_rx1_max``; ``config_rx1_*``).
  ``isomip_plus`` calls it through ``ocn_init_ssh_and_landIcePressure``;
  ``global_ocean`` is not ported, and the routine is public for a caller
  that sets the ssh, bottom depth and land ice itself;
- :func:`mark_boundaries` and :func:`mark_max_level_cell`: the cell markers
  (``mpas_ocn_init_cell_markers.F``);
- :func:`max_mesh_density` and :func:`compute_mesh_scaling`: the forward
  mode's maximum mesh density and ``ocn_init_routines_compute_mesh_scaling``
  (``config_hmix_scaleWithMesh``, ``config_maxMeshDensity``).

:func:`setup_isomip_plus` takes the topography file's fields as arrays
(``pools['topography']``; :func:`woof.hex.mpas_ocean.stream_io_v842.read_isomip_plus_topography`
reads the file). It covers ``ocn_init_ssh_and_landIcePressure``'s vertical grid
and balance for all three ``config_iterative_init_variable`` values (with
``ocn_init_interpolation_bilinear_horiz_2D`` and ``ocn_init_interpolation_linear_vert``),
and the restoring, evaporation, Coriolis and Haney fields.
``config_isomip_plus_minimum_levels`` above ``nVertLevels`` is refused: v8.4.2
reads ``refBottomDepth`` past its end.

Two departures where v8.4.2 reads out of bounds: a soma or ziso column
shallower than the first level (the source then reads ``refBottomDepth(0)``)
keeps its depth here, with ``maxLevelCell`` 0. The idealised cases call
``ocn_generate_vertical_grid`` without a config pool, so the 1dCVTgenerator
grid (which stops without one upstream) is refused for them.

The kernels (``init_v842.cu``) are held word for word to v8.4.2, the init mode
compiled verbatim with gfortran ``-O0 -ffp-contract=off`` at RKIND 4 and 8
(``tools/mpas_ocean_oracle/run_init.F90``, ``tests/test_mpas_ocean_init_parity.py``).
The global extents MPAS takes with ``minval``/``maxval`` and ``mpas_dmpar_min/max_real``
are taken here on the host (a minimum or maximum is exact in any order).

libm (decision D4 of the MPAS-Ocean plan): at RKIND 8 baroclinic_channel,
internal_waves, soma and ziso (:data:`TRIG_CASES`) call binary64 ``sin`` or
``cos``, whose glibc words (IBM's, LGPL, not correctly rounded) only
the opt-in transcription gives. Exact mode (``config_physics_mode = 'exact'``)
uses it and is refused without ``WOOF_GLIBC239_LIBM64=1``; correct mode (the
default) calls the correctly rounded ``sin`` and ``cos`` (``f64cr.cuh``,
CORE-MATH's ``cr_cos``), which differ from glibc's by one unit in the last place
on a small share of arguments. RKIND 4 and every other libm call are glibc's
words in both modes.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal

from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SOURCE_FILES = (
    "src/core_ocean/mode_init/mpas_ocn_init_mode.F:257-271",
    "src/core_ocean/mode_init/mpas_ocn_init_vertical_grids.F:76-1076",
    "src/core_ocean/mode_init/mpas_ocn_init_cell_markers.F",
    "src/core_ocean/mode_init/mpas_ocn_init_baroclinic_channel.F",
    "src/core_ocean/mode_init/mpas_ocn_init_lock_exchange.F",
    "src/core_ocean/mode_init/mpas_ocn_init_overflow.F",
    "src/core_ocean/mode_init/mpas_ocn_init_internal_waves.F",
    "src/core_ocean/mode_init/mpas_ocn_init_sea_mount.F",
    "src/core_ocean/mode_init/mpas_ocn_init_soma.F",
    "src/core_ocean/mode_init/mpas_ocn_init_ziso.F",
    "src/core_ocean/mode_init/mpas_ocn_init_isomip_plus.F",
    "src/core_ocean/mode_init/mpas_ocn_init_ssh_and_landIcePressure.F",
    "src/core_ocean/mode_init/mpas_ocn_init_interpolation.F:88-156,316-380,480-526",
    "src/core_ocean/shared/mpas_ocn_init_routines.F:323-365",
    "src/core_ocean/mode_forward/mpas_ocn_forward_mode.F:296-308",
)
MODULE_OPTIONS = COMPILE_OPTIONS
MATH_HEADERS = {"r4": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "sfire_libm.cuh"),
                "r8": ("glibc_flt64.cuh", "cr_tanh_flt64.cuh", "f64cr.cuh")}
_BLOCK = 128

#: the idealised cases this port carries (config_init_configuration)
CASES = ("baroclinic_channel", "lock_exchange", "overflow", "internal_waves", "sea_mount", "soma", "ziso",
         "isomip_plus")
#: the cases whose RKIND 8 setup calls binary64 sin or cos
TRIG_CASES = ("baroclinic_channel", "internal_waves", "soma", "ziso")
#: ocn_generate_vertical_grid's grid types, as the kernel numbers them
GRIDS = {"uniform": 0, "60layerPHC": 1, "42layerWOCE": 2, "100layerACMEv1": 3, "1dCVTgenerator": 4}
#: the fixed grids' layer counts (the source stops on any other)
FIXED_GRID_LEVELS = {"60layerPHC": 60, "42layerWOCE": 42, "100layerACMEv1": 100}
PBC_TYPES = {"partial_cell": 0, "full_cell": 1}
#: Registry defaults (v8.4.2, src/core_ocean/mode_init/Registry*.xml) of the configs read here
DEFAULT_CONFIGS = {
    "config_init_configuration": "none", "config_vertical_grid": "uniform",
    "config_1dCVTgenerator_stretch1": 1.0770, "config_1dCVTgenerator_stretch2": 1.0275,
    "config_1dCVTgenerator_dzSeed": 1.2,
    "config_alter_ICs_for_pbcs": False, "config_pbc_alteration_type": "full_cell", "config_min_pbc_fraction": 0.10,
    "config_hmix_scaleWithMesh": False, "config_maxMeshDensity": -1.0,
    "config_rx1_outer_iter_count": 20, "config_rx1_inner_iter_count": 10, "config_rx1_init_inner_weight": 0.1,
    "config_rx1_max": 5.0, "config_rx1_horiz_smooth_weight": 1.0, "config_rx1_vert_smooth_weight": 1.0,
    "config_rx1_slope_weight": 1e-1, "config_rx1_zstar_weight": 1.0, "config_rx1_horiz_smooth_open_ocean_cells": 20,
    "config_rx1_min_levels": 3, "config_rx1_min_layer_thickness": 1.0,
    "config_baroclinic_channel_use_distances": False,
    "config_baroclinic_channel_surface_temperature": 13.1, "config_baroclinic_channel_bottom_temperature": 10.1,
    "config_baroclinic_channel_temperature_difference": 1.2,
    "config_baroclinic_channel_gradient_width_frac": 0.08, "config_baroclinic_channel_gradient_width_dist": 40e3,
    "config_baroclinic_channel_bottom_depth": 1000.0, "config_baroclinic_channel_salinity": 35.0,
    "config_baroclinic_channel_coriolis_parameter": -1.2e-4,
    "config_lock_exchange_bottom_depth": 20.0,
    "config_lock_exchange_cold_temperature": 5.0, "config_lock_exchange_warm_temperature": 30.0,
    "config_lock_exchange_direction": "y", "config_lock_exchange_salinity": 35.0,
    "config_lock_exchange_layer_type": "z-level", "config_lock_exchange_isopycnal_min_thickness": 0.01,
    "config_overflow_use_distances": False,
    "config_overflow_bottom_depth": 2000.0, "config_overflow_ridge_depth": 500.0,
    "config_overflow_plug_temperature": 10.0, "config_overflow_domain_temperature": 20.0,
    "config_overflow_salinity": 35.0, "config_overflow_plug_width_frac": 0.10,
    "config_overflow_slope_center_frac": 0.20, "config_overflow_slope_width_frac": 0.05,
    "config_overflow_plug_width_dist": 20e3, "config_overflow_slope_center_dist": 40e3,
    "config_overflow_slope_width_dist": 7e3, "config_overflow_layer_type": "z-level",
    "config_overflow_isopycnal_min_thickness": 0.01,
    "config_write_cull_cell_mask": True, "config_use_debugTracers": False, "config_eos_linear_alpha": 0.2,
    "config_internal_waves_use_distances": False, "config_internal_waves_surface_temperature": 20.1,
    "config_internal_waves_bottom_temperature": 10.1, "config_internal_waves_temperature_difference": 2.0,
    "config_internal_waves_amplitude_width_frac": 0.33, "config_internal_waves_amplitude_width_dist": 50e3,
    "config_internal_waves_bottom_depth": 500.0, "config_internal_waves_salinity": 35.0,
    "config_internal_waves_layer_type": "z-level", "config_internal_waves_isopycnal_displacement": 125.0,
    "config_sea_mount_layer_type": "sigma", "config_sea_mount_stratification_type": "exponential",
    "config_sea_mount_density_coef_linear": 1024.0, "config_sea_mount_density_coef_exp": 1028.0,
    "config_sea_mount_density_gradient_linear": 0.1, "config_sea_mount_density_gradient_exp": 3.0,
    "config_sea_mount_density_depth_linear": 4500.0, "config_sea_mount_density_depth_exp": 500.0,
    "config_sea_mount_density_ref": 1028.0, "config_sea_mount_density_Tref": 5.0,
    "config_sea_mount_density_alpha": 0.2, "config_sea_mount_bottom_depth": 5000.0,
    "config_sea_mount_height": 4500.0, "config_sea_mount_radius": 10.0e3, "config_sea_mount_width": 40.0e3,
    "config_sea_mount_salinity": 35.0, "config_sea_mount_coriolis_parameter": -1.0e-4,
    "config_soma_vert_levels": 100, "config_soma_domain_width": 1.25e6, "config_soma_center_latitude": 35.0,
    "config_soma_center_longitude": 0.0, "config_soma_phi": 0.1, "config_soma_bottom_depth": 2500.0,
    "config_soma_shelf_width": -0.4, "config_soma_shelf_depth": 100.0, "config_soma_ref_density": 1000.0,
    "config_soma_density_difference": 4.0, "config_soma_thermocline_depth": 300.0,
    "config_soma_density_difference_linear": 0.05, "config_soma_surface_temperature": 20.0,
    "config_soma_surface_salinity": 33.0, "config_soma_use_surface_temp_restoring": False,
    "config_soma_surface_temp_restoring_at_center_latitude": 7.5,
    "config_soma_surface_temp_restoring_latitude_gradient": 0.5, "config_soma_restoring_temp_piston_vel": 1.0e-5,
    "config_ziso_vert_levels": 100, "config_ziso_add_easterly_wind_stress_ASF": False,
    "config_ziso_wind_transition_position": 800000.0, "config_ziso_antarctic_shelf_front_width": 600000.0,
    "config_ziso_wind_stress_shelf_front_max": -0.05, "config_ziso_use_slopping_bathymetry": False,
    "config_ziso_meridional_extent": 2.0e6, "config_ziso_bottom_depth": 2500.0, "config_ziso_shelf_depth": 500.0,
    "config_ziso_slope_half_width": 1.0e5, "config_ziso_slope_center_position": 5.0e5,
    "config_ziso_reference_coriolis": -1e-4, "config_ziso_coriolis_gradient": 1e-11,
    "config_ziso_wind_stress_max": 0.2, "config_ziso_mean_restoring_temp": 3.0,
    "config_ziso_restoring_temp_dev_ta": 2.0, "config_ziso_restoring_temp_dev_tb": 2.0,
    "config_ziso_restoring_temp_tau": 30.0, "config_ziso_restoring_temp_piston_vel": 1.93e-5,
    "config_ziso_restoring_temp_ze": 1250.0, "config_ziso_restoring_sponge_l": 8.0e4,
    "config_ziso_initial_temp_t1": 6.0, "config_ziso_initial_temp_t2": 3.6, "config_ziso_initial_temp_h1": 300.0,
    "config_ziso_initial_temp_mt": 7.5e-5, "config_ziso_frazil_enable": False,
    "config_ziso_frazil_temperature_anomaly": -3.0,
    "config_vert_levels": -1, "config_density0": 1026.0, "config_land_ice_flux_mode": "off",
    "config_iterative_init_variable": "landIcePressure", "config_use_rx1_constraint": False,
    "config_isomip_plus_vert_levels": 36, "config_isomip_plus_vertical_level_distribution": "constant",
    "config_isomip_plus_max_bottom_depth": -720.0, "config_isomip_plus_minimum_levels": 3,
    "config_isomip_plus_min_column_thickness": 10.0, "config_isomip_plus_min_ocean_fraction": 0.5,
    "config_isomip_plus_topography_file": "input_geometry_processed.nc",
    "config_isomip_plus_init_top_temp": -1.9, "config_isomip_plus_init_bot_temp": -1.9,
    "config_isomip_plus_init_top_sal": 33.8, "config_isomip_plus_init_bot_sal": 34.5,
    "config_isomip_plus_restore_top_temp": -1.9, "config_isomip_plus_restore_bot_temp": 1.0,
    "config_isomip_plus_restore_top_sal": 33.8, "config_isomip_plus_restore_bot_sal": 34.7,
    "config_isomip_plus_restore_rate": 10.0, "config_isomip_plus_restore_evap_rate": 200.0,
    "config_isomip_plus_restore_xMin": 790.0e3, "config_isomip_plus_restore_xMax": 800.0e3,
    "config_isomip_plus_coriolis_parameter": -1.409e-4, "config_isomip_plus_effective_density": 1026.0,
}


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def _config(configs: dict, name: str):
    return configs.get(name, DEFAULT_CONFIGS[name])


def trig_glibc(configs: dict) -> bool:
    """Whether the RKIND 8 kernels call glibc's binary64 sin/cos (exact mode, which
    needs the opt-in) rather than the correctly rounded ones (correct mode)."""
    return not quirk_corrections.all_on(configs)


def module_source(precision: str = "r4", trig: str = "cr") -> str:
    """The kernel unit; at RKIND 8 ``trig`` picks glibc's binary64 sin/cos
    (``'glibc'``, the opt-in transcription) or the correctly rounded ones (``'cr'``)."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    math = "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS[precision])
    body = files("woof.hex.mpas_ocean").joinpath("init_v842.cu").read_text(encoding="utf-8")
    if precision == "r4":
        return math + "\n" + body
    prelude = "#define MPAS_RKIND8 1\n"
    if trig == "glibc":
        from woof.core import glibc239_gpu
        prelude += "#define INIT_TRIG_GLIBC 1\n" + glibc239_gpu.header_text()
    return prelude + math + "\n" + body


def _route() -> str | None:
    """The process's glibc-named trig (glibc239_gpu.route): a cache key, so glibc and exact-cr kernels never mix."""
    from woof.core import glibc239_gpu
    return glibc239_gpu.route()


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...], trig: str, route: str | None = None):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision, trig), options, None,
                                   f"ocn_init_v842_{precision}_{trig}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(precision: str, name: str, n: int, args: tuple, trig: str = "cr") -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, precision, launch_options(), trig if precision == "r8" else "cr",
                   _route() if precision == "r8" and trig == "glibc" else None) \
            .get_function(name)(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def _trig(configs: dict, precision: str, what: str) -> str:
    """The binary64 trig the unit calls: refused in exact mode without the opt-in."""
    if precision != "r8" or not trig_glibc(configs):
        return "cr"
    from woof.hex.mpas_ice import rkind
    if not rkind.trig64():
        _refuse(quirk_corrections.MODE_KEY, "exact", rkind.trig_refusal(what),
                "config_physics_mode = 'correct' (correctly rounded sin/cos), or WOOF_GLIBC239_LIBM64=1")
    return "glibc"


def _host_min(array, n: int, start: float) -> float:
    """``min(start, minval(array(1:n)))`` (exact in any order)."""
    import cupy as cp
    real = array.dtype.type
    lo = real(start)
    if n > 0:
        v = real(cp.asnumpy(array[:n]).min())
        lo = v if v < lo else lo
    return lo


def _host_max(array, n: int, start: float) -> float:
    import cupy as cp
    real = array.dtype.type
    hi = real(start)
    if n > 0:
        v = real(cp.asnumpy(array[:n]).max())
        hi = v if v > hi else hi
    return hi


def vertical_grid(grid_type: str, interface_locations, configs: dict | None = None) -> None:
    """``ocn_generate_vertical_grid(grid_type, interface_locations[, configPool])`` in place."""
    configs = configs or {}
    if grid_type not in GRIDS:
        _refuse("config_vertical_grid", grid_type,
                "v8.4.2 generates no grid for it (a warning) and the case reads an unset grid",
                f"config_vertical_grid one of {sorted(GRIDS)}")
    n = int(interface_locations.shape[0])
    if grid_type in FIXED_GRID_LEVELS and n != FIXED_GRID_LEVELS[grid_type] + 1:
        _refuse("config_vertical_grid", grid_type, f"the grid has {FIXED_GRID_LEVELS[grid_type]} layers, "
                f"not {n - 1} (v8.4.2 stops)", f"nVertLevels = {FIXED_GRID_LEVELS[grid_type]}")
    precision = _precision_of(interface_locations)
    real = PRECISIONS[precision]
    _launch(precision, "ocn_init_vertical_grid_v842", 1, (
        interface_locations, np.int32(GRIDS[grid_type]), np.int32(n),
        real(_config(configs, "config_1dCVTgenerator_stretch1")),
        real(_config(configs, "config_1dCVTgenerator_stretch2")),
        real(_config(configs, "config_1dCVTgenerator_dzSeed"))))


def alter_bottom_depth_for_pbcs(*, bottom_depth, max_level_cell, ref_bottom_depth, configs: dict, n: int,
                                ierr=None) -> None:
    """``ocn_alter_bottomDepth_for_pbcs`` on columns ``0..n-1``, in place (``ierr`` 0 per column)."""
    import cupy as cp
    kind = _config(configs, "config_pbc_alteration_type")
    alter = bool(_config(configs, "config_alter_ICs_for_pbcs"))
    if alter and kind not in PBC_TYPES:
        _refuse("config_pbc_alteration_type", kind, "v8.4.2 logs an error and its caller stops",
                "config_pbc_alteration_type = 'partial_cell' | 'full_cell'")
    precision = _precision_of(bottom_depth)
    real = PRECISIONS[precision]
    err = ierr if ierr is not None else cp.empty(max(n, 1), np.int32)
    _launch(precision, "ocn_init_alter_pbcs_v842", n, (
        bottom_depth, max_level_cell, err, ref_bottom_depth, np.int32(n), np.int32(alter),
        np.int32(PBC_TYPES.get(kind, 1)), real(_config(configs, "config_min_pbc_fraction"))))


def thickness_from_bottom_depth(*, layer_thickness, z_mid, ref_bottom_depth, bottom_depth, max_level_cell, n: int,
                                resting_thickness=None, ssh=None) -> None:
    """``ocn_compute_layerThickness_zMid_from_bottomDepth`` on columns ``0..n-1``."""
    if ssh is not None and resting_thickness is None:
        raise ValueError("ssh needs resting_thickness (v8.4.2 returns an error)")
    precision = _precision_of(layer_thickness)
    _launch(precision, "ocn_init_thickness_from_bottom_depth_v842", n, (
        layer_thickness, z_mid, resting_thickness, ssh, ref_bottom_depth, bottom_depth, max_level_cell,
        np.int32(n), np.int32(layer_thickness.shape[1])))


_SIDES = {"north": 0, "south": 1, "east": 2, "west": 3}


def mark_boundaries(*, mesh: dict, sides: dict, edge_min: float) -> None:
    """``ocn_mark_<side>_boundary(meshPool, bound, edgeMin)`` for each ``side: bound``, in order,
    over every cell (``nCells``); nothing without ``cullCell``. On a sphere v8.4.2 warns and marks anyway."""
    cull = mesh.get("cullCell")
    if cull is None:
        return
    n = int(mesh["nCells"])
    for side, bound in sides.items():
        coord = mesh["yCell"] if side in ("north", "south") else mesh["xCell"]
        precision = _precision_of(coord)
        real = PRECISIONS[precision]
        _launch(precision, "ocn_init_mark_cells_v842", n, (
            cull, coord, mesh["maxLevelCell"], np.int32(n), np.int32(_SIDES[side]), real(bound), real(edge_min)))


def mark_max_level_cell(*, mesh: dict) -> None:
    """``ocn_mark_maxlevelcell``: cull every cell with no level."""
    cull = mesh.get("cullCell")
    if cull is None:
        return
    n = int(mesh["nCells"])
    coord = mesh["xCell"]
    precision = _precision_of(coord)
    _launch(precision, "ocn_init_mark_cells_v842", n, (
        cull, coord, mesh["maxLevelCell"], np.int32(n), np.int32(4), PRECISIONS[precision](0), PRECISIONS[precision](0)))


def max_mesh_density(*, mesh: dict, configs: dict) -> float:
    """``config_maxMeshDensity`` as ``ocn_forward_mode_init`` settles it: its own value when
    not negative, else the largest ``meshDensity`` (every element, the block's array as allocated)."""
    density = mesh["meshDensity"]
    real = density.dtype.type
    value = real(_config(configs, "config_maxMeshDensity"))
    if value < 0:
        value = _host_max(density, int(density.shape[0]), -1.0)
    return value


def compute_mesh_scaling(*, mesh: dict, configs: dict) -> None:
    """``ocn_init_routines_compute_mesh_scaling(meshPool, config_hmix_scaleWithMesh,
    max_mesh_density)`` in place on ``meshScalingDel2``, ``meshScalingDel4`` and ``meshScaling``."""
    del2, del4, scaling = mesh["meshScalingDel2"], mesh["meshScalingDel4"], mesh["meshScaling"]
    precision = _precision_of(del2)
    real = PRECISIONS[precision]
    for a in (del2, del4, scaling):
        _launch(precision, "ocn_init_fill_v842", int(a.shape[0]), (a, real(1.0), np.int32(a.shape[0])))
    if bool(_config(configs, "config_hmix_scaleWithMesh")):
        n_edges = int(mesh["nEdges"])
        _launch(precision, "ocn_init_mesh_scaling_v842", n_edges, (
            del2, del4, scaling, mesh["meshDensity"], mesh["cellsOnEdge"], np.int32(n_edges),
            real(max_mesh_density(mesh=mesh, configs=configs))))


#: the chunk count of the ordered extrema (each chunk a contiguous run of words)
_CHUNKS = 256


def _cell_edges(cells_on_edge, n_cells: int):
    """The (edge, side) pairs naming each cell 1..nCells as ``cellsOnEdge(side+1, edge)``,
    in edge order (``2 * iEdge + side``), as a row pointer and entries on the device:
    a cell's updates from the source's edge loops in the source's order."""
    import cupy as cp
    coe = cp.asnumpy(cells_on_edge).reshape(-1, 2)[:-1].astype(np.int64)
    entries = np.arange(coe.size, dtype=np.int64)
    cells = coe.ravel()
    keep = (cells >= 1) & (cells <= n_cells)
    cells, entries = cells[keep] - 1, entries[keep]
    order = np.lexsort((entries, cells))
    ptr = np.zeros(n_cells + 1, np.int64)
    np.cumsum(np.bincount(cells, minlength=n_cells), out=ptr[1:])
    return cp.asarray(ptr.astype(np.int32)), cp.asarray(entries[order].astype(np.int32))


def _extreme(out, a, n: int, start: float, want_max: bool) -> None:
    """``out = MAX(start, maxval(a(1:n)))`` (``MIN``/``minval`` for not ``want_max``) on the
    device: chunks in memory order, combined in order (the sequential scan's word)."""
    import cupy as cp
    precision = _precision_of(a)
    real = PRECISIONS[precision]
    chunk = max(1, -(-n // _CHUNKS))
    part, has = cp.empty(_CHUNKS, real), cp.empty(_CHUNKS, np.int32)
    _launch(precision, "ocn_init_chunk_extreme_v842", _CHUNKS, (
        part, has, a, np.int32(n), np.int32(chunk), np.int32(_CHUNKS), np.int32(want_max), real(start)))
    _launch(precision, "ocn_init_finish_extreme_v842", 1, (
        out, part, has, np.int32(_CHUNKS), real(start), np.int32(want_max)))


def compute_haney_number(*, mesh: dict, state: dict, diagnostics: dict) -> None:
    """``ocn_compute_Haney_number`` for one block, in place on ``diagnostics``'s
    ``rx1Edge``, ``rx1Cell``, ``rx1MaxEdge``, ``rx1MaxCell`` and ``globalRx1Max``
    (from ``diagnostics['zMid']``, ``state['ssh']``, ``maxLevelCell``, ``cellsOnEdge``)."""
    n_cells, n_edges, nl = int(mesh["nCells"]), int(mesh["nEdges"]), int(mesh["nVertLevels"])
    rx1_edge = diagnostics["rx1Edge"]
    precision = _precision_of(rx1_edge)
    ptr, entries = _cell_edges(mesh["cellsOnEdge"], n_cells)
    _launch(precision, "ocn_init_haney_edges_v842", n_edges + 1, (
        rx1_edge, diagnostics["rx1MaxEdge"], diagnostics["zMid"], state["ssh"], mesh["maxLevelCell"],
        mesh["cellsOnEdge"], np.int32(n_cells), np.int32(n_edges), np.int32(nl)))
    _launch(precision, "ocn_init_haney_cells_v842", n_cells + 1, (
        diagnostics["rx1Cell"], diagnostics["rx1MaxCell"], rx1_edge, mesh["maxLevelCell"], mesh["cellsOnEdge"],
        ptr, entries, np.int32(n_cells), np.int32(nl)))
    # the per-level maxima are only logged; globalRx1Max ends as the edges' maximum
    _extreme(diagnostics["globalRx1Max"], diagnostics["rx1MaxEdge"], n_edges + 1, 0.0, True)


def vertical_grid_with_max_rx1(*, pools: dict, configs: dict) -> None:
    """``ocn_init_vertical_grid_with_max_rx1`` for one block, in place: ``mesh``'s
    ``maxLevelCell``, ``bottomDepth`` (and ``cullCell`` read when present);
    ``state``'s ``layerThickness``; ``verticalMesh``'s ``restingThickness``;
    ``diagnostics``' ``zMid``, ``verticalStretch``, ``rx1InitSmoothingMask``,
    ``rx1Edge``, ``globalRx1Max``, ``globalVerticalStretchMin`` and ``...Max``;
    from ``state['ssh']``, ``forcing['landIceFraction']``, ``refBottomDepth`` and
    ``refLayerThickness``. The scratch fields are this call's own, filled with the
    largest real as the oracle's allocation fills them (the garbage column reads them)."""
    import cupy as cp
    mesh, state, vmesh, diag = pools["mesh"], pools["state"], pools["verticalMesh"], pools["diagnostics"]
    kind = _config(configs, "config_pbc_alteration_type")
    alter = bool(_config(configs, "config_alter_ICs_for_pbcs"))
    if alter and kind not in PBC_TYPES:
        _refuse("config_pbc_alteration_type", kind, "v8.4.2 logs an error and the rx1 grid stops",
                "config_pbc_alteration_type = 'partial_cell' | 'full_cell'")
    n_cells, n_edges, nl = int(mesh["nCells"]), int(mesh["nEdges"]), int(mesh["nVertLevels"])
    n1 = n_cells + 1
    max_edges = int(mesh["cellsOnCell"].shape[1])
    ssh, bd, mlc = state["ssh"], mesh["bottomDepth"], mesh["maxLevelCell"]
    vs, mask, zmid = diag["verticalStretch"], diag["rx1InitSmoothingMask"], diag["zMid"]
    ref_lt, ref_bd = vmesh["refLayerThickness"], mesh["refBottomDepth"]
    precision = _precision_of(ssh)
    real = PRECISIONS[precision]
    i32 = np.int32
    outer = int(_config(configs, "config_rx1_outer_iter_count"))
    inner = int(_config(configs, "config_rx1_inner_iter_count"))
    init_inner = real(_config(configs, "config_rx1_init_inner_weight"))
    rx1_max = real(_config(configs, "config_rx1_max"))
    weights = [real(_config(configs, f"config_rx1_{w}_weight")) for w in ("horiz_smooth", "slope", "vert_smooth",
                                                                          "zstar")]
    open_cells = int(_config(configs, "config_rx1_horiz_smooth_open_ocean_cells"))
    min_levels = int(_config(configs, "config_rx1_min_levels"))
    min_lt = real(_config(configs, "config_rx1_min_layer_thickness"))
    huge = float(np.finfo(real).max)

    def scratch(*shape):
        a = cp.empty(shape, real)
        _fill(a, huge)
        return a

    z_interface, z_top, z_bot = scratch(n1, nl + 1), scratch(n1), scratch(n1)
    ptr, entries = _cell_edges(mesh["cellsOnEdge"], n_cells)
    _launch(precision, "ocn_init_rx1_mask_v842", n1, (
        mlc, mask, mesh.get("cullCell"), pools["forcing"]["landIceFraction"], i32(n_cells)))
    # the driver's own smoothingMaskNewScratch when given (the oracle's integer scratch keeps its words)
    mask_new = pools.get("scratch", {}).get("smoothingMaskNewScratch")
    mask_new = cp.empty(n1, np.int32) if mask_new is None else mask_new
    for _ in range(open_cells):
        _launch(precision, "ocn_init_copy_int_v842", n1, (mask_new, mask, i32(n1)))
        _launch(precision, "ocn_init_rx1_expand_v842", n_cells, (
            mask_new, mask, mlc, mesh["nEdgesOnCell"], mesh["cellsOnCell"], i32(n_cells), i32(max_edges)))
        _launch(precision, "ocn_init_copy_int_v842", n1, (mask, mask_new, i32(n1)))
    _launch(precision, "ocn_init_rx1_columns_v842", n_cells, (
        z_interface, vs, bd, mlc, ssh, ref_bd, ref_lt, i32(n_cells), i32(nl)))
    goal_stretch, goal_weight = scratch(n1, nl), scratch(n1, nl)
    z_bot_new = scratch(n1)
    one = real(1.0)
    for it in range(1, outer + 1):
        for _ in range(2):
            _launch(precision, "ocn_init_rx1_goal_v842", n_cells, (
                goal_stretch, goal_weight, vs, z_interface, ssh, bd, mlc, mask, mesh["nEdgesOnCell"],
                mesh["cellsOnCell"], i32(n_cells), i32(nl), i32(max_edges), *weights))
            _launch(precision, "ocn_init_rx1_apply_goal_v842", n_cells, (
                vs, goal_stretch, goal_weight, mask, ref_lt, i32(n_cells), i32(nl), min_lt))
        _launch(precision, "ocn_init_rx1_outer_start_v842", n1, (z_top, mlc, ssh, mask, i32(n_cells), i32(nl)))
        weight = one if outer == 1 else (real(it) - one) / (real(outer) - one)
        for k in range(1, nl + 1):
            _launch(precision, "ocn_init_rx1_layer_v842", n1, (
                z_interface, z_bot, mlc, vs, bd, mask, ref_lt, i32(n_cells), i32(nl), i32(k),
                i32(k >= min_levels), real(weight), min_lt))
            goal = real(2.0) * rx1_max if k == 1 else rx1_max
            for jt in range(1, inner + 1):
                w = one if inner == 1 else (real(jt) - one) / (real(inner) - one)
                w = (one - w) * init_inner + w
                _launch(precision, "ocn_init_rx1_constrain_v842", n1, (
                    z_bot_new, z_bot, z_top, bd, mlc, mask, mesh["cellsOnEdge"], ptr, entries, i32(n_cells),
                    real(goal), i32(k > min_levels)))
                _launch(precision, "ocn_init_rx1_relax_v842", n1, (z_bot, z_bot_new, mask, i32(n_cells), real(w)))
            _launch(precision, "ocn_init_rx1_layer_end_v842", n1, (
                vs, z_interface, z_top, zmid, z_bot, mask, ref_lt, i32(n_cells), i32(nl), i32(k)))
        _launch(precision, "ocn_init_rx1_outer_end_v842", n1, (mlc, mask, i32(n_cells), i32(nl)))
        _launch(precision, "ocn_init_rx1_edges_v842", n_edges + 1, (
            diag["rx1Edge"], zmid, ssh, mlc, mesh["cellsOnEdge"], i32(n_cells), i32(n_edges), i32(nl)))
        _extreme(diag["globalRx1Max"], diag["rx1Edge"], (n_edges + 1) * nl, -1e30, True)
        _stretch_extremes(diag, vs, mlc, n_cells, nl)
    _launch(precision, "ocn_init_rx1_finish_v842", n_cells, (
        bd, mlc, zmid, state["layerThickness"], vmesh["restingThickness"], vs, z_interface, ssh, mask, ref_bd,
        ref_lt, i32(n_cells), i32(nl), i32(alter), i32(PBC_TYPES.get(kind, 1)),
        real(_config(configs, "config_min_pbc_fraction"))))


def _stretch_extremes(diag: dict, vs, mlc, n_cells: int, nl: int) -> None:
    """``globalVerticalStretchMin``/``Max``: the running extrema from +-1e30 over levels
    1..maxLevelCell of the cells with maxLevelCell > 0, in order."""
    import cupy as cp
    precision = _precision_of(vs)
    real = PRECISIONS[precision]
    chunk = max(1, -(-n_cells // _CHUNKS))
    lo, hi, has = cp.empty(_CHUNKS, real), cp.empty(_CHUNKS, real), cp.empty(_CHUNKS, np.int32)
    _launch(precision, "ocn_init_chunk_stretch_v842", _CHUNKS, (
        lo, hi, has, vs, mlc, np.int32(n_cells), np.int32(nl), np.int32(chunk), np.int32(_CHUNKS)))
    _launch(precision, "ocn_init_finish_extreme_v842", 1, (
        diag["globalVerticalStretchMin"], lo, has, np.int32(_CHUNKS), real(1e30), np.int32(0)))
    _launch(precision, "ocn_init_finish_extreme_v842", 1, (
        diag["globalVerticalStretchMax"], hi, has, np.int32(_CHUNKS), real(-1e30), np.int32(1)))


def _fill(a, value) -> None:
    if a is not None:
        precision = _precision_of(a)
        _launch(precision, "ocn_init_fill_v842", int(a.size), (a, PRECISIONS[precision](value), np.int32(a.size)))


def _extents(mesh: dict, x: bool = True) -> tuple:
    """The block's minval/maxval over its owned cells and edges, then the global ones (one rank)."""
    n_cells, n_edges = int(mesh["nCellsSolve"]), int(mesh["nEdgesSolve"])
    y_min = _host_min(mesh["yCell"], n_cells, 1.0e10)
    y_max = _host_max(mesh["yCell"], n_cells, -1.0e10)
    x_min = _host_min(mesh["xCell"], n_cells, 1.0e10) if x else None
    x_max = _host_max(mesh["xCell"], n_cells, -1.0e10) if x else None
    edge_min = _host_min(mesh["dcEdge"], n_edges, 1.0e10)
    return x_min, x_max, y_min, y_max, edge_min


def _interfaces(configs: dict, n_levels: int, real):
    import cupy as cp
    if _config(configs, "config_vertical_grid") == "1dCVTgenerator":
        _refuse("config_vertical_grid", "1dCVTgenerator", "the idealised cases pass no config pool to "
                "ocn_generate_vertical_grid, and v8.4.2 stops for the 1d CVT grid without one",
                "config_vertical_grid one of uniform, 60layerPHC, 42layerWOCE, 100layerACMEv1")
    il = cp.empty(n_levels + 1, real)
    vertical_grid(_config(configs, "config_vertical_grid"), il)  # the cases pass no config pool
    return il


def _planar(mesh: dict, case: str) -> None:
    if mesh.get("on_a_sphere", False):
        _refuse("on_a_sphere", True, f"the {case} configuration is planar (v8.4.2 stops)", "a planar mesh")


def _tracer_args(tracers: dict):
    active, debug = tracers.get("activeTracers"), tracers.get("debugTracers")
    n_tracers = int(active.shape[2]) if active is not None else 0
    n_debug = int(debug.shape[2]) if debug is not None else 0
    return active, debug, n_tracers, n_debug


def setup_baroclinic_channel(*, pools: dict, configs: dict) -> None:
    """``ocn_init_setup_baroclinic_channel`` for one block, in place."""
    import cupy as cp
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    _planar(mesh, "baroclinic channel")
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    trig = _trig(configs, precision, "baroclinic_channel's temperature front calls glibc's double sin")
    nl = int(mesh["nVertLevels"])
    il = _interfaces(configs, nl, real)
    x_min, x_max, y_min, y_max, edge_min = _extents(mesh)
    if _config(configs, "config_baroclinic_channel_use_distances"):
        width = real(_config(configs, "config_baroclinic_channel_gradient_width_dist"))
    else:
        width = (y_max - y_min) * real(_config(configs, "config_baroclinic_channel_gradient_width_frac"))
    mark_boundaries(mesh=mesh, sides={"north": y_max, "south": y_min}, edge_min=edge_min)
    depth = real(_config(configs, "config_baroclinic_channel_bottom_depth"))
    _launch(precision, "ocn_init_reference_columns_v842", 1, (
        mesh["refBottomDepth"], vmesh["refZMid"], None, il, depth, np.int32(nl)))
    _fill(mesh["vertCoordMovementWeights"], 1.0)
    active, debug, nt, nd = _tracer_args(tracers)
    extents = cp.asarray(np.array([x_min, x_max, y_min, y_max], real))
    params = cp.asarray(np.array([
        depth, _config(configs, "config_baroclinic_channel_surface_temperature"),
        _config(configs, "config_baroclinic_channel_bottom_temperature"),
        _config(configs, "config_baroclinic_channel_temperature_difference"),
        _config(configs, "config_baroclinic_channel_salinity"), width], real))
    n = int(mesh["nCellsSolve"])
    _launch(precision, "ocn_init_baroclinic_channel_v842", n, (
        active, debug, h, vmesh["restingThickness"], mesh["bottomDepth"], mesh["maxLevelCell"], mesh["xCell"],
        mesh["yCell"], vmesh["refZMid"], mesh["refBottomDepth"], il, extents, params, np.int32(n), np.int32(nl),
        np.int32(nt), np.int32(nd), np.int32(tracers["index_temperature"]), np.int32(tracers["index_salinity"]),
        np.int32(tracers.get("index_tracer1", 1))), trig)
    f = _config(configs, "config_baroclinic_channel_coriolis_parameter")
    for name in ("fCell", "fEdge", "fVertex"):
        _fill(mesh[name], f)


_LOCK_DIRECTIONS = {"x": 0, "y": 1, "z": 2}
_LOCK_LAYERS = {"z-level": 0, "isopycnal": 1}


def setup_lock_exchange(*, pools: dict, configs: dict) -> None:
    """``ocn_init_setup_lock_exchange`` for one block, in place."""
    import cupy as cp
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    _planar(mesh, "lock exchange")
    layer = _config(configs, "config_lock_exchange_layer_type").strip()
    direction = _config(configs, "config_lock_exchange_direction").strip()
    if layer not in _LOCK_LAYERS:
        _refuse("config_lock_exchange_layer_type", layer, "v8.4.2 logs an error and sets no layers",
                "config_lock_exchange_layer_type = 'z-level' | 'isopycnal'")
    if layer == "z-level" and direction not in _LOCK_DIRECTIONS:
        _refuse("config_lock_exchange_direction", direction, "v8.4.2 logs an error and sets no temperature",
                "config_lock_exchange_direction = 'x' | 'y' | 'z'")
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = int(mesh["nVertLevels"])
    il = _interfaces(configs, nl, real)
    x_min, x_max, y_min, y_max, edge_min = _extents(mesh)
    mark_boundaries(mesh=mesh, sides={"north": y_max, "south": y_min}, edge_min=edge_min)
    depth = real(_config(configs, "config_lock_exchange_bottom_depth"))
    active, debug, nt, nd = _tracer_args(tracers)
    extents = cp.asarray(np.array([x_min, x_max, y_min, y_max], real))
    params = cp.asarray(np.array([
        depth, _config(configs, "config_lock_exchange_cold_temperature"),
        _config(configs, "config_lock_exchange_warm_temperature"),
        _config(configs, "config_lock_exchange_salinity"),
        _config(configs, "config_lock_exchange_isopycnal_min_thickness")], real))
    n = int(mesh["nCellsSolve"])
    _launch(precision, "ocn_init_lock_exchange_v842", n, (
        active, debug, h, vmesh["restingThickness"], mesh["bottomDepth"], mesh["maxLevelCell"], mesh["xCell"],
        mesh["yCell"], il, extents, params, np.int32(n), np.int32(nl), np.int32(nt), np.int32(nd),
        np.int32(tracers["index_temperature"]), np.int32(tracers["index_salinity"]),
        np.int32(tracers.get("index_tracer1", 1)), np.int32(_LOCK_LAYERS[layer]),
        np.int32(_LOCK_DIRECTIONS.get(direction, 0))))
    _launch(precision, "ocn_init_reference_columns_v842", 1, (
        mesh["refBottomDepth"], None, mesh["refBottomDepthTopOfCell"], il, depth, np.int32(nl)))
    _fill(mesh["vertCoordMovementWeights"], 1.0)


_OVERFLOW_LAYERS = {"z-level": 0, "sigma": 1, "isopycnal": 2}


def setup_overflow(*, pools: dict, configs: dict) -> None:
    """``ocn_init_setup_overflow`` for one block, in place."""
    import cupy as cp
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    _planar(mesh, "overflow")
    layer = _config(configs, "config_overflow_layer_type").strip()
    if layer not in _OVERFLOW_LAYERS:
        _refuse("config_overflow_layer_type", layer, "v8.4.2 sets neither the levels nor the layers",
                "config_overflow_layer_type = 'z-level' | 'sigma' | 'isopycnal'")
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = int(mesh["nVertLevels"])
    il = _interfaces(configs, nl, real)
    _, _, y_min, y_max, edge_min = _extents(mesh, x=False)
    if _config(configs, "config_overflow_use_distances"):
        plug_width = real(_config(configs, "config_overflow_plug_width_dist"))
        slope_center = y_min + real(_config(configs, "config_overflow_slope_center_dist"))
        slope_width = real(_config(configs, "config_overflow_slope_width_dist"))
    else:
        plug_width = (y_max - y_min) * real(_config(configs, "config_overflow_plug_width_frac"))
        slope_center = y_min + (y_max - y_min) * real(_config(configs, "config_overflow_slope_center_frac"))
        slope_width = (y_max - y_min) * real(_config(configs, "config_overflow_slope_width_frac"))
    mark_boundaries(mesh=mesh, sides={"north": y_max, "south": y_min}, edge_min=edge_min)
    depth = real(_config(configs, "config_overflow_bottom_depth"))
    _launch(precision, "ocn_init_reference_columns_v842", 1, (
        mesh["refBottomDepth"], None, None, il, depth, np.int32(nl)))
    active, debug, nt, nd = _tracer_args(tracers)
    plug_t = real(_config(configs, "config_overflow_plug_temperature"))
    domain_t = real(_config(configs, "config_overflow_domain_temperature"))
    params = cp.asarray(np.array([
        depth, _config(configs, "config_overflow_ridge_depth"), plug_t, domain_t,
        _config(configs, "config_overflow_salinity"), _config(configs, "config_overflow_isopycnal_min_thickness"),
        plug_width, slope_center, slope_width], real))
    n = int(mesh["nCellsSolve"])
    it = np.int32(tracers["index_temperature"])
    _launch(precision, "ocn_init_overflow_v842", n, (
        active, debug, h, vmesh["restingThickness"], mesh["bottomDepth"], mesh["maxLevelCell"], mesh["yCell"],
        mesh["refBottomDepth"], il, y_min, params, np.int32(n), np.int32(nl), np.int32(nt), np.int32(nd), it,
        np.int32(tracers["index_salinity"]), np.int32(tracers.get("index_tracer1", 1)),
        np.int32(_OVERFLOW_LAYERS[layer])))
    if layer == "isopycnal" and active is not None and n > 0:
        _launch(precision, "ocn_init_overflow_isopycnal_temperature_v842", int(active.shape[0]), (
            active, plug_t, domain_t, np.int32(active.shape[0]), np.int32(nl), np.int32(nt), it))
    _fill(mesh["vertCoordMovementWeights"], 1.0)


def _levels(configs: dict, mesh: dict, case: str) -> int:
    """soma and ziso set nVertLevels to their own config (the mesh's dimension, in place): the block's
    arrays are the mesh's, so the two must agree."""
    nl = int(mesh["nVertLevels"])
    knob = f"config_{case}_vert_levels"
    if int(_config(configs, knob)) != nl:
        _refuse(knob, _config(configs, knob), f"v8.4.2 overwrites nVertLevels ({nl}) with it while the "
                "block's arrays keep their size", f"{knob} = nVertLevels = {nl}")
    return nl


def _need(array, knob: str, value, what: str):
    if array is None:
        _refuse(knob, value, f"v8.4.2 writes {what}, which this block does not carry", f"a block with {what}")
    return array


_WAVE_LAYERS = {"z-level": 0, "isopycnal": 1}


def setup_internal_waves(*, pools: dict, configs: dict) -> None:
    """``ocn_init_setup_internal_waves`` for one block, in place."""
    import cupy as cp
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    layer = _config(configs, "config_internal_waves_layer_type").strip()
    if layer not in _WAVE_LAYERS:
        _refuse("config_internal_waves_layer_type", layer, "v8.4.2 sets neither the layers nor the temperature",
                "config_internal_waves_layer_type = 'z-level' | 'isopycnal'")
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = int(mesh["nVertLevels"])
    if nl < 2:
        _refuse("nVertLevels", nl, "internal_waves reads refBottomDepth(nVertLevels-1)", "nVertLevels >= 2")
    trig = _trig(configs, precision, "internal_waves' perturbation calls glibc's double sin and cos")
    il = _interfaces(configs, nl, real)
    _, _, y_min, y_max, edge_min = _extents(mesh)
    y_mid = (y_min + y_max) * real(0.5)
    if _config(configs, "config_internal_waves_use_distances"):
        width = real(_config(configs, "config_internal_waves_amplitude_width_dist"))
    else:
        width = (y_max - y_min) * real(_config(configs, "config_internal_waves_amplitude_width_frac"))
    mark_boundaries(mesh=mesh, sides={"north": y_max, "south": y_min}, edge_min=edge_min)
    depth = real(_config(configs, "config_internal_waves_bottom_depth"))
    _launch(precision, "ocn_init_reference_columns_v842", 1, (
        mesh["refBottomDepth"], vmesh["refZMid"], None, il, depth, np.int32(nl)))
    _fill(mesh["vertCoordMovementWeights"], 1.0)
    active, debug, nt, nd = _tracer_args(tracers)
    params = cp.asarray(np.array([
        depth, _config(configs, "config_internal_waves_surface_temperature"),
        _config(configs, "config_internal_waves_bottom_temperature"),
        _config(configs, "config_internal_waves_temperature_difference"),
        _config(configs, "config_internal_waves_salinity"),
        _config(configs, "config_internal_waves_isopycnal_displacement"), width, y_mid], real))
    n = int(mesh["nCellsSolve"])
    _launch(precision, "ocn_init_internal_waves_v842", n, (
        active, debug, h, vmesh["restingThickness"], mesh["bottomDepth"], mesh["maxLevelCell"], mesh["yCell"],
        vmesh["refZMid"], mesh["refBottomDepth"], il, params, np.int32(n), np.int32(nl), np.int32(nt),
        np.int32(nd), np.int32(tracers["index_temperature"]), np.int32(tracers["index_salinity"]),
        np.int32(tracers.get("index_tracer1", 1)), np.int32(_WAVE_LAYERS[layer])), trig)


_MOUNT_LAYERS = {"z-level": 0, "sigma": 1}
_MOUNT_STRATIFICATIONS = {"linear": 0, "exponential": 1}


def setup_sea_mount(*, pools: dict, configs: dict) -> None:
    """``ocn_init_setup_sea_mount`` for one block, in place."""
    import cupy as cp
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    _planar(mesh, "sea mount")
    layer = _config(configs, "config_sea_mount_layer_type").strip()
    strat = _config(configs, "config_sea_mount_stratification_type").strip()
    if layer not in _MOUNT_LAYERS:
        _refuse("config_sea_mount_layer_type", layer, "v8.4.2 sets neither the levels nor the layers",
                "config_sea_mount_layer_type = 'z-level' | 'sigma'")
    if strat not in _MOUNT_STRATIFICATIONS:
        _refuse("config_sea_mount_stratification_type", strat, "v8.4.2 stops (an unset density)",
                "config_sea_mount_stratification_type = 'linear' | 'exponential'")
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = int(mesh["nVertLevels"])
    active, _, nt, _ = _tracer_args(tracers)
    _need(active, "config_init_configuration", "sea_mount", "activeTracers")
    il = _interfaces(configs, nl, real)
    x_min, x_max, y_min, y_max, edge_min = _extents(mesh)
    x_mid, y_mid = (x_min + x_max) * real(0.5), (y_min + y_max) * real(0.5)
    mark_boundaries(mesh=mesh, sides={"north": y_max, "south": y_min, "east": x_max, "west": x_min},
                    edge_min=edge_min)
    depth = real(_config(configs, "config_sea_mount_bottom_depth"))
    _launch(precision, "ocn_init_reference_columns_v842", 1, (
        mesh["refBottomDepth"], vmesh["refZMid"], None, il, depth, np.int32(nl)))
    _launch(precision, "ocn_init_ref_layer_thickness_v842", 1, (
        vmesh["refLayerThickness"], mesh["refBottomDepth"], np.int32(nl)))
    _fill(mesh["vertCoordMovementWeights"], 1.0)
    c = lambda name: _config(configs, f"config_sea_mount_{name}")  # noqa: E731
    params = cp.asarray(np.array([
        depth, c("height"), c("radius"), c("width"), x_mid, y_mid, c("density_coef_linear"),
        c("density_gradient_linear"), c("density_depth_linear"), c("density_coef_exp"), c("density_gradient_exp"),
        c("density_depth_exp"), c("density_ref"), c("density_alpha"), c("density_Tref"), c("salinity")], real))
    n = int(mesh["nCellsSolve"])
    _launch(precision, "ocn_init_sea_mount_v842", n, (
        active, h, vmesh["restingThickness"], mesh["bottomDepth"], mesh["maxLevelCell"], mesh["xCell"],
        mesh["yCell"], mesh["refBottomDepth"], vmesh["refLayerThickness"], params, np.int32(n), np.int32(nl),
        np.int32(nt), np.int32(tracers["index_temperature"]), np.int32(tracers["index_salinity"]),
        np.int32(_MOUNT_LAYERS[layer]), np.int32(_MOUNT_STRATIFICATIONS[strat])))
    for name in ("fCell", "fEdge", "fVertex"):
        _fill(mesh[name], c("coriolis_parameter"))


def _restoring(pools: dict):
    surface = pools.get("tracersSurfaceRestoringFields") or {}
    interior = pools.get("tracersInteriorRestoringFields") or {}
    return (surface.get("activeTracersSurfaceRestoringValue"), surface.get("activeTracersPistonVelocity"),
            interior.get("activeTracersInteriorRestoringValue"), interior.get("activeTracersInteriorRestoringRate"))


def setup_soma(*, pools: dict, configs: dict) -> None:
    """``ocn_init_setup_soma`` for one block, in place."""
    import cupy as cp
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    forcing = pools.get("forcing") or {}
    if not mesh.get("on_a_sphere", False):
        _refuse("on_a_sphere", False, "SOMA is spherical (v8.4.2 stops)", "a spherical mesh")
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = _levels(configs, mesh, "soma")
    trig = _trig(configs, precision, "soma's bathymetry, wind stress and Coriolis parameter call glibc's double "
                 "sin and cos")
    restoring = bool(_config(configs, "config_soma_use_surface_temp_restoring"))
    surface, piston, _, _ = _restoring(pools)
    if restoring:
        _need(surface, "config_soma_use_surface_temp_restoring", True, "activeTracersSurfaceRestoringValue")
        _need(piston, "config_soma_use_surface_temp_restoring", True, "activeTracersPistonVelocity")
    stress_u = _need(forcing.get("windStressZonal"), "config_init_configuration", "soma", "windStressZonal")
    stress_v = _need(forcing.get("windStressMeridional"), "config_init_configuration", "soma",
                     "windStressMeridional")
    il = _interfaces(configs, nl, real)
    c = lambda name: _config(configs, f"config_soma_{name}")  # noqa: E731
    depth = real(c("bottom_depth"))
    radius = real(mesh["sphere_radius"])
    _launch(precision, "ocn_init_soma_thickness_v842", int(h.shape[0]), (
        h, vmesh["restingThickness"], il, depth, np.int32(h.shape[0]), np.int32(nl)))
    _launch(precision, "ocn_init_reference_columns_v842", 1, (
        mesh["refBottomDepth"], vmesh["refZMid"], None, il, depth, np.int32(nl)))
    n = int(mesh["nCells"])
    _fill(mesh["bottomDepth"], 0.0)
    params = cp.asarray(np.array([
        c("center_latitude"), c("center_longitude"), radius, c("domain_width"), c("shelf_width"),
        c("shelf_depth"), depth, c("phi")], real))
    _launch(precision, "ocn_init_soma_bathymetry_v842", n, (
        mesh["bottomDepth"], mesh["maxLevelCell"], mesh["latCell"], mesh["lonCell"], mesh["refBottomDepth"],
        params, np.int32(n), np.int32(nl)), trig)
    mark_max_level_cell(mesh=mesh)
    active, debug, nt, nd = _tracer_args(tracers)
    params = cp.asarray(np.array([
        c("ref_density"), c("density_difference"), c("density_difference_linear"), c("thermocline_depth"), depth,
        _config(configs, "config_eos_linear_alpha"), c("surface_temperature"), c("surface_salinity"),
        c("surface_temp_restoring_at_center_latitude"), c("surface_temp_restoring_latitude_gradient"),
        c("center_latitude"), c("restoring_temp_piston_vel")], real))
    _launch(precision, "ocn_init_soma_tracers_v842", n, (
        active, debug, surface, piston, mesh["latCell"], vmesh["refZMid"], params, np.int32(n), np.int32(nl),
        np.int32(nt), np.int32(nd), np.int32(tracers["index_temperature"]), np.int32(tracers["index_salinity"]),
        np.int32(tracers.get("index_tracer1", 1)), np.int32(restoring)))
    params = cp.asarray(np.array([c("center_latitude"), radius, c("domain_width")], real))
    _launch(precision, "ocn_init_soma_wind_v842", n, (stress_u, stress_v, mesh["latCell"], params, np.int32(n)), trig)
    for name, lat, count in (("fCell", "latCell", "nCellsSolve"), ("fEdge", "latEdge", "nEdgesSolve"),
                             ("fVertex", "latVertex", "nVerticesSolve")):
        k = int(mesh[count])
        _launch(precision, "ocn_init_coriolis_sphere_v842", k, (mesh[name], mesh[lat], np.int32(k)), trig)


def setup_ziso(*, pools: dict, configs: dict) -> None:
    """``ocn_init_setup_ziso`` for one block, in place."""
    import cupy as cp
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    forcing = pools.get("forcing") or {}
    _planar(mesh, "ZISO")
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = _levels(configs, mesh, "ziso")
    trig = _trig(configs, precision, "ziso's wind stress and frazil temperature call glibc's double sin and cos")
    active, debug, nt, nd = _tracer_args(tracers)
    _need(active, "config_init_configuration", "ziso", "activeTracers")
    use_debug = bool(_config(configs, "config_use_debugTracers"))
    if use_debug:
        _need(debug, "config_use_debugTracers", True, "debugTracers")
    surface, piston, interior_value, interior_rate = _restoring(pools)
    for array, what in ((surface, "activeTracersSurfaceRestoringValue"), (piston, "activeTracersPistonVelocity"),
                        (interior_value, "activeTracersInteriorRestoringValue"),
                        (interior_rate, "activeTracersInteriorRestoringRate"),
                        (forcing.get("windStressZonal"), "windStressZonal"),
                        (forcing.get("windStressMeridional"), "windStressMeridional")):
        _need(array, "config_init_configuration", "ziso", what)
    il = _interfaces(configs, nl, real)
    _, _, y_min, y_max, edge_min = _extents(mesh)
    if _config(configs, "config_write_cull_cell_mask"):
        mark_boundaries(mesh=mesh, sides={"north": y_max, "south": y_min}, edge_min=edge_min)
    for array in (interior_rate, interior_value, piston, surface):
        _fill(array, 0.0)
    c = lambda name: _config(configs, f"config_ziso_{name}")  # noqa: E731
    depth = real(c("bottom_depth"))
    _launch(precision, "ocn_init_reference_columns_v842", 1, (
        mesh["refBottomDepth"], vmesh["refZMid"], None, il, depth, np.int32(nl)))
    _fill(mesh["bottomDepth"], 0.0)
    _fill(mesh["vertCoordMovementWeights"], 1.0)
    params = cp.asarray(np.array([
        depth, c("shelf_depth"), c("slope_center_position"), c("slope_half_width"), c("initial_temp_t1"),
        c("initial_temp_t2"), c("initial_temp_h1"), c("initial_temp_mt"), c("meridional_extent"),
        c("wind_transition_position"), c("antarctic_shelf_front_width"), c("wind_stress_max"),
        c("wind_stress_shelf_front_max"), c("mean_restoring_temp"), c("restoring_temp_dev_ta"),
        c("restoring_temp_dev_tb"), c("restoring_temp_piston_vel"), c("restoring_temp_ze"),
        c("restoring_sponge_l"), c("restoring_temp_tau"), c("frazil_temperature_anomaly")], real))
    flags = (int(bool(c("use_slopping_bathymetry"))) | 2 * int(bool(c("add_easterly_wind_stress_ASF")))
             | 4 * int(use_debug) | 8 * int(bool(c("frazil_enable"))))
    n = int(mesh["nCellsSolve"])
    _launch(precision, "ocn_init_ziso_v842", n, (
        active, debug, h, vmesh["restingThickness"], mesh["bottomDepth"], mesh["maxLevelCell"],
        forcing["windStressZonal"], forcing["windStressMeridional"], surface, piston, interior_value,
        interior_rate, mesh["xCell"], mesh["yCell"], mesh["refBottomDepth"], vmesh["refZMid"], il, params,
        np.int32(n), np.int32(nl), np.int32(nt), np.int32(nd), np.int32(tracers["index_temperature"]),
        np.int32(tracers["index_salinity"]), np.int32(tracers.get("index_tracer1", 1)), np.int32(flags)), trig)
    f0, beta = real(c("reference_coriolis")), real(c("coriolis_gradient"))
    for name, coord, count, slope in (("fCell", "yCell", "nCellsSolve", beta), ("fEdge", "yEdge", "nEdgesSolve", beta),
                                      ("fVertex", "yVertex", "nVerticesSolve", f0)):  # fVertex: as the source spells it
        k = int(mesh[count])
        _launch(precision, "ocn_init_coriolis_beta_v842", k, (mesh[name], mesh[coord], f0, slope, np.int32(k)))


#: config_land_ice_flux_mode values ocn_init_validate_isomip_plus accepts
ISOMIP_FLUX_MODES = ("standalone", "coupled")
#: config_iterative_init_variable values ocn_init_vertical_grid accepts
ITERATIVE_INIT_VARIABLES = ("landIcePressure_from_top_density", "ssh", "landIcePressure")
#: the topography file's fields ocn_init_setup_isomip_plus_read_topo reads (landFraction: 1 - ocean fraction)
TOPOGRAPHY_FIELDS = ("x", "y", "Z_bed", "Z_ice_draft", "landFraction", "floatingIceFraction", "smoothedDraftMask")
#: the fill value interpolate_activeTracers leaves below a column's new maxLevelCell
TRACER_FILL = -9.969209968386869e+36


def _isomip_levels(configs: dict, nl: int) -> None:
    """ocn_init_validate_isomip_plus's level count: ``config_vert_levels``, else
    ``config_isomip_plus_vert_levels``; the block's arrays are sized by it."""
    levels = int(_config(configs, "config_vert_levels"))
    if levels <= 0:
        levels = int(_config(configs, "config_isomip_plus_vert_levels"))
        if levels <= 0:
            _refuse("config_isomip_plus_vert_levels", levels, "v8.4.2's validation finds no usable level count "
                    "and stops", "config_vert_levels > 0 or config_isomip_plus_vert_levels > 0")
    if levels != nl:
        _refuse("config_vert_levels", levels, f"the init mode sizes nVertLevels from it, and this block has {nl}",
                f"config_vert_levels (or config_isomip_plus_vert_levels) = nVertLevels = {nl}")


def _isomip_topography(pools: dict, real) -> dict:
    topo = pools.get("topography")
    if not topo or any(topo.get(name) is None for name in TOPOGRAPHY_FIELDS):
        _refuse("config_isomip_plus_topography_file", "(none given)", "isomip_plus reads x, y, Z_bed, "
                "Z_ice_draft, landFraction, floatingIceFraction and smoothedDraftMask from the topography file",
                "pools['topography'] with those seven arrays (stream_io_v842.read_isomip_plus_topography)")
    nx, ny = int(topo["x"].shape[0]), int(topo["y"].shape[0])
    if nx < 2 or ny < 2:
        _refuse("config_isomip_plus_topography_file", f"{nx} x {ny}", "the bilinear interpolation needs two "
                "points along each axis (v8.4.2 reads outside the arrays)", "a topography grid of at least 2 x 2")
    for name in TOPOGRAPHY_FIELDS:
        a = topo[name]
        want = (nx,) if name == "x" else (ny,) if name == "y" else (ny, nx)
        if tuple(a.shape) != want or a.dtype != real:
            raise ValueError(f"topography {name} must be {np.dtype(real).name} of C shape {want} "
                             f"(Fortran ({nx}, {ny}) for the 2-d fields)")
    return topo


def setup_isomip_plus(*, pools: dict, configs: dict) -> None:
    """``ocn_init_validate_isomip_plus`` and ``ocn_init_setup_isomip_plus`` for one
    block, in place. The topography file's fields are ``pools['topography']``
    (``x`` (nx), ``y`` (ny) and the five (ny, nx) C arrays, Fortran (nx, ny); see
    :func:`woof.hex.mpas_ocean.stream_io_v842.read_isomip_plus_topography`); they
    are not modified. Writes ``mesh``'s ``refBottomDepth``, ``bottomDepth``,
    ``bottomDepthObserved``, ``oceanFracObserved``, ``maxLevelCell``,
    ``cullCell``, ``fCell``, ``fEdge``, ``fVertex``; ``verticalMesh``'s
    reference column and ``restingThickness``; ``state``'s ``ssh``,
    ``layerThickness``, ``effectiveDensityInLandIce``; the active (and debug)
    tracers; ``diagnostics``' ``zMid``, ``density``, ``modifySSHMask`` and the rx1
    and Haney fields; ``forcing``'s land ice fields, the evaporation fluxes and
    the interior restoring fields (each only when allocated, as v8.4.2 checks)."""
    import cupy as cp
    from . import eos_v842
    mesh, state, tracers, vmesh = pools["mesh"], pools["state"], pools["tracers"], pools["verticalMesh"]
    diag, forcing = pools["diagnostics"], pools["forcing"]
    scratch = pools.get("scratch") or {}
    if mesh.get("on_a_sphere", False):
        _refuse("on_a_sphere", True, "ISOMIP+ is planar (v8.4.2 stops)", "a planar mesh")
    flux_mode = _config(configs, "config_land_ice_flux_mode")
    if flux_mode not in ISOMIP_FLUX_MODES:
        _refuse("config_land_ice_flux_mode", flux_mode, "v8.4.2's isomip_plus validation fails for it",
                "config_land_ice_flux_mode = 'standalone' | 'coupled'")
    n_cells, nl = int(mesh["nCells"]), int(mesh["nVertLevels"])
    n1 = n_cells + 1
    _isomip_levels(configs, nl)
    distribution = _config(configs, "config_isomip_plus_vertical_level_distribution")
    if distribution != "constant":
        _refuse("config_isomip_plus_vertical_level_distribution", distribution,
                "v8.4.2's isomip_plus validation fails for it", "'constant'")
    if _config(configs, "config_isomip_plus_topography_file") == "none":
        _refuse("config_isomip_plus_topography_file", "none", "v8.4.2's isomip_plus validation fails for it",
                "a topography file")
    variable = _config(configs, "config_iterative_init_variable")
    if variable not in ITERATIVE_INIT_VARIABLES:
        _refuse("config_iterative_init_variable", variable, "v8.4.2's ocn_init_vertical_grid stops on it",
                f"config_iterative_init_variable one of {list(ITERATIVE_INIT_VARIABLES)}")
    min_levels = int(_config(configs, "config_isomip_plus_minimum_levels"))
    if min_levels > nl:
        _refuse("config_isomip_plus_minimum_levels", min_levels, f"v8.4.2 reads refBottomDepth({min_levels}) "
                f"past its {nl} levels", f"config_isomip_plus_minimum_levels <= nVertLevels = {nl}")
    eos_v842.eos_type(configs)
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    i32 = np.int32
    topo = _isomip_topography(pools, real)
    active, debug, nt, nd = _tracer_args(tracers)
    _need(active, "config_init_configuration", "isomip_plus", "activeTracers")
    effective = state.get("effectiveDensityInLandIce")
    if flux_mode == "coupled":
        _need(effective, "config_land_ice_flux_mode", "coupled", "effectiveDensityInLandIce")
    _, _, restore_value, restore_rate = _restoring(pools)
    if restore_value is not None:
        _need(restore_rate, "config_init_configuration", "isomip_plus",
              "activeTracersInteriorRestoringRate (with activeTracersInteriorRestoringValue)")
    for name in ("landIceFraction", "landIcePressure", "landIceDraft"):
        _need(forcing.get(name), "config_init_configuration", "isomip_plus", name)
    iT, iS = int(tracers["index_temperature"]), int(tracers["index_salinity"])
    c = lambda name: real(_config(configs, f"config_isomip_plus_{name}"))  # noqa: E731
    max_depth = c("max_bottom_depth")

    _launch(precision, "ocn_init_isomip_reference_v842", 1, (
        mesh["refBottomDepth"], vmesh["refLayerThickness"], vmesh["refZMid"], max_depth, i32(nl)))
    # read_topo and interpolate_topo
    nx, ny = int(topo["x"].shape[0]), int(topo["y"].shape[0])
    ocean_frac, bed, draft = cp.empty((ny, nx), real), cp.empty((ny, nx), real), cp.empty((ny, nx), real)
    _launch(precision, "ocn_init_isomip_topography_v842", nx * ny, (
        ocean_frac, bed, draft, topo["landFraction"], topo["Z_bed"], topo["Z_ice_draft"], i32(nx * ny)))
    mlc, mask, ssh = mesh["maxLevelCell"], diag["modifySSHMask"], state["ssh"]
    _launch(precision, "ocn_init_isomip_interpolate_v842", n1, (
        ssh, mesh["bottomDepth"], mesh["bottomDepthObserved"], mesh["oceanFracObserved"],
        forcing["landIceFraction"], mlc, mask, mesh["xCell"], mesh["yCell"], mesh["refBottomDepth"], topo["x"],
        topo["y"], topo["smoothedDraftMask"], ocean_frac, topo["floatingIceFraction"], bed, draft, i32(nx),
        i32(ny), i32(n_cells), i32(nl), i32(min_levels), c("min_column_thickness"), c("min_ocean_fraction")))
    # ocn_init_ssh_and_landIcePressure_vertical_grid
    _isomip_vertical_grid(pools, configs, variable, update_with_ssh=False)
    zmid = diag["zMid"]
    _launch(precision, "ocn_init_isomip_profile_v842", n_cells, (
        active, zmid, mlc, i32(n_cells), i32(nl), i32(nt), i32(iT), i32(iS), max_depth, c("init_top_temp"),
        c("init_bot_temp"), c("init_top_sal"), c("init_bot_sal")))
    # ocn_init_ssh_and_landIcePressure_balance (its repeated equations of state see the same tracers)
    surface = diag.get("tracersSurfaceValue")
    surface = cp.empty((n1, nt), real) if surface is None else surface
    eos_v842.equation_of_state_density(
        mesh=mesh, active_tracers=active, tracers_surface_value=surface, index_temperature=iT,
        index_salinity=iS, density=diag["density"], k_displaced=0, displacement_type="relative", configs=configs,
        n_cells=n_cells)
    lip, draft_out = forcing["landIcePressure"], forcing["landIceDraft"]
    if variable == "landIcePressure_from_top_density":
        _launch(precision, "ocn_init_isomip_top_density_v842", n1, (
            ssh, lip, effective, draft_out, diag["density"], mask, i32(n_cells), i32(nl)))
    else:
        orig_zmid = scratch.get("scratchZMid")
        orig_zmid = cp.empty((n1, nl), real) if orig_zmid is None else orig_zmid
        orig_mlc = scratch.get("scratchMaxLevelCell")
        orig_mlc = cp.empty(n1, np.int32) if orig_mlc is None else orig_mlc
        _launch(precision, "ocn_init_isomip_iterate_v842", n1, (
            ssh, lip, effective, draft_out, orig_zmid, orig_mlc, diag["density"], h, zmid, mlc, mask,
            i32(n_cells), i32(nl), i32(variable == "ssh")))
        _isomip_vertical_grid(pools, configs, variable, update_with_ssh=True)
        work = cp.empty((n1, nl), real)
        _launch(precision, "ocn_init_isomip_interp_tracers_v842", n_cells, (
            active, work, orig_zmid, zmid, orig_mlc, mlc, i32(n_cells), i32(nl), i32(nt)))
    # the restoring fields, the evaporation, the debug tracer, the markers, Coriolis
    if restore_value is not None:
        _fill(restore_rate, 0.0)
        _fill(restore_value, 0.0)
        _launch(precision, "ocn_init_isomip_profile_v842", n_cells, (
            restore_value, zmid, mlc, i32(n_cells), i32(nl), i32(nt), i32(iT), i32(iS), max_depth,
            c("restore_top_temp"), c("restore_bot_temp"), c("restore_top_sal"), c("restore_bot_sal")))
        _launch(precision, "ocn_init_isomip_restoring_rate_v842", n_cells, (
            restore_rate, mesh["xCell"], i32(n_cells), i32(nl), i32(nt), c("restore_xMin"), c("restore_xMax"),
            c("restore_rate")))
    fluxes = [forcing.get(name) for name in ("evaporationFlux", "seaIceSalinityFlux", "seaIceHeatFlux")]
    if all(f is not None for f in fluxes):
        _launch(precision, "ocn_init_isomip_evaporation_v842", n_cells, (
            *fluxes, mesh["xCell"], i32(n_cells), c("restore_xMin"), c("restore_xMax"), c("restore_evap_rate"),
            c("restore_top_sal"), c("restore_top_temp"), real(_config(configs, "config_density0"))))
    if debug is not None:
        _launch(precision, "ocn_init_set_tracer_v842", n1 * nl, (
            debug, np.int64(n1 * nl), i32(nd), i32(tracers.get("index_tracer1", 1)), real(1.0)))
    mark_max_level_cell(mesh=mesh)
    for name in ("fCell", "fEdge", "fVertex"):
        _fill(mesh[name], c("coriolis_parameter"))
    if flux_mode == "coupled":
        _fill(effective, c("effective_density"))
    compute_haney_number(mesh=mesh, state=state, diagnostics=diag)


def _isomip_vertical_grid(pools: dict, configs: dict, variable: str, *, update_with_ssh: bool) -> None:
    """``ocn_init_vertical_grid(domain, updateWithSSH)`` (mpas_ocn_init_ssh_and_landIcePressure.F)."""
    import cupy as cp
    mesh, state, vmesh, diag = pools["mesh"], pools["state"], pools["verticalMesh"], pools["diagnostics"]
    n_cells = int(mesh["nCells"])
    rx1 = bool(_config(configs, "config_use_rx1_constraint"))
    if not rx1 and not update_with_ssh:
        alter_bottom_depth_for_pbcs(bottom_depth=mesh["bottomDepth"], max_level_cell=mesh["maxLevelCell"],
                                    ref_bottom_depth=mesh["refBottomDepth"], configs=configs, n=n_cells,
                                    ierr=cp.empty(max(n_cells, 1), np.int32))
    init_with_ssh = update_with_ssh or variable == "landIcePressure_from_top_density"
    if init_with_ssh and rx1:
        vertical_grid_with_max_rx1(pools=pools, configs=configs)
    else:
        thickness_from_bottom_depth(
            layer_thickness=state["layerThickness"], z_mid=diag["zMid"], ref_bottom_depth=mesh["refBottomDepth"],
            bottom_depth=mesh["bottomDepth"], max_level_cell=mesh["maxLevelCell"], n=n_cells,
            resting_thickness=vmesh["restingThickness"], ssh=state["ssh"] if init_with_ssh else None)


_SETUP = {"baroclinic_channel": setup_baroclinic_channel, "lock_exchange": setup_lock_exchange,
          "overflow": setup_overflow, "internal_waves": setup_internal_waves, "sea_mount": setup_sea_mount,
          "soma": setup_soma, "ziso": setup_ziso, "isomip_plus": setup_isomip_plus}


def init_mode_run(*, pools: dict, configs: dict) -> None:
    """``ocn_init_mode_run``'s case setup for one block, in place on ``pools``
    (``mesh``, ``state`` with its ``tracers``, ``verticalMesh``); the mesh's
    ``on_a_sphere`` is ``pools['mesh']['on_a_sphere']`` (or ``configs['mesh:on_a_sphere']``)."""
    case = _config(configs, "config_init_configuration")
    if case not in _SETUP:
        _refuse("config_init_configuration", case,
                f"the init mode carries {', '.join(CASES)} (plan P1); this configuration is not ported",
                f"config_init_configuration one of {list(CASES)}")
    mesh = dict(pools["mesh"])
    mesh.setdefault("on_a_sphere", bool(configs.get("mesh:on_a_sphere", False)))
    mesh.setdefault("sphere_radius", float(configs.get("mesh:sphere_radius", 1.0)))
    _SETUP[case](pools={**pools, "mesh": mesh}, configs=configs)


def oracle_shared(*, pools: dict, configs: dict) -> None:
    """``run_init.F90``'s ``shared`` piece: every vertical grid whose output the pools
    carry, the partial bottom cells and the three thickness calls per column, the
    five markers, the mesh scaling (the oracle's composition of the public routines)."""
    import cupy as cp
    mesh, vmesh, diag = pools["mesh"], pools["verticalMesh"], pools["diagnostics"]
    for grid in GRIDS:
        il = vmesh.get(f"interfaceLocations_{grid}")
        if il is not None:
            vertical_grid(grid, il, configs)
    n = int(mesh["nCells"])
    ref, bottom, mlc = mesh["refBottomDepth"], mesh["bottomDepth"], mesh["maxLevelCell"]
    alter_bottom_depth_for_pbcs(bottom_depth=mesh["pbcBottomDepth"], max_level_cell=mesh["pbcMaxLevelCell"],
                                ref_bottom_depth=ref, configs=configs, n=n, ierr=mesh["pbcErr"])
    common = {"ref_bottom_depth": ref, "bottom_depth": bottom, "max_level_cell": mlc, "n": n}
    thickness_from_bottom_depth(layer_thickness=diag["ltBare"], z_mid=diag["zMidBare"], **common)
    thickness_from_bottom_depth(layer_thickness=diag["ltRest"], z_mid=diag["zMidRest"],
                                resting_thickness=diag["restRest"], **common)
    thickness_from_bottom_depth(layer_thickness=diag["ltSsh"], z_mid=diag["zMidSsh"],
                                resting_thickness=diag["restSsh"], ssh=pools["state"]["ssh"], **common)
    mesh["zErr"][:n] = cp.zeros(n, np.int32)
    mark_boundaries(mesh=mesh, sides={"north": configs["oracle_yMax"], "south": configs["oracle_yMin"],
                                      "east": configs["oracle_xMax"], "west": configs["oracle_xMin"]},
                    edge_min=configs["oracle_edgeMin"])
    mark_max_level_cell(mesh=mesh)
    compute_mesh_scaling(mesh=mesh, configs=configs)


def oracle_rx1(*, pools: dict, configs: dict) -> None:
    """``run_init.F90``'s ``rx1`` piece: :func:`vertical_grid_with_max_rx1`."""
    vertical_grid_with_max_rx1(pools=pools, configs=configs)


def oracle_haney(*, pools: dict, configs: dict) -> None:
    """``run_init.F90``'s ``haney`` piece: :func:`compute_haney_number`."""
    compute_haney_number(mesh=pools["mesh"], state=pools["state"], diagnostics=pools["diagnostics"])
