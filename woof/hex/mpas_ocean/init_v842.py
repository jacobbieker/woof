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
- :func:`mark_boundaries` and :func:`mark_max_level_cell`: the cell markers
  (``mpas_ocn_init_cell_markers.F``);
- :func:`max_mesh_density` and :func:`compute_mesh_scaling`: the forward
  mode's maximum mesh density and ``ocn_init_routines_compute_mesh_scaling``
  (``config_hmix_scaleWithMesh``, ``config_maxMeshDensity``).

The kernels (``init_v842.cu``) are held word for word to v8.4.2, the init mode
compiled verbatim with gfortran ``-O0 -ffp-contract=off`` at RKIND 4 and 8
(``tools/mpas_ocean_oracle/run_init.F90``, ``tests/test_mpas_ocean_init_parity.py``).
The global extents MPAS takes with ``minval``/``maxval`` and ``mpas_dmpar_min/max_real``
are taken here on the host (a minimum or maximum is exact in any order).

libm (decision D4 of the MPAS-Ocean plan): at RKIND 8 baroclinic_channel calls
binary64 ``sin``, whose glibc words (IBM's, LGPL, not correctly rounded) only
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
    "src/core_ocean/mode_init/mpas_ocn_init_vertical_grids.F:76-646",
    "src/core_ocean/mode_init/mpas_ocn_init_cell_markers.F",
    "src/core_ocean/mode_init/mpas_ocn_init_baroclinic_channel.F",
    "src/core_ocean/mode_init/mpas_ocn_init_lock_exchange.F",
    "src/core_ocean/mode_init/mpas_ocn_init_overflow.F",
    "src/core_ocean/shared/mpas_ocn_init_routines.F:323-365",
    "src/core_ocean/mode_forward/mpas_ocn_forward_mode.F:296-308",
)
MODULE_OPTIONS = COMPILE_OPTIONS
MATH_HEADERS = {"r4": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "sfire_libm.cuh"),
                "r8": ("glibc_flt64.cuh", "cr_tanh_flt64.cuh", "f64cr.cuh")}
_BLOCK = 128

#: the idealised cases this port carries (config_init_configuration)
CASES = ("baroclinic_channel", "lock_exchange", "overflow")
#: the cases whose RKIND 8 setup calls binary64 sin or cos
TRIG_CASES = ("baroclinic_channel",)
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


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...], trig: str):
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
        _module_on(cp.cuda.Device().id, precision, launch_options(), trig if precision == "r8" else "cr") \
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


_SETUP = {"baroclinic_channel": setup_baroclinic_channel, "lock_exchange": setup_lock_exchange,
          "overflow": setup_overflow}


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
