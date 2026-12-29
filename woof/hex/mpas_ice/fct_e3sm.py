"""Flux-corrected transport (FCT) of ice thickness and tracers, from E3SM's MALI, on the GPU.

``config_thickness_advection = 'fct'`` or ``config_tracer_advection = 'fct'`` (E3SM's names; v8.4.2 has
neither) replaces the first-order upwind step of :mod:`~woof.hex.mpas_ice.advection_v842` by a third-order
flux (``config_horiz_tracer_adv_order`` 2, 3 or 4 and ``config_advection_coef_3rd_order``, Skamarock and
Gassmann 2011) cut back where it would take a value outside its neighbours' range. Next to a cell without
dynamic ice the flux falls back to second order or upwind, as the model's masks have it. Everything after
the transport (mass balance, vertical remap) stays v8.4.2's.

The combinations are the model's: 'fct' thickness with 'fct' tracers or none, and 'fo' thickness with 'fct'
tracers. :func:`coefficients` is the mesh's part, computed once; it is
``li_tracer_advection_fct_shared_init``'s, whose fit and stencil are v8.4.2's ocean core's
(:mod:`woof.hex.mpas_ocean.mesh_init_v842`), word for word. At RKIND 8 the fit calls glibc's binary64 sin and
cos, so exact mode needs the opt-in of :mod:`woof.core.glibc239_gpu`; correct mode takes the correctly
rounded ones.

Held word for word to E3SM's Fortran (``tools/mali_oracle/run_e3sm_fct.F90``,
``tests/test_mali_e3sm_parity.py``).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof.hex import numerics as _hex_numerics
from woof.hex.errors import ConfigurationRefusal

from . import rkind

SOURCE_FILES = (
    "components/mpas-albany-landice/src/mode_forward/mpas_li_advection_fct.F:64-599",
    "components/mpas-albany-landice/src/mode_forward/mpas_li_advection_fct_shared.F:81-775",
    "components/mpas-albany-landice/src/mode_forward/mpas_li_advection.F:480-541",
    "components/mpas-albany-landice/src/mode_forward/mpas_li_time_integration_fe_rk.F:1684-1759",
)
COMPILE_OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
MODULE_OPTIONS = COMPILE_OPTIONS
#: Registry defaults of the two options v8.4.2 lacks
ORDER, COEF_3RD_ORDER = 3, 0.25
COMBINATIONS = (("fct", "fct"), ("fct", "none"), ("fo", "fct"))
_COEFFICIENTS = "_fct_coefficients"
MESH_FIELDS = ("nEdgesOnCell", "cellsOnCell", "edgesOnCell", "cellsOnEdge", "verticesOnEdge", "xCell", "yCell", "zCell",
               "xVertex", "yVertex", "zVertex", "angleEdge", "dcEdge", "dvEdge")
_BLOCK = 128


def module_source(precision: str = "r4") -> str:
    rkind.require(precision)
    body = files("woof.hex.mpas_ice").joinpath("fct_e3sm.cu").read_text(encoding="utf-8")
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None, f"li_fct_e3sm_{precision}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _run(precision: str, name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, precision, _hex_numerics.options(COMPILE_OPTIONS, keep_ftz=True)) \
            .get_function(name)(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def wanted(config: dict) -> bool:
    return "fct" in (config["config_thickness_advection"], config["config_tracer_advection"])


def check_config(config: dict) -> None:
    """Refuse the combinations and orders the model does, and a sphere."""
    if config.get("on_a_sphere", False):
        raise ConfigurationRefusal(knob="on_a_sphere", value=True,
                                   reason="E3SM's flux-corrected transport fits its polynomials on a plane",
                                   declaration="a planar mesh, or config_thickness_advection = 'fo'")
    pair = (config["config_thickness_advection"], config["config_tracer_advection"])
    if pair not in COMBINATIONS:
        raise ConfigurationRefusal(
            knob="config_thickness_advection, config_tracer_advection", value=pair,
            reason="not a supported combination (E3SM's li_advection_thickness_tracers)",
            declaration="'fct' with 'fct' or 'none', or 'fo' with 'fct'")
    order = int(config.get("config_horiz_tracer_adv_order", ORDER))
    if order not in (2, 3, 4):
        raise ConfigurationRefusal(knob="config_horiz_tracer_adv_order", value=order, reason="not an order of the scheme",
                                   declaration="config_horiz_tracer_adv_order = 2 | 3 | 4")


def require_mesh(mesh: dict, config: dict) -> None:
    """Refuse, before a step changes the state, a mesh or a run :func:`coefficients` cannot fit its polynomials for."""
    if mesh.get(_COEFFICIENTS) is not None:
        return
    from woof.hex.mpas_ocean import mesh_init_v842 as ocean
    missing = [name for name in MESH_FIELDS if name not in mesh]
    if missing:
        raise ConfigurationRefusal(knob="mesh", value=", ".join(missing), reason="flux-corrected transport needs these fields",
                                   declaration="a mesh file with " + ", ".join(MESH_FIELDS))
    ocean.check_mesh(mesh)
    ocean.trig(config, rkind.precision_of(mesh["dcEdge"]))


def layer_thickness_edge(*, out, layer_thickness, layer_normal_velocity, cells_on_edge) -> None:
    """E3SM's ``calculate_layerThicknessEdge``: ``out`` is the upwind layer thickness on every edge."""
    n_edges, n_levels = out.shape
    _run(rkind.precision_of(out), "li_fct_layer_thickness_edge_e3sm", n_edges, (
        out, layer_thickness, layer_normal_velocity, cells_on_edge, np.int32(layer_thickness.shape[0]),
        np.int32(n_edges), np.int32(n_levels)))


def coefficients(mesh: dict, config: dict) -> dict:
    """The stencil and weights of every edge; kept in ``mesh`` (a run's view of its mesh pool, never written out)."""
    kept = mesh.get(_COEFFICIENTS)
    if kept is not None:
        return kept
    import cupy as cp
    from woof.hex.mpas_ocean import mesh_init_v842 as ocean

    require_mesh(mesh, config)
    real = mesh["dcEdge"].dtype
    n_cells, max_edges = mesh["edgesOnCell"].shape
    n_edges = mesh["dcEdge"].shape[0]
    m = {name: mesh[name] for name in MESH_FIELDS}
    m.update(
        nCells=n_cells, nEdges=n_edges, nVertices=mesh["xVertex"].shape[0], nVertLevels=1,
        # one block: the local index sorts as the global id does
        indexToCellID=mesh.get("indexToCellID", cp.arange(1, n_cells + 1, dtype=cp.int32)),
        # the ocean's mask is not this model's (li_fct_edge_masks_e3sm): no cell is a boundary here
        boundaryCell=cp.zeros((n_cells + 1, 1), cp.int32), highOrderAdvectionMask=cp.empty((n_edges, 1), cp.int32),
        derivTwo=cp.empty((n_edges, 2, 2 * max_edges), real), advCoefs=cp.zeros((n_edges, 2 * max_edges), real),
        advCoefs3rd=cp.zeros((n_edges, 2 * max_edges), real), nAdvCellsForEdge=cp.zeros(n_edges, cp.int32),
        advCellsForEdge=cp.zeros((n_edges, 2 * max_edges), cp.int32))
    if m["indexToCellID"].shape[0] == n_cells:        # the stencil may name the model's extra cell
        m["indexToCellID"] = cp.concatenate((m["indexToCellID"], cp.zeros(1, cp.int32)))
    ocean.initialize_deriv_two(mesh=m, configs=config)
    ocean.tracer_advection_coefficients(mesh=m, configs=config)
    kept = {name: m[name] for name in ("advCoefs", "advCoefs3rd", "nAdvCellsForEdge", "advCellsForEdge")}
    mesh[_COEFFICIENTS] = kept
    return kept


def masks(mesh: dict, cell_mask, config: dict) -> tuple:
    """``advMaskHighOrder`` and ``advMask2ndOrder`` for the ice of ``cell_mask``, one word an edge."""
    import cupy as cp
    precision = rkind.precision_of(mesh["dcEdge"])
    n_cells, max_edges = mesh["edgesOnCell"].shape
    n_edges = mesh["dcEdge"].shape[0]
    boundary = cp.empty(n_cells, cp.int32)
    high, second = cp.empty(n_edges, mesh["dcEdge"].dtype), cp.empty(n_edges, mesh["dcEdge"].dtype)
    i32 = np.int32
    _run(precision, "li_fct_boundary_cells_e3sm", n_cells, (
        boundary, cell_mask, mesh["nEdgesOnCell"], mesh["cellsOnCell"], i32(n_cells), i32(max_edges)))
    _run(precision, "li_fct_edge_masks_e3sm", n_edges, (
        high, second, boundary, cell_mask, mesh["cellsOnEdge"],
        i32(config.get("config_horiz_tracer_adv_order", ORDER)), i32(n_cells), i32(n_edges)))
    return high, second


def tendency(*, mesh: dict, config: dict, edge_masks: tuple, tracer, layer_thickness, thickness_flux, dt: float,
             want_flux: bool = False):
    """``li_tracer_advection_fct_tend`` for one tracer (levels last): ``tracer`` becomes the transported one.
    Returns its tendency and, with ``want_flux``, ``layerThicknessEdgeFlux``."""
    import cupy as cp
    c = coefficients(mesh, config)
    high, second = edge_masks
    precision = rkind.precision_of(tracer)
    real, i32 = rkind.PRECISIONS[precision], np.int32
    n_cells, n_levels = tracer.shape
    n_edges, n_adv = c["advCoefs"].shape
    max_edges = mesh["edgesOnCell"].shape[1]
    ncs = int(mesh["nCellsSolve"])
    if ncs != n_cells:
        raise ValueError("flux-corrected transport runs on a block that owns every cell: nCellsSolve must be nCells")
    order = int(config.get("config_horiz_tracer_adv_order", ORDER))
    coef3 = real(config.get("config_advection_coef_3rd_order", COEF_3RD_ORDER)) if order == 3 else real(0.0)
    dtr, nc, ne, nl, me = real(dt), i32(n_cells), i32(n_edges), i32(n_levels), i32(max_edges)
    cell = lambda: cp.empty((n_cells, n_levels), tracer.dtype)
    edge = lambda: cp.empty((n_edges, n_levels), tracer.dtype)
    inverse, work, into, out, tend = cell(), cell(), cell(), cell(), cell()
    low, rest = edge(), edge()
    around = (mesh["nEdgesOnCell"], mesh["edgesOnCell"])
    _run(precision, "li_fct_thickness_inverse_e3sm", n_cells, (
        inverse, layer_thickness, thickness_flux, mesh["dvEdge"], mesh["areaCell"], *around, mesh["edgeSignOnCell"],
        dtr, nc, nl, me))
    _run(precision, "li_fct_edge_flux_e3sm", n_edges, (
        low, rest, tracer, thickness_flux, high, second, c["advCoefs"], c["advCoefs3rd"], c["nAdvCellsForEdge"],
        c["advCellsForEdge"], mesh["cellsOnEdge"], mesh["dvEdge"], coef3, nc, ne, nl, i32(n_adv)))
    _run(precision, "li_fct_scale_factors_e3sm", n_cells, (
        work, into, out, tracer, layer_thickness, inverse, low, rest, mesh["areaCell"], *around, mesh["cellsOnCell"],
        mesh["edgeSignOnCell"], dtr, nc, nl, me))
    _run(precision, "li_fct_rescale_e3sm", n_edges, (rest, into, out, mesh["cellsOnEdge"], nc, ne, nl))
    _run(precision, "li_fct_update_e3sm", n_cells, (
        tracer, tend, work, rest, layer_thickness, inverse, mesh["areaCell"], *around, mesh["edgeSignOnCell"], dtr,
        nc, nl, me))
    if not want_flux:
        return tend, None
    flux = edge()
    _run(precision, "li_fct_thickness_flux_e3sm", n_edges, (flux, low, rest, mesh["dvEdge"], ne, nl))
    return tend, flux


def transport(*, mesh: dict, config: dict, layer_thickness, layer_thickness_old, tracers, tracers_old,
              layer_normal_velocity, layer_thickness_edge, cell_mask, dt: float, advect_tracers: bool) -> None:
    """The transport of ``li_advection_thickness_tracers`` for the 'fct' combinations. ``layer_thickness`` (old
    on entry with 'fct' thickness, the upwind step's with 'fo') and ``tracers`` are updated in place."""
    import cupy as cp
    precision = rkind.precision_of(layer_thickness)
    real = rkind.PRECISIONS[precision]
    edge_masks = masks(mesh, cell_mask, config)
    common = dict(mesh=mesh, config=config, edge_masks=edge_masks, dt=dt)
    if config["config_thickness_advection"] == "fct":
        moved = layer_thickness_old.copy()
        tend, flux = tendency(tracer=moved, layer_thickness=cp.ones_like(layer_thickness_old),
                              thickness_flux=layer_normal_velocity, want_flux=True, **common)
        _run(precision, "li_fct_new_thickness_e3sm", int(layer_thickness.size), (
            layer_thickness, tend, real(dt), np.int32(layer_thickness.size)))
    else:
        flux = cp.empty_like(layer_normal_velocity)
        _run(precision, "li_fct_product_e3sm", int(flux.size), (
            flux, layer_thickness_edge, layer_normal_velocity, np.int32(flux.size)))
        tracers[...] = tracers_old
    if advect_tracers:
        tendency(tracer=tracers, layer_thickness=layer_thickness_old, thickness_flux=flux, **common)
