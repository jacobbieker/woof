"""E3SM v3.2.0 MPAS-Ocean: the monotone tracer advection (``ocn_tracer_advection_mono_tend``).

E3SM's monotone scheme is v8.4.2's (:mod:`woof.hex.mpas_ocean.tracer_advection_v842`)
with three loops' arithmetic regrouped (``tracer_advection.cu``): the
provisional thickness (``dt/areaCell`` folded into the edge factor), the
high-order horizontal flux (``tracer*flux*mask*(coef1 + coef3*sign(flux))``)
and the horizontal limiter's bounds (the upwind value plus
``dt*flux/hProv``). The vertical order is ``config_vert_tracer_adv_flux_order``
and the limiter ``config_flux_limiter``; the rest of the scheme runs
v8.4.2's kernels from the same module. Budgets are not carried
(:data:`woof.hex.mpas_ocean_e3sm.tendency.TRACER_NOT_CARRIED`).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import tracer_advection_v842 as v842
from woof.hex.mpas_ocean.tend_v842 import PRECISIONS, _precision_of, column_lanes, launch_options

SOURCE_FILES = ("components/mpas-ocean/src/shared/mpas_ocn_tracer_advection.F",
                "components/mpas-ocean/src/shared/mpas_ocn_tracer_advection_mono.F",
                "components/mpas-ocean/src/shared/mpas_ocn_tracer_advection_vert.F")
_BLOCK = 128


def module_source() -> str:
    own = files("woof.hex.mpas_ocean_e3sm").joinpath("tracer_advection.cu").read_text(encoding="utf-8")
    return v842.module_source("r8") + "\n" + own


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "ocn_tracer_advection_e3sm_r8.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def orders(configs: dict) -> tuple[float, int]:
    """(coef3rdOrder, vertOrder) as ``ocn_tracer_advection_mono_init`` and
    ``ocn_tracer_advection_vert_init`` set them (an unknown order is 2nd, as E3SM
    defaults it)."""
    horizontal = int(configs.get("config_horiz_tracer_adv_order", 3))
    coef = float(configs.get("config_coef_3rd_order", 0.25)) if horizontal == 3 else 0.0
    vertical = int(configs.get("config_vert_tracer_adv_flux_order", 3))
    return coef, vertical if vertical in (3, 4) else 2


def check_config(configs: dict) -> None:
    limiter = str(configs.get("config_flux_limiter", "monotonic")).strip()
    if limiter != "monotonic":
        raise ConfigurationRefusal(knob="config_flux_limiter", value=limiter,
                                   reason="the E3SM lane carries the monotone tracer advection only",
                                   declaration="config_flux_limiter = 'monotonic'")
    if int(configs.get("config_num_halos", 3)) < 3:
        raise ConfigurationRefusal(knob="config_num_halos", value=configs["config_num_halos"],
                                   reason="monotonic advection cannot be used with less than 3 halos (E3SM aborts)",
                                   declaration="config_num_halos >= 3")
    if int(configs.get("config_horiz_tracer_adv_order", 3)) == 2:
        # E3SM zeroes its own high-order mask then; the mesh's is used here
        raise ConfigurationRefusal(knob="config_horiz_tracer_adv_order", value=2,
                                   reason="the E3SM lane does not zero the high-order mask for 2nd order yet",
                                   declaration="config_horiz_tracer_adv_order = 3 | 4")


def tracer_advection_tend(*, tracers, normal_thickness_flux, w, layer_thickness, dt: float, mesh: dict, tend,
                          configs: dict) -> None:
    """``ocn_tracer_advection_tend`` for one tracer group, in place on ``tend``."""
    import cupy as cp
    check_config(configs)
    if configs.get("config_disable_tr_adv", False):
        return
    if _precision_of(tracers) != "r8":
        raise TypeError("the E3SM lane is double precision")
    real = PRECISIONS["r8"]
    cells = [int(x) for x in mesh["nCellsArray"]]
    edges = [int(x) for x in mesh["nEdgesArray"]]
    n_rows, nl, nt = tracers.shape
    v842._check_columns(mesh["maxLevelCell"], cells[1], nl)
    coef, vertical = orders(configs)
    coef, rdt = real(coef), real(dt)
    m = mesh
    me = m["edgesOnCell"].shape[1]
    na = m["advCoefs"].shape[1]
    i32 = np.int32
    columns = int(column_lanes() == 1)
    per = 1 if columns else nl
    shape = (n_rows, nl)
    h_prov, h_prov_inv, h_new_inv = (cp.zeros(shape, dtype=real) for _ in range(3))
    cur, work, f_in, f_out, t_min, t_max = (cp.zeros(shape, dtype=real) for _ in range(6))
    hof_edges = cp.zeros((m["dvEdge"].shape[0], nl + 1), dtype=real)
    hof_cells = cp.zeros((n_rows, nl + 1), dtype=real)
    connectivity = (m["dvEdge"], m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"])
    _launch("ocn_adv_mono_thickness_e3sm", cells[-1] * nl, (
        h_prov, h_prov_inv, h_new_inv, layer_thickness, normal_thickness_flux, w, *connectivity,
        m["maxLevelCell"], i32(cells[-1]), i32(nl), i32(me), rdt))
    for i_tracer in range(nt):
        _launch("ocn_adv_mono_start_v842", cells[-1] * nl, (
            cur, work, f_in, f_out, tracers, i32(cells[-1]), i32(nl), i32(nt), i32(i_tracer)))
        _launch("ocn_adv_mono_horizontal_bounds_v842", cells[1] * nl, (
            t_min, t_max, cur, m["nEdgesOnCell"], m["cellsOnCell"], m["maxLevelCell"], i32(cells[1]), i32(nl),
            i32(me)))
        _launch("ocn_adv_mono_horizontal_flux_e3sm", edges[2] * nl, (
            hof_edges, cur, normal_thickness_flux, m["advCoefs"], m["advCoefs3rd"], m["nAdvCellsForEdge"],
            m["advCellsForEdge"], m["highOrderAdvectionMask"], m["dvEdge"], m["cellsOnEdge"], m["maxLevelCell"],
            m["maxLevelEdgeTop"], i32(edges[2]), i32(nl), i32(na), coef))
        _launch("ocn_adv_mono_horizontal_limiter_e3sm", cells[1] * nl, (
            work, f_in, f_out, hof_edges, cur, t_min, t_max, layer_thickness, h_prov_inv, normal_thickness_flux,
            m["dvEdge"], m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"],
            m["cellsOnEdge"], m["maxLevelEdgeTop"], m["maxLevelCell"], i32(cells[1]), i32(nl), i32(me), rdt))
        _launch("ocn_adv_mono_horizontal_limit_v842", edges[1] * nl, (
            hof_edges, f_in, f_out, m["cellsOnEdge"], m["maxLevelEdgeTop"], i32(edges[1]), i32(nl)))
        _launch("ocn_adv_mono_horizontal_update_v842", cells[0] * nl, (
            cur, work, tend, tend, hof_edges, layer_thickness, h_prov_inv, m["areaCell"], m["nEdgesOnCell"],
            m["edgesOnCell"], m["edgeSignOnCell"], m["maxLevelEdgeTop"], m["maxLevelCell"], i32(cells[0]), i32(nl),
            i32(me), i32(nt), i32(i_tracer), i32(0), rdt))
        hof_cells[: cells[-1]] = 0
        work[: cells[-1]] = 0
        _launch("ocn_adv_mono_vertical_flux_v842", cells[1] * per, (
            hof_cells, work, t_min, t_max, f_in, f_out, cur, h_prov, w, m["maxLevelCell"], i32(cells[1]), i32(nl),
            i32(vertical), coef, i32(columns)))
        if not columns:
            _launch("ocn_adv_mono_vertical_inout_v842", cells[1] * nl, (
                f_in, f_out, hof_cells, m["maxLevelCell"], i32(cells[1]), i32(nl)))
        _launch("ocn_adv_mono_vertical_limiter_v842", cells[1] * nl, (
            f_in, f_out, work, cur, t_min, t_max, h_prov, h_new_inv, m["maxLevelCell"], i32(cells[1]), i32(nl), rdt))
        _launch("ocn_adv_mono_vertical_update_v842", cells[0] * per, (
            hof_cells, work, tend, tend, f_in, f_out, m["maxLevelCell"], i32(cells[0]), i32(nl), i32(nt),
            i32(i_tracer), i32(0), i32(columns)))
        if not columns:
            _launch("ocn_adv_mono_vertical_tend_v842", cells[0] * nl, (
                hof_cells, work, tend, tend, m["maxLevelCell"], i32(cells[0]), i32(nl), i32(nt), i32(i_tracer),
                i32(0)))
