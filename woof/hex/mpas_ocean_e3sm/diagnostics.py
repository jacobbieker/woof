"""E3SM v3.2.0 MPAS-Ocean: ``ocn_diagnostic_solve`` on the GPU.

:func:`diagnostic_solve` is E3SM's ``ocn_diagnostic_solve``
(``mpas_ocn_diagnostics.F``) for one block, in the Fortran's order:

1. ``ocn_diagnostic_solve_z_coordinates``: ``zMid``, ``zTop`` (every level
   from ``maxLevelCell`` down holds the bottom layer's values) and ``ssh``;
2. ``ocn_diagnostic_solve_layerThicknessEdge``: ``layerThickEdgeMean``,
   ``layerThickEdgeFlux`` ('centered', 'upwind', 'constant') and
   ``layerThickEdgeDrag`` ('centered', 'harmonic-mean'); v8.4.2's single
   ``layerThicknessEdge`` is not written;
3. ``ocn_relativeVorticity_circulation`` (the circulation, then the
   wall-slip factor on boundary vertices, then the inverse area);
4. ``ocn_diagnostic_solve_vortVel``: ``relativeVorticityCell``, divergence,
   kinetic energy, the vertical and transport velocities and the tangential
   velocity, then (with GM or the submesoscale eddies) the bolus vertical
   velocities ``vertGMBolusVelocityTop`` and ``vertMLEBolusVelocityTop``
   (:mod:`.eddy`);
5. ``ocn_diagnostic_solve_vorticity``: the normalized vorticities;
6. ``ocn_diagnostic_solve_surface_pressure``: ``surfacePressure``;
7. density, potential density and displaced density on every level of
   ``nCellsAll`` cells (E3SM's equation of state has no ``maxLevelCell``
   bound), with the in-situ expansion coefficients always;
8. ``ocn_diagnostic_solve_pressure`` from ``surfacePressure``;
9. Brunt-Vaisala frequency and the gradient Richardson number;
10. ``tracersSurfaceValue`` and ``normalVelocitySurfaceLayer`` at the
    minimum levels, the attenuation coefficients, ``pressureAdjustedSSH``
    (with ``rho_sw`` = SHR_CONST_RHOSW) and ``gradSSH``; with KPP its
    surface-layer means (:func:`.cvmix.surface_layer`).

Every loop is bounded by the element's minimum and maximum levels, as E3SM
bounds it. The equation of state is v8.4.2's kernel
(:mod:`woof.hex.mpas_ocean.eos_v842`) run on every level; E3SM's routine
without the expansion coefficients divides by ``bulkMod - p`` where the one
with them (and v8.4.2) multiplies by its inverse (``density_quotient``). ``gravity`` is ``mpas_constants``' word under
``woof_e3sm_framework_constants`` (:mod:`.constants`).

With land ice (:mod:`.land_ice`) ``surfacePressure`` carries its weight, its
melt's inputs follow step 10's attenuation coefficients (at the mid-step call
too) and ``pressureAdjustedSSH`` loses its draft.

Refused by name: what the E3SM lane's step does not carry yet (the vertex kinetic energy, APVM,
subgrid wetting and drying, spatially variable upwind,
a pressure gradient other than 'pressure_and_zmid', an equation of state
other than 'jm').
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import eos_v842
from woof.hex.mpas_ocean.tend_v842 import COMPILE_OPTIONS, launch_options

from woof import quirk_corrections

from . import constants, cvmix, frazil, land_ice

#: correction key: the Richardson number of a level no edge reaches
RI_UNSET_KEY = "woof_e3sm_ri_unset_levels"


def ri_unset_levels(configs: dict) -> str:
    """``woof_e3sm_ri_unset_levels``: 'e3sm' divides the fill value 100 by
    the norm's 1e-12 at a level no edge adds to (the top interface: 1e14);
    'fill' (correct mode) keeps 100 there."""
    value = str(quirk_corrections.option(configs, RI_UNSET_KEY)).strip()
    if value not in ("e3sm", "fill"):
        raise ConfigurationRefusal(knob=RI_UNSET_KEY, value=value, reason="not an option",
                                   declaration=f"{RI_UNSET_KEY} = 'e3sm' | 'fill'")
    return value

SOURCE_FILES = (
    "components/mpas-ocean/src/shared/mpas_ocn_diagnostics.F:113-1155,1316-1755,1770-1982,2290-2496,"
    "2592-3059",
    "components/mpas-ocean/src/shared/mpas_ocn_equation_of_state.F:99-248",
    "components/mpas-ocean/src/shared/mpas_ocn_equation_of_state_jm.F:454-878",
)
MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128
THICK_EDGE_FLUX = {"centered": 1, "constant": 2, "upwind": 3}
THICK_EDGE_DRAG = {"centered": 1, "harmonic-mean": 2}

#: options E3SM's ocn_diagnostic_solve acts on that the lane does not carry
#: yet, with the value it carries
NOT_CARRIED = {
    "config_include_KE_vertex": False,
    "config_apvm_scale_factor": 0.0,
    "config_use_subgrid_wetting_drying": False,
    "config_use_spatially_variable_upwind": False,
}


def module_source() -> str:
    return files("woof.hex.mpas_ocean_e3sm").joinpath("diagnostics.cu").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "ocn_diagnostics_e3sm.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


#: config_eos_type as ocn_equation_of_state_init reads it
EOS_TYPES = {"linear": "linear", "Linear": "linear", "LINEAR": "linear", "jm": "jm", "JM": "jm",
             "wright": "wright", "Wright": "wright", "WRIGHT": "wright"}
#: the pressure gradients the lane carries (ocn_vel_pressure_grad_tend)
PGRAD_TYPES = ("pressure_and_zmid", "ssh_gradient", "constant_forced")


def eos_type(configs: dict) -> str:
    """``config_eos_type``: 'linear', 'jm' or 'wright', as E3SM spells them."""
    value = str(configs.get("config_eos_type", "linear")).strip()
    if value not in EOS_TYPES:
        raise ConfigurationRefusal(knob="config_eos_type", value=value, reason="not an E3SM v3.2.0 equation of state",
                                   declaration="config_eos_type = 'linear' | 'jm' | 'wright'")
    return EOS_TYPES[value]


def pressure_gradient_type(configs: dict) -> str:
    value = str(configs.get("config_pressure_gradient_type", "pressure_and_zmid")).strip()
    if value not in PGRAD_TYPES:
        raise ConfigurationRefusal(knob="config_pressure_gradient_type", value=value,
                                   reason="the E3SM lane does not carry this pressure gradient yet (E3SM's Montgomery "
                                   "and Jacobian forms differ from v8.4.2's)",
                                   declaration="config_pressure_gradient_type = " + " | ".join(
                                       repr(v) for v in PGRAD_TYPES))
    return value


def check_config(configs: dict) -> None:
    """Refuse, by name, what this port does not carry."""
    ri_unset_levels(configs)
    eos_type(configs)
    pressure_gradient_type(configs)
    for knob, carried in NOT_CARRIED.items():
        value = configs.get(knob, carried)
        if isinstance(carried, str):
            value = str(value).strip()
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM lane's diagnostics do not carry this option yet",
                                       declaration=f"{knob} = {carried!r}")
    for knob, table in (("config_thickness_flux_type", THICK_EDGE_FLUX),
                        ("config_thickness_drag_type", THICK_EDGE_DRAG)):
        value = str(configs.get(knob, "centered")).strip()
        if value not in table:
            raise ConfigurationRefusal(knob=knob, value=value, reason="not a type E3SM v3.2.0 carries",
                                       declaration=f"{knob} = " + " | ".join(repr(v) for v in table))


def _extent(mesh: dict, name: str, i: int, total: int) -> int:
    """``n*Halo(i)`` (1-based halo depth; 0 is the owned count), or the total."""
    arr = mesh.get(name)
    if arr is None:
        return total
    return int(arr[i])


def _own_eos(*, density, alpha, beta, group, z_mid, deepest, n_cells: int, tracers: dict, displaced: int,
             relative: int, coeffs: int, configs: dict) -> None:
    """E3SM's 'linear' or 'wright' equation of state on every level of ``group``."""
    i32, real = np.int32, np.float64
    nl, nt = (int(x) for x in group.shape[1:])
    idx = (i32(tracers["index_temperature"]), i32(tracers["index_salinity"]))
    if eos_type(configs) == "linear":
        _launch("ocn_diag_eos_linear_e3sm", n_cells * nl, (
            density, alpha, beta, group, i32(n_cells), i32(nl), i32(nt), *idx, i32(coeffs),
            *(real(configs[f"config_eos_linear_{n}"]) for n in ("densityref", "alpha", "beta", "Tref", "Sref"))))
    else:
        _launch("ocn_diag_eos_wright_e3sm", n_cells * nl, (
            density, alpha, beta, group, z_mid, deepest, i32(n_cells), i32(nl), i32(nt), *idx, i32(displaced),
            i32(relative), i32(coeffs), real(constants.OCEAN["rho_sw"]),
            real(constants.framework_constants(configs)["gravity"]), real(configs["config_eos_wright_ref_pressure"])))


def surface_expansion(*, mesh: dict, diagnostics: dict, tracers: dict, configs: dict) -> tuple:
    """The top layer's expansion and contraction coefficients at
    ``tracersSurfaceValue`` (the equation of state's 'surfaceDisplaced'
    type; KPP reads its first level only), one word a cell."""
    import cupy as cp
    surface = cp.ascontiguousarray(diagnostics["tracersSurfaceValue"])[:, None, :]
    shape = surface.shape[:2]
    density, alpha, beta = (cp.zeros(shape, dtype=np.float64) for _ in range(3))
    one = cp.ones(shape[0], dtype=np.int32)
    if eos_type(configs) == "jm":
        eos_v842.equation_of_state_density(
            mesh={"maxLevelCell": one, "refBottomDepth": mesh["refBottomDepth"][:1]}, active_tracers=surface,
            tracers_surface_value=surface[:, 0], index_temperature=int(tracers["index_temperature"]),
            index_salinity=int(tracers["index_salinity"]), density=density, k_displaced=0,
            displacement_type="relative", configs={**configs, "config_eos_type": "jm"},
            thermal_expansion_coeff=alpha, saline_contraction_coeff=beta)
    else:
        _own_eos(density=density, alpha=alpha, beta=beta, group=surface,
                 z_mid=cp.ascontiguousarray(diagnostics["zMid"][:, :1]), deepest=one, n_cells=shape[0],
                 tracers=tracers, displaced=0, relative=1, coeffs=1, configs=configs)
    return alpha[:, 0], beta[:, 0]


def diagnostic_solve(*, dt: float, mesh: dict, state: dict, tracers: dict, diagnostics: dict, forcing: dict,
                     vertical_mesh: dict, configs: dict, full: bool = True) -> None:
    """E3SM's ``ocn_diagnostic_solve`` for one block, in place on
    ``diagnostics`` (and ``ssh`` in ``state``). ``full=False`` is the split
    step's mid-step call: the Richardson number, the attenuation coefficients
    and the SSH gradient are left."""
    import cupy as cp
    check_config(configs)
    const = constants.framework_constants(configs)
    gravity = np.float64(const["gravity"])
    rho_sw = np.float64(constants.OCEAN["rho_sw"])
    m, d, f = mesh, diagnostics, forcing
    h, u = state["layerThickness"], state["normalVelocity"]
    act = tracers["activeTracers"]
    i32, real = np.int32, np.float64
    nl = int(m["nVertLevels"])
    nc, ne, nv = int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"])
    vd = int(m["vertexDegree"])
    me, me2 = int(m["edgesOnCell"].shape[1]), int(m["edgesOnEdge"].shape[1])
    nt = int(act.shape[2])
    cells_h1, cells_h2 = _extent(m, "nCellsArray", 1, nc), _extent(m, "nCellsArray", 2, nc)
    cells_own = _extent(m, "nCellsArray", 0, nc)
    edges_h1, edges_h2 = _extent(m, "nEdgesArray", 1, ne), _extent(m, "nEdgesArray", 2, ne)
    verts_h2 = _extent(m, "nVerticesArray", 2, nv)

    _launch("ocn_diag_z_coordinates_e3sm", nc, (
        d["zMid"], d["zTop"], state["ssh"], h, m["bottomDepth"], m["minLevelCell"], m["maxLevelCell"], i32(nc),
        i32(nl)))
    flux = THICK_EDGE_FLUX[str(configs.get("config_thickness_flux_type", "centered")).strip()]
    drag = THICK_EDGE_DRAG[str(configs.get("config_thickness_drag_type", "centered")).strip()]
    _launch("ocn_diag_layer_thick_edge_e3sm", ne, (
        d["layerThicknessEdgeMean"], d["layerThicknessEdgeFlux"], d["layerThicknessEdgeDrag"], h,
        vertical_mesh["restingThickness"], u, m["cellsOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"],
        i32(ne), i32(nl), i32(flux), i32(drag)))
    _launch("ocn_diag_vorticity_circulation_e3sm", nv * nl, (
        d["relativeVorticity"], d["circulation"], u, m["dcEdge"], m["areaTriangle"], m["edgesOnVertex"],
        m["edgeSignOnVertex"], m["boundaryVertex"], m["minLevelVertexTop"], m["maxLevelVertexBot"], i32(nv),
        i32(nl), i32(vd), real(configs["config_wall_slip_factor"])))
    vertex_to_cell = (m["kiteAreasOnVertex"], m["areaCell"], m["nEdgesOnCell"], m["kiteIndexOnCell"],
                      m["verticesOnCell"], m["minLevelCell"], m["maxLevelCell"])
    _launch("ocn_diag_vertex_to_cell_e3sm", cells_own * nl, (
        d["relativeVorticityCell"], d["relativeVorticity"], *vertex_to_cell, i32(cells_own), i32(nl), i32(me),
        i32(vd)))
    _launch("ocn_diag_divergence_vertical_e3sm", cells_h2, (
        d["divergence"], d["kineticEnergyCell"], d["vertVelocityTop"], d["vertTransportVelocityTop"], u,
        d["normalTransportVelocity"], d["layerThicknessEdgeFlux"], m["dcEdge"], m["dvEdge"], m["areaCell"],
        m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"], m["minLevelCell"], m["maxLevelCell"],
        i32(cells_h2), i32(nl), i32(me)))
    _launch("ocn_diag_tangential_velocity_e3sm", edges_h2 * nl, (
        d["tangentialVelocity"], u, m["weightsOnEdge"], m["nEdgesOnEdge"], m["edgesOnEdge"], m["minLevelEdgeBot"],
        m["maxLevelEdgeTop"], i32(edges_h2), i32(nl), i32(me2)))
    # ocn_diagnostic_solve_GMvel and _MLEvel (eddy.cu, in the split step's module)
    from . import eddy
    from .split_step import _launch as step_launch
    eddy.vertical_velocities(mesh=m, diagnostics=d, configs=configs, launch=step_launch)
    from . import vertical_remap
    if vertical_remap.on(configs):
        vertical_remap.vertical_velocity(dt=dt, mesh=m, thickness=h, thickness_lag=state["layerThicknessLag"],
                                         diagnostics=d, launch=step_launch)

    # the normalized vorticities (the vertex arrays are local: nVerticesAll)
    nrv_vertex = cp.zeros((nv, nl), dtype=real)
    npv_vertex = cp.zeros_like(nrv_vertex)
    _launch("ocn_diag_normalized_vorticity_vertex_e3sm", verts_h2 * nl, (
        nrv_vertex, npv_vertex, d["relativeVorticity"], m["fVertex"], h, m["kiteAreasOnVertex"], m["cellsOnVertex"],
        m["cellMask"], m["minLevelVertexTop"], m["maxLevelVertexBot"], i32(verts_h2), i32(nl), i32(vd)))
    _launch("ocn_diag_normalized_vorticity_edge_e3sm", edges_h2 * nl, (
        d["normalizedRelativeVorticityEdge"], d["normalizedPlanetaryVorticityEdge"], nrv_vertex, npv_vertex,
        m["verticesOnEdge"], m["minLevelEdgeTop"], m["maxLevelEdgeBot"], i32(edges_h2), i32(nl)))
    _launch("ocn_diag_vertex_to_cell_e3sm", cells_h1 * nl, (
        d["normalizedRelativeVorticityCell"], nrv_vertex, *vertex_to_cell, i32(cells_h1), i32(nl), i32(me),
        i32(vd)))

    sp, ice = f["seaIcePressure"], land_ice.pressure_on(configs)
    _launch("ocn_diag_surface_pressure_e3sm", nc, (
        d["surfacePressure"], f["atmosphericPressure"], sp, f["frazilSurfacePressure"] if frazil.on(configs) else sp,
        f["landIcePressure"] if ice else sp, i32(nc), i32(frazil.on(configs)), i32(ice)))

    # the equation of state: every level of nCellsAll cells
    every_level = cp.full(m["maxLevelCell"].shape, nl, dtype=np.int32)
    eos_args = dict(mesh={"maxLevelCell": every_level, "refBottomDepth": m["refBottomDepth"]},
                    active_tracers=act, tracers_surface_value=d["tracersSurfaceValue"],
                    index_temperature=int(tracers["index_temperature"]),
                    index_salinity=int(tracers["index_salinity"]), configs=configs, n_cells=nc)
    kind = eos_type(configs)
    if kind == "jm":
        eos_args["configs"] = {**configs, "config_eos_type": "jm"}
        eos_v842.equation_of_state_density(density=d["density"], k_displaced=0, displacement_type="relative",
                                           thermal_expansion_coeff=d["inSituThermalExpansionCoeff"],
                                           saline_contraction_coeff=d["inSituSalineContractionCoeff"], **eos_args)
        eos_v842.equation_of_state_density(density=d["potentialDensity"], k_displaced=1,
                                           displacement_type="absolute", density_quotient=True, **eos_args)
        eos_v842.equation_of_state_density(density=d["displacedDensity"], k_displaced=1,
                                           displacement_type="relative", density_quotient=True, **eos_args)
    else:
        for out, k_disp, relative, coeffs in ((d["density"], 0, 1, 1), (d["potentialDensity"], 1, 0, 0),
                                              (d["displacedDensity"], 1, 1, 0)):
            alpha = d["inSituThermalExpansionCoeff"] if coeffs else out
            beta = d["inSituSalineContractionCoeff"] if coeffs else out
            _own_eos(density=out, alpha=alpha, beta=beta, group=act, z_mid=d["zMid"], deepest=m["maxLevelCell"],
                     n_cells=nc, tracers=tracers, displaced=k_disp, relative=relative, coeffs=coeffs, configs=configs)

    _launch("ocn_diag_pressure_e3sm", nc, (
        d["pressure"], d["surfacePressure"], d["density"], h, m["minLevelCell"], m["maxLevelCell"], i32(nc), i32(nl),
        gravity))
    if full:
        coef = real(-(gravity / rho_sw))
        _launch("ocn_diag_brunt_vaisala_e3sm", nc, (
            d["BruntVaisalaFreqTop"], d["displacedDensity"], d["density"], d["zMid"], m["minLevelCell"],
            m["maxLevelCell"], i32(nc), i32(nl), coef))
        _launch("ocn_diag_richardson_e3sm", cells_h2, (
            d["RiTopOfCell"], d["BruntVaisalaFreqTop"], d["zMid"], u, d["tangentialVelocity"], m["dcEdge"],
            m["dvEdge"], m["nEdgesOnCell"], m["edgesOnCell"], m["cellsOnCell"], m["minLevelCell"], m["maxLevelCell"],
            m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(cells_h2), i32(nl), i32(me),
            i32(ri_unset_levels(configs) == "fill")))
    nts = int(d["tracersSurfaceValue"].shape[1])
    _launch("ocn_diag_tracers_surface_value_e3sm", nc * nts, (
        d["tracersSurfaceValue"], act, m["minLevelCell"], i32(nc), i32(nl), i32(nt)))
    _launch("ocn_diag_surface_velocity_e3sm", ne, (
        d["normalVelocitySurfaceLayer"], u, m["minLevelEdgeBot"], i32(ne), i32(nl)))
    ice_state = dict(mesh=m, state=state, tracers=tracers, diagnostics=d, forcing=f, configs=configs)
    if not full:
        land_ice.input_fields(**ice_state)
        return
    _launch("ocn_diag_attenuation_e3sm", cells_h1, (
        d["surfaceFluxAttenuationCoefficient"], d["surfaceFluxAttenuationCoefficientRunoff"], i32(cells_h1),
        real(configs["config_flux_attenuation_coefficient"]),
        real(configs["config_flux_attenuation_coefficient_runoff"])))
    if configs.get("config_use_cvmix_kpp", False):
        cvmix.surface_layer(mesh=m, layer_thickness=h, normal_velocity=u, active_tracers=act, diagnostics=d,
                            configs=configs)
    land_ice.attenuation(mesh=m, diagnostics=d, configs=configs)
    land_ice.input_fields(**ice_state)
    _launch("ocn_diag_pressure_adjusted_ssh_e3sm", cells_h1, (
        d["pressureAdjustedSSH"], state["ssh"], sp, d["landIceDraftForSsh"] if ice else sp, i32(cells_h1), i32(ice),
        real(gravity * rho_sw)))
    _launch("ocn_diag_grad_ssh_e3sm", edges_h1, (
        d["gradSSH"], d["pressureAdjustedSSH"], m["dcEdge"], m["cellsOnEdge"], m["edgeMask"], m["minLevelEdgeBot"],
        i32(edges_h1), i32(nl)))
