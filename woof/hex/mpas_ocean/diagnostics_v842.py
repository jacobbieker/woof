"""MPAS-Ocean v8.4.2: ``ocn_diagnostic_solve`` on the GPU.

:func:`diagnostic_solve` is ``ocn_diagnostic_solve`` (``mpas_ocn_diagnostics.F``)
for one block, in the Fortran's order and over each loop's own halo extent
(``nCellsArray(i)``, ``nEdgesArray(i)``, ``nVerticesArray(i)``):

1. ``layerThicknessEdge``, then the missing-neighbour sentinels;
2. ``ocn_relativeVorticity_circulation`` and ``relativeVorticityCell``;
3. divergence, kinetic energy and the vertical velocities (transport and GM
   bolus too), the tangential velocity, and the vertex kinetic energy when
   ``config_include_KE_vertex`` is on;
4. the normalized relative and planetary vorticity at vertices, edges and
   cells, and APVM when ``config_apvm_scale_factor`` is on;
5. density (with the in-situ expansion coefficients for 'Jacobian_from_TS'),
   potential density and displaced density through
   :mod:`~woof.hex.mpas_ocean.eos_v842`;
6. the Montgomery potential, or pressure, ``zMid``, ``zTop`` and ``ssh``;
7. the Brunt-Vaisala frequency and the Richardson number;
8. the surface values, KPP's surface-layer averages when
   ``config_use_cvmix_kpp`` is on, the attenuation coefficients, the land-ice
   mask (any land-ice mode), the land-ice flux input fields ('standalone',
   'coupled'; :func:`~woof.hex.mpas_ocean.land_ice_v842.input_fields`),
   ``pressureAdjustedSSH`` and ``gradSSH``.

The kernels (``diagnostics_v842.cu``) are held word for word to the v8.4.2
routines, compiled verbatim with gfortran ``-O0 -ffp-contract=off`` at RKIND 4
and 8 (``tools/mpas_ocean_oracle/run_diagnostics.F90``,
``tests/test_mpas_ocean_diagnostics_parity.py``).

v8.4.2's own behaviours kept as written:

- the ``-1e34`` missing-neighbour and ``-9.e30`` surface-layer sentinels are default-real literals: binary32
  words widened unless ``default_real_8`` (MPAS's double build);
- below ``maxLevelCell`` only ``vertVelocityTop`` is set to 0 before the
  upward sums; the transport and GM-bolus sums start from the words there;
- KPP weighs its partial layer by ``FRACTION`` (the significand) of the layer
  index, not its fractional part;
- APVM reads normal vorticity gradients below ``maxLevelEdgeTop`` that it
  never computed; MPAS keeps ``normalVelocity``, their factor, 0 there, and
  the port computes them as 0.

Refused: a computed cell with ``maxLevelCell < 1``. zMid and KPP's surface layer index level 0, before the
column (``mesh_init_v842.check_max_level_cell``, at mesh set-up, in both modes).

Corrected by default (QUIRKS.md): v8.4.2's ``normalVelocitySurfaceLayer``
copy runs over ``nCellsArray`` edges (``nEdges`` is set from ``nCellsArray``
above it) unless APVM ran, so the edges past the cell count keep earlier
words. ``woof_surface_velocity_edges = 'all'`` (correct mode) copies every
edge; ``'v842'`` (exact mode) keeps v8.4.2's extent.

The state arrays are dicts of device arrays named as in the Fortran pools
(``mesh``, ``state``, ``tracers``, ``diagnostics``, ``forcing``), in the
Fortran layout with MPAS's missing-neighbour element: ``a(nVertLevels,
nCells+1)`` is C-order ``(nCells+1, nVertLevels)``. The dimension entries
(``nCellsArray`` ...) are host integers. A forcing field whose package is off
is ``None``.

Refused by name: a land-ice mode v8.4.2 does not allocate the land-ice
fields for, and what :func:`~woof.hex.mpas_ocean.land_ice_v842.check_config`
refuses (the Holland and Jenkins formulation).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal

from . import eos_v842, land_ice_v842
from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SURFACE_VELOCITY_KEY = "woof_surface_velocity_edges"

SOURCE_FILES = (
    "src/core_ocean/shared/mpas_ocn_diagnostics.F:90-870,1279-1308,1541-1830",
    "src/core_ocean/shared/mpas_ocn_diagnostics_routines.F:67-142",
) + eos_v842.SOURCE_FILES + land_ice_v842.SOURCE_FILES
MODULE_OPTIONS = COMPILE_OPTIONS
GRAVITY = 9.80616
LAND_ICE_MODES = land_ice_v842.MODES
_BLOCK = 128


def module_source(precision: str = "r4", default_real_8: bool = False) -> str:
    """The kernels at ``precision``; ``default_real_8``: the sentinels
    as MPAS's double build writes them (binary64; :data:`vmix_v842.DEFAULT_REAL_8`)."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    body = files("woof.hex.mpas_ocean").joinpath("diagnostics_v842.cu").read_text(encoding="utf-8")
    promote = "#define MPAS_DEFAULT_REAL8 1\n" if default_real_8 else ""
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + promote + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...], default_real_8: bool = False):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision, default_real_8), options, None,
                                   f"ocn_diagnostics_v842_{precision}{'_dr8' if default_real_8 else ''}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _function(precision: str, name: str, default_real_8: bool = False):
    import cupy as cp
    options = launch_options()
    return _module_on(cp.cuda.Device().id, precision, options, default_real_8).get_function(name)


def _launch(precision: str, name: str, n: int, args: tuple, default_real_8: bool = False) -> None:
    if n > 0:
        _function(precision, name, default_real_8)(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def surface_velocity_all_edges(configs: dict) -> bool:
    """``woof_surface_velocity_edges``: 'all' (correct mode) copies
    ``normalVelocitySurfaceLayer`` on every edge; 'v842' (exact mode) on the
    first nCells local edges, as v8.4.2 does without APVM (its nEdgesArray(2)
    with APVM)."""
    value = quirk_corrections.option(configs, SURFACE_VELOCITY_KEY)
    if value not in ("v842", "all"):
        raise ConfigurationRefusal(knob=SURFACE_VELOCITY_KEY, value=value,
                                   reason="normalVelocitySurfaceLayer is copied on v8.4.2's edges or on every edge",
                                   declaration=f"{SURFACE_VELOCITY_KEY} = 'v842' | 'all'")
    return value == "all"


def check_config(configs: dict) -> None:
    """Refuse, by name, what this port does not carry."""
    land_ice_v842.check_config(configs)
    eos_v842.eos_type(configs)
    surface_velocity_all_edges(configs)
    pgrad = configs.get("config_pressure_gradient_type", "pressure_and_zmid")
    if pgrad not in ("pressure_and_zmid", "MontgomeryPotential", "MontgomeryPotential_and_density",
                     "Jacobian_from_density", "Jacobian_from_TS"):
        raise ConfigurationRefusal(
            knob="config_pressure_gradient_type", value=pgrad, reason="not a type v8.4.2 carries",
            declaration="config_pressure_gradient_type = 'pressure_and_zmid' | 'MontgomeryPotential' | "
                        "'MontgomeryPotential_and_density' | 'Jacobian_from_density' | 'Jacobian_from_TS'")


def diagnostic_solve(*, dt: float, mesh: dict, state: dict, tracers: dict, diagnostics: dict, forcing: dict,
                     configs: dict, eos_tracers: dict | None = None) -> None:
    """``ocn_diagnostic_solve`` for one block, in place on ``diagnostics``
    (and the sentinels in ``state``/``tracers``, the land-ice mask in ``forcing``).

    ``tracers`` is the ``tracersPool`` argument: the active tracers the
    surface values, the KPP layer values and the sentinels read. The equation
    of state and the land-ice fluxes read the tracers of ``statePool``'s own
    ``tracers`` subpool: ``eos_tracers``, which is ``tracers`` unless the
    state pool is not the one ``tracers`` belongs to (RK4's provisional state
    is solved with the old state's tracers pool;
    :mod:`~woof.hex.mpas_ocean.rk4_v842`)."""
    import cupy as cp
    check_config(configs)
    h = state["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = int(mesh["nVertLevels"])
    vd = int(mesh["vertexDegree"])
    cells, edges, vertices = ([int(x) for x in mesh[k]] for k in ("nCellsArray", "nEdgesArray", "nVerticesArray"))
    me = mesh["edgesOnCell"].shape[1]
    me2 = mesh["edgesOnEdge"].shape[1]
    u = state["normalVelocity"]
    act = tracers["activeTracers"]
    nt = act.shape[2]
    it, isal = int(tracers["index_temperature"]), int(tracers["index_salinity"])
    d, m, f = diagnostics, mesh, forcing
    i32 = np.int32
    n_cells, n_edges, n_vertices = cells[-1], edges[-1], vertices[-1]

    # layerThicknessEdge, then the -1e34 sentinels at nEdges+1 and nCells+1
    _launch(precision, "ocn_diag_layer_thickness_edge_v842", n_edges * nl, (
        d["layerThicknessEdge"], h, m["cellsOnEdge"], m["maxLevelEdgeTop"], i32(n_edges), i32(nl)))
    # binary64 at RKIND 8 when the run door builds as MPAS's double build does (vmix_v842.DEFAULT_REAL_8)
    promoted = precision == "r8" and bool(configs.get("build:default_real_8", False))
    _launch(precision, "ocn_diag_sentinels_v842", nl, (u, h, act, i32(n_edges), i32(n_cells), i32(nl), i32(nt),
                                                       i32(it), i32(isal)),
            default_real_8=promoted)
    _launch(precision, "ocn_diag_vorticity_circulation_v842", int(m["nVertices"]) * nl, (
        d["relativeVorticity"], d["circulation"], u, m["dcEdge"], m["areaTriangle"], m["edgesOnVertex"],
        m["edgeSignOnVertex"], m["maxLevelVertexBot"], i32(m["nVertices"]), i32(nl), i32(vd)))
    vertex_to_cell = (m["kiteAreasOnVertex"], m["areaCell"], m["nEdgesOnCell"], m["kiteIndexOnCell"],
                      m["verticesOnCell"], m["maxLevelCell"])
    _launch(precision, "ocn_diag_vertex_to_cell_v842", cells[0] * nl, (
        d["relativeVorticityCell"], d["relativeVorticity"], *vertex_to_cell, i32(cells[0]), i32(nl), i32(me),
        i32(vd), i32(0)))

    # divergence, kinetic energy and the vertical velocities
    div_hu = [cp.zeros((max(cells[1], 1), nl), dtype=real) for _ in range(3)]
    _launch(precision, "ocn_diag_divergence_v842", cells[1] * nl, (
        d["divergence"], d["kineticEnergyCell"], *div_hu, u, d["normalTransportVelocity"],
        d["normalGMBolusVelocity"], d["layerThicknessEdge"], m["dcEdge"], m["dvEdge"], m["areaCell"],
        m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"], m["maxLevelCell"], i32(cells[1]), i32(nl),
        i32(me)))
    _launch(precision, "ocn_diag_vertical_velocity_v842", cells[1], (
        d["vertVelocityTop"], d["vertTransportVelocityTop"], d["vertGMBolusVelocityTop"], *div_hu,
        m["maxLevelCell"], i32(cells[1]), i32(nl)))
    _launch(precision, "ocn_diag_tangential_velocity_v842", edges[1] * nl, (
        d["tangentialVelocity"], u, m["weightsOnEdge"], m["nEdgesOnEdge"], m["edgesOnEdge"], m["maxLevelEdgeTop"],
        i32(edges[1]), i32(nl), i32(me2)))
    if configs["config_include_KE_vertex"]:
        n_v1 = m["areaTriangle"].shape[0]
        ke_vertex = cp.zeros((n_v1, nl), dtype=real)
        ke_on_cells = cp.zeros((m["areaCell"].shape[0], nl), dtype=real)
        _launch(precision, "ocn_diag_kinetic_energy_vertex_v842", n_vertices * nl, (
            ke_vertex, u, m["dcEdge"], m["dvEdge"], m["areaTriangle"], m["edgesOnVertex"], i32(n_vertices),
            i32(nl), i32(vd)))
        _launch(precision, "ocn_diag_vertex_to_cell_v842", n_cells * nl, (
            ke_on_cells, ke_vertex, *vertex_to_cell, i32(n_cells), i32(nl), i32(me), i32(vd), i32(1)))
        _launch(precision, "ocn_diag_kinetic_energy_blend_v842", n_cells * nl, (
            d["kineticEnergyCell"], ke_on_cells, i32(n_cells * nl)))

    # the normalized vorticities, and APVM
    nrv_vertex = cp.zeros((m["areaTriangle"].shape[0], nl), dtype=real)
    npv_vertex = cp.zeros_like(nrv_vertex)
    _launch(precision, "ocn_diag_normalized_vorticity_vertex_v842", vertices[2] * nl, (
        nrv_vertex, npv_vertex, d["relativeVorticity"], m["fVertex"], h, m["kiteAreasOnVertex"], m["areaTriangle"],
        m["cellsOnVertex"], m["maxLevelVertexBot"], i32(vertices[2]), i32(nl), i32(vd)))
    _launch(precision, "ocn_diag_normalized_vorticity_edge_v842", edges[2] * nl, (
        d["normalizedRelativeVorticityEdge"], d["normalizedPlanetaryVorticityEdge"], nrv_vertex, npv_vertex,
        m["verticesOnEdge"], m["maxLevelEdgeBot"], i32(edges[2]), i32(nl)))
    _launch(precision, "ocn_diag_vertex_to_cell_v842", cells[1] * nl, (
        d["normalizedRelativeVorticityCell"], nrv_vertex, *vertex_to_cell, i32(cells[1]), i32(nl), i32(me),
        i32(vd), i32(0)))
    # v8.4.2 sets nEdges to the cell count here; APVM, when it runs, resets it
    # (woof_surface_velocity_edges = 'all', the default, copies every edge)
    all_edges = surface_velocity_all_edges(configs)
    surface_edges = n_edges if all_edges else n_cells
    apvm = real(configs["config_apvm_scale_factor"])
    if apvm > real(np.float32(1e-10)):
        if not all_edges:
            surface_edges = edges[1]
        _launch(precision, "ocn_diag_apvm_v842", edges[1] * nl, (
            d["normalizedRelativeVorticityEdge"], d["normalizedRelativeVorticityCell"], nrv_vertex, u,
            d["tangentialVelocity"], m["dcEdge"], m["dvEdge"], m["cellsOnEdge"], m["verticesOnEdge"],
            m["maxLevelEdgeTop"], m["maxLevelEdgeBot"], i32(edges[1]), i32(nl), real(apvm * real(dt))))

    # the equation of state over nCellsArray(3)
    pgrad = configs["config_pressure_gradient_type"]
    eos_mesh = {"maxLevelCell": m["maxLevelCell"], "refBottomDepth": m["refBottomDepth"]}
    eos_act = act if eos_tracers is None else eos_tracers["activeTracers"]
    eos_args = dict(mesh=eos_mesh, active_tracers=eos_act, tracers_surface_value=d["tracersSurfaceValue"],
                    index_temperature=it, index_salinity=isal, configs=configs, n_cells=cells[2])
    if pgrad == "Jacobian_from_TS":
        eos_v842.equation_of_state_density(density=d["density"], k_displaced=0, displacement_type="relative",
                                           thermal_expansion_coeff=d["inSituThermalExpansionCoeff"],
                                           saline_contraction_coeff=d["inSituSalineContractionCoeff"], **eos_args)
    else:
        eos_v842.equation_of_state_density(density=d["density"], k_displaced=0, displacement_type="relative",
                                           **eos_args)
    eos_v842.equation_of_state_density(density=d["potentialDensity"], k_displaced=1, displacement_type="absolute",
                                       **eos_args)
    eos_v842.equation_of_state_density(density=d["displacedDensity"], k_displaced=1, displacement_type="relative",
                                       **eos_args)

    # the Montgomery potential, or pressure and the layer heights
    with_land_ice = configs.get("config_land_ice_flux_mode", "off") != "off"
    with_frazil = bool(configs.get("config_use_frazil_ice_formation", False))
    if pgrad == "MontgomeryPotential":
        _launch(precision, "ocn_diag_montgomery_v842", n_cells, (
            d["montgomeryPotential"], d["density"], h, m["bottomDepth"], i32(n_cells), i32(nl)))
    else:
        none = f["seaIcePressure"]
        _launch(precision, "ocn_diag_pressure_zmid_v842", n_cells, (
            d["pressure"], d["zMid"], d["zTop"], state["ssh"], d["density"], h, m["bottomDepth"],
            f["atmosphericPressure"], f["seaIcePressure"], f["frazilSurfacePressure"] if with_frazil else none,
            f["landIcePressure"] if with_land_ice else none, m["maxLevelCell"], i32(n_cells), i32(nl),
            i32(with_frazil), i32(with_land_ice)))
    rho_sw = real(configs["config_density0"])
    coef = -(real(GRAVITY) / rho_sw)
    _launch(precision, "ocn_diag_stability_v842", cells[2] * nl, (
        d["BruntVaisalaFreqTop"], d["RiTopOfCell"], d["displacedDensity"], d["density"], d["zMid"], u,
        m["dcEdge"], m["dvEdge"], m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"], m["maxLevelCell"],
        i32(cells[2]), i32(nl), i32(me), real(coef)))
    _launch(precision, "ocn_diag_tracers_surface_value_v842", cells[2] * nt, (
        d["tracersSurfaceValue"], act, i32(cells[2]), i32(nl), i32(nt)))
    _launch(precision, "ocn_diag_surface_velocity_v842", surface_edges, (
        d["normalVelocitySurfaceLayer"], u, i32(surface_edges), i32(nl)))
    if configs["config_use_cvmix_kpp"]:
        depth = real(configs["config_cvmix_kpp_surface_layer_averaging"])
        _launch(precision, "ocn_diag_kpp_cells_v842", cells[0], (
            d["tracersSurfaceLayerValue"], d["indexSurfaceLayerDepth"], act, h, m["maxLevelCell"], i32(cells[0]),
            i32(nl), i32(nt), depth), default_real_8=promoted)
        _launch(precision, "ocn_diag_kpp_edges_v842", edges[0], (
            d["normalVelocitySurfaceLayer"], u, d["layerThicknessEdge"], m["maxLevelEdgeTop"], i32(edges[0]),
            i32(nl), depth))
    _launch(precision, "ocn_diag_attenuation_v842", cells[1], (
        d["surfaceFluxAttenuationCoefficient"], d["surfaceFluxAttenuationCoefficientRunoff"], i32(cells[1]),
        real(configs["config_flux_attenuation_coefficient"]),
        real(configs["config_flux_attenuation_coefficient_runoff"])))
    if with_land_ice:
        _launch(precision, "ocn_diag_land_ice_mask_v842", int(m["nCells"]), (
            f["landIceFraction"], f["landIceMask"], i32(m["nCells"])))
        land_ice_v842.input_fields(mesh=m, state=state, tracers=tracers if eos_tracers is None else eos_tracers,
                                   diagnostics=d, forcing=f, configs=configs)
    _launch(precision, "ocn_diag_pressure_adjusted_ssh_v842", cells[1], (
        d["pressureAdjustedSSH"], state["ssh"], f["seaIcePressure"], f["landIceDraft"] if with_land_ice
        else f["seaIcePressure"], i32(cells[1]), i32(with_land_ice), real(real(GRAVITY) * rho_sw)))
    _launch(precision, "ocn_diag_grad_ssh_v842", edges[1], (
        d["gradSSH"], d["pressureAdjustedSSH"], m["dcEdge"], m["cellsOnEdge"], m["edgeMask"], i32(edges[1]),
        i32(nl)))
