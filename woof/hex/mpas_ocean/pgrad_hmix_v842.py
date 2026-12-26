"""MPAS-Ocean v8.4.2: the pressure gradient and horizontal momentum mixing on the GPU.

The kernels (``pgrad_hmix_v842.cu``) transcribe:

- ``ocn_vel_pressure_grad_tend`` with every ``config_pressure_gradient_type``
  it accepts: 'pressure_and_zmid', 'MontgomeryPotential',
  'MontgomeryPotential_and_density', 'Jacobian_from_density' and
  'Jacobian_from_TS', the last two through ``pGrad_Jacobian_common_level``;
- ``ocn_vel_hmix_tend``: the Laplacian (``ocn_vel_hmix_del2_tend``), its
  tensor form (``ocn_vel_hmix_del2_tensor_tend``), Leith
  (``ocn_vel_hmix_leith_tend``), the biharmonic (``ocn_vel_hmix_del4_tend``)
  and its tensor form (``ocn_vel_hmix_del4_tensor_tend``), called in the
  Fortran's order, and the ``viscosity`` they add up. The tensor forms go
  through MPAS's ``mpas_tensor_operations`` (``mpas_strain_rate_R3Cell``,
  ``mpas_divergence_of_tensor_R3Cell``) and the matrix and vector operators
  behind them (``mpas_matrix_cell_to_edge``,
  ``mpas_vector_R3Cell_to_normalVectorEdge``, ``mpas_vector_R3Cell_to_2DEdge``).

Each adds into a tendency array in place, as the Fortran does. They are held
word for word to those routines, compiled verbatim with gfortran
``-O0 -ffp-contract=off``, at RKIND 4 and 8. See ``tools/mpas_ocean_oracle``
and ``tests/test_mpas_ocean_pgrad_hmix_parity.py``.

A v8.4.2 quirk, corrected by default and kept word for word in exact mode
(``woof.quirk_corrections``): ``ocn_vel_hmix_del4_tensor_tend`` adds
``config_mom_del4_tensor * meshScalingDel4`` (a biharmonic coefficient,
m^4/s) into ``viscosity`` (the Laplacian viscosity, m^2/s) at every level,
land levels below ``maxLevelEdgeTop`` included; ``ocn_vel_hmix_del4_tend``
adds nothing. ``woof_del4_tensor_viscosity = 'corrected'`` leaves
``viscosity`` to the Laplacian forms, as the plain del4 does; ``'v842'``
keeps v8.4.2's words. ``viscosity`` is a diagnostic: no tendency reads it.

Not ported, and refused by name: any other pressure-gradient type (the
Fortran logs it critical and stops).

``mpas_ocn_vel_pressure_grad.F`` also carries ``pGrad_Jacobian_POM_SCRUM``,
``pGrad_Jacobian_diagonal`` and ``pGrad_Jacobian_pseudo_flux``. They are
private to the module and no config reaches them in v8.4.2, so there is nothing
to port: a run of MPAS v8.4.2 cannot execute them.

Arrays are device float32 (``r4``) or float64 (``r8``), with int32
connectivity, in the Fortran layout of ``tend_v842``.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof.hex.errors import ConfigurationRefusal

from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _check, _grid, _precision_of, loop_extent, launch_options

SOURCE_FILES = (
    "src/core_ocean/shared/mpas_ocn_vel_pressure_grad.F:80-411,625-664",
    "src/core_ocean/shared/mpas_ocn_vel_hmix_del2.F:81-415",
    "src/core_ocean/shared/mpas_ocn_vel_hmix_leith.F:84-204,219-243",
    "src/core_ocean/shared/mpas_ocn_vel_hmix_del4.F:82-534",
    "src/core_ocean/shared/mpas_ocn_vel_hmix.F:82-217",
    "src/operators/mpas_tensor_operations.F:78-271",
    "src/operators/mpas_matrix_operations.F:228-394",
    "src/operators/mpas_vector_operations.F:136-303",
)
MODULE_OPTIONS = COMPILE_OPTIONS
#: config_pressure_gradient_type -> the kernel's branch code
PGRAD_TYPES = {
    "pressure_and_zmid": 1,
    "MontgomeryPotential": 2,
    "MontgomeryPotential_and_density": 3,
    "Jacobian_from_density": 4,
    "Jacobian_from_TS": 5,
}
#: mpas_constants' gravity (a parameter, rounded to RKIND)
GRAVITY = 9.80616
_BLOCK = 128
#: the correction of del4 tensor's viscosity (woof.quirk_corrections): 'v842' or 'corrected'
DEL4_TENSOR_VISCOSITY_KEY = "woof_del4_tensor_viscosity"
DEL4_TENSOR_VISCOSITY_VALUES = ("v842", "corrected")


#: test-only: fill the del4 scratch with this word instead of 0 (B209 poison proof)
_POISON_SCRATCH = None


def _scratch(shape, dtype):
    """Zeroed del4 scratch: rows beyond the halo extents and the nCells+1 row are never written."""
    import cupy as cp
    a = cp.zeros(shape, dtype)
    if _POISON_SCRATCH is not None:
        a.fill(_POISON_SCRATCH)
    return a


def module_source(precision: str = "r4") -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    body = files("woof.hex.mpas_ocean").joinpath("pgrad_hmix_v842.cu").read_text(encoding="utf-8")
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + body


def pgrad_type_code(config_pressure_gradient_type: str) -> int:
    """The branch ``ocn_vel_pressure_grad_tend`` takes, or a refusal by name."""
    try:
        return PGRAD_TYPES[config_pressure_gradient_type]
    except KeyError:
        raise ConfigurationRefusal(
            knob="config_pressure_gradient_type",
            value=config_pressure_gradient_type,
            reason="ocn_vel_pressure_grad_tend logs any other type critical and stops",
            declaration="config_pressure_gradient_type = " + " | ".join(repr(k) for k in PGRAD_TYPES),
        ) from None


def pgrad_constants(config_density0: float, precision: str, gravity: float = GRAVITY) -> tuple:
    """``density0Inv`` and ``gdensity0Inv`` as ``ocn_vel_pressure_grad_init``
    forms them in RKIND (rho_sw is config_density0, ocn_constants_init;
    ``gravity`` is mpas_constants', v8.4.2's unless a lane passes its own)."""
    dtype = PRECISIONS[precision]
    rho_sw = dtype(config_density0)
    return dtype(1.0) / rho_sw, dtype(gravity) / rho_sw


def del4_tensor_viscosity_all_levels(value: str | None) -> bool:
    """``woof_del4_tensor_viscosity``: True for v8.4.2's words ('v842': the
    del4 tensor coefficient added into ``viscosity`` at every level), False
    when corrected ('corrected': nothing added). Unset, the physics mode's
    value (woof.quirk_corrections)."""
    from woof import quirk_corrections
    if value is None:
        value = quirk_corrections.option({}, DEL4_TENSOR_VISCOSITY_KEY)
    if value not in DEL4_TENSOR_VISCOSITY_VALUES:
        raise ConfigurationRefusal(
            knob=DEL4_TENSOR_VISCOSITY_KEY, value=value, reason="not one of its values",
            declaration=f"{DEL4_TENSOR_VISCOSITY_KEY} = " + " | ".join(repr(v) for v in DEL4_TENSOR_VISCOSITY_VALUES))
    return value == "v842"


TENSOR_KNOBS = ("config_use_mom_del2_tensor", "config_use_mom_del4_tensor")
TENSOR_MESH_FIELDS = ("edgeNormalVectors", "edgeTangentVectors")


def refuse_tensor_without_vectors(configs: dict, mesh: dict) -> None:
    """A tensor hmix form needs the mesh's unit edge normal and tangent
    vectors (R3), which v8.4.2 forms at start-up (mpas_initialize_vectors,
    not ported): refused by name when the mesh pool does not carry them."""
    if configs.get("config_disable_vel_hmix", False):
        return
    for knob in TENSOR_KNOBS:
        if configs.get(knob, False):
            missing = [name for name in TENSOR_MESH_FIELDS if mesh.get(name) is None]
            if missing:
                raise ConfigurationRefusal(
                    knob=knob, value=True,
                    reason=f"the tensor hmix forms read {' and '.join(missing)}, which v8.4.2 forms at start-up "
                           "(mpas_initialize_vectors, not ported); the mesh pool must carry them",
                    declaration=f"{knob} = .false., or a mesh pool with {' and '.join(TENSOR_MESH_FIELDS)}")


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None,
                                   f"ocn_pgrad_hmix_v842_{precision}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _function(precision: str, name: str):
    import cupy as cp
    options = launch_options()
    return _module_on(cp.cuda.Device().id, precision, options).get_function(name)


def vel_pressure_grad_tend(*, mesh: dict, pressure, montgomery_potential, z_mid, density, potential_density,
                           tracers, index_temperature: int, index_salinity: int, tend,
                           config_pressure_gradient_type: str, config_common_level_weight: float,
                           config_density0: float, config_disable_vel_pgrad: bool = False,
                           in_situ_thermal_expansion_coeff=None, in_situ_saline_contraction_coeff=None,
                           gravity: float = GRAVITY) -> None:
    """``ocn_vel_pressure_grad_tend``: add the horizontal pressure gradient to
    ``tend(nVertLevels, nEdges)``. ``gravity`` is mpas_constants' (v8.4.2's
    by default; the E3SM lane passes its framework word).

    Cell fields are ``(nVertLevels, nCells)``; ``tracers`` is
    ``(nTracers, nVertLevels, nCells)`` and ``index_*`` are 1-based.
    ``mesh`` holds ``maxLevelEdgeTop``, ``cellsOnEdge``, ``dcEdge`` and
    ``edgeMask``. 'Jacobian_from_TS' needs the two in-situ coefficients.
    """
    import cupy as cp
    code = pgrad_type_code(config_pressure_gradient_type)
    if config_disable_vel_pgrad:
        return
    precision = _precision_of(tend)
    dtype = PRECISIONS[precision]
    n_edges, n_levels = tend.shape
    n_cells = pressure.shape[0]
    n_tracers = tracers.shape[2]
    if code == PGRAD_TYPES["Jacobian_from_TS"]:
        if in_situ_thermal_expansion_coeff is None or in_situ_saline_contraction_coeff is None:
            raise ValueError("Jacobian_from_TS reads inSituThermalExpansionCoeff and inSituSalineContractionCoeff")
        if not (1 <= index_temperature <= n_tracers and 1 <= index_salinity <= n_tracers):
            raise ValueError(f"tracer indices must lie in 1..{n_tracers}")
    alpha = pressure if in_situ_thermal_expansion_coeff is None else in_situ_thermal_expansion_coeff
    beta = pressure if in_situ_saline_contraction_coeff is None else in_situ_saline_contraction_coeff
    for name, a in (("pressure", pressure), ("montgomeryPotential", montgomery_potential), ("zMid", z_mid),
                    ("density", density), ("potentialDensity", potential_density),
                    ("inSituThermalExpansionCoeff", alpha), ("inSituSalineContractionCoeff", beta)):
        _check(name, a, dtype, (n_cells, n_levels))
    _check("tracers", tracers, dtype, (n_cells, n_levels, n_tracers))
    _check("tend", tend, dtype, (n_edges, n_levels))
    _check("maxLevelEdgeTop", mesh["maxLevelEdgeTop"], cp.int32, (n_edges,))
    _check("cellsOnEdge", mesh["cellsOnEdge"], cp.int32, (n_edges, 2))
    _check("dcEdge", mesh["dcEdge"], dtype, (n_edges,))
    _check("edgeMask", mesh["edgeMask"], cp.int32, (n_edges, n_levels))
    density0_inv, gdensity0_inv = pgrad_constants(config_density0, precision, gravity)
    n_edges_loop = loop_extent("edges", 1, n_edges)
    jacobian = code in (PGRAD_TYPES["Jacobian_from_density"], PGRAD_TYPES["Jacobian_from_TS"])
    n_threads = n_edges_loop if jacobian else n_edges_loop * n_levels   # the Jacobian sum walks the column
    _function(precision, "ocn_vel_pressure_grad_tend_v842")(_grid(n_threads), (_BLOCK,), (
        tend, pressure, montgomery_potential, z_mid, density, potential_density, tracers, alpha, beta,
        mesh["maxLevelEdgeTop"], mesh["cellsOnEdge"], mesh["dcEdge"], mesh["edgeMask"], np.int32(code),
        density0_inv, gdensity0_inv, dtype(config_common_level_weight), np.int32(index_temperature),
        np.int32(index_salinity), np.int32(n_tracers), np.int32(n_edges_loop), np.int32(n_levels)))


def vel_hmix_tend(*, mesh: dict, divergence, relative_vorticity, viscosity, tend,
                  normal_velocity=None, tangential_velocity=None,
                  config_disable_vel_hmix: bool = False,
                  config_use_mom_del2: bool = True, config_mom_del2: float = 0.0,
                  config_use_Leith_del2: bool = False, config_Leith_parameter: float = 0.0,
                  config_Leith_dx: float = 0.0, config_Leith_visc2_max: float = 0.0,
                  config_use_mom_del4: bool = True, config_mom_del4: float = 0.0,
                  config_mom_del4_div_factor: float = 1.0,
                  config_use_mom_del2_tensor: bool = False, config_mom_del2_tensor: float = 10.0,
                  config_use_mom_del4_tensor: bool = False, config_mom_del4_tensor: float = 5.0e13,
                  woof_del4_tensor_viscosity: str | None = None) -> None:
    """``ocn_vel_hmix_tend``: zero ``viscosity`` and add the del2, del2
    tensor, Leith, del4 and del4 tensor momentum mixing to
    ``tend(nVertLevels, nEdges)`` in that order.

    The switches are the ``_init`` routines': del2 runs when
    ``config_use_mom_del2`` and ``config_mom_del2 > 0``, del4 likewise, Leith
    when ``config_use_Leith_del2``, each tensor form when its
    ``config_use_mom_del{2,4}_tensor``. ``divergence`` is ``(nVertLevels,
    nCells)`` and ``relative_vorticity`` ``(nVertLevels, nVertices)``.
    ``mesh`` holds ``maxLevelEdgeTop``, ``maxLevelCell``,
    ``maxLevelVertexTop``, ``cellsOnEdge``, ``verticesOnEdge``, ``edgeMask``,
    ``dcEdge``, ``dvEdge``, ``meshScalingDel2``, ``meshScaling``,
    ``meshScalingDel4``; del4 also reads ``areaCell``, ``areaTriangle``,
    ``nEdgesOnCell``, ``edgesOnCell``, ``edgeSignOnCell``, ``edgesOnVertex``
    and ``edgeSignOnVertex``. The tensor forms read ``normal_velocity`` and
    ``tangential_velocity`` ``(nVertLevels, nEdges)``, ``nEdgesOnCell``,
    ``edgesOnCell``, ``edgeSignOnCell``, ``areaCell`` and the
    ``edgeNormalVectors`` and ``edgeTangentVectors`` ``(R3, nEdges)``. Their
    cell loops run over ``nCells`` (the cells beyond, MPAS's boundary cell
    nCells+1, keep the zero the operators give every cell first) and their
    edge loops over ``nEdges``: the last halo extents under
    :func:`~woof.hex.mpas_ocean.tend_v842.halo_extents`, else the arrays.
    ``woof_del4_tensor_viscosity`` is the quirk correction (module docstring).
    """
    import cupy as cp
    visc_all_levels = del4_tensor_viscosity_all_levels(woof_del4_tensor_viscosity)
    if config_disable_vel_hmix:
        return
    precision = _precision_of(tend)
    dtype = PRECISIONS[precision]
    n_edges, n_levels = tend.shape
    n_cells = divergence.shape[0]
    n_vertices = relative_vorticity.shape[0]
    _check("tend", tend, dtype, (n_edges, n_levels))
    _check("viscosity", viscosity, dtype, (n_edges, n_levels))
    _check("divergence", divergence, dtype, (n_cells, n_levels))
    _check("relativeVorticity", relative_vorticity, dtype, (n_vertices, n_levels))
    _check("maxLevelEdgeTop", mesh["maxLevelEdgeTop"], cp.int32, (n_edges,))
    _check("cellsOnEdge", mesh["cellsOnEdge"], cp.int32, (n_edges, 2))
    _check("verticesOnEdge", mesh["verticesOnEdge"], cp.int32, (n_edges, 2))
    _check("edgeMask", mesh["edgeMask"], cp.int32, (n_edges, n_levels))
    for name in ("dcEdge", "dvEdge"):
        _check(name, mesh[name], dtype, (n_edges,))
    viscosity.fill(0)
    del2_on = config_use_mom_del2 and dtype(config_mom_del2) > 0
    del4_on = config_use_mom_del4 and dtype(config_mom_del4) > 0
    common = (mesh["maxLevelEdgeTop"], mesh["cellsOnEdge"], mesh["verticesOnEdge"])
    del2_leith = _function(precision, "ocn_vel_hmix_del2_leith_tend_v842")
    n_edges_loop = loop_extent("edges", 1, n_edges)
    if del2_on:
        _check("meshScalingDel2", mesh["meshScalingDel2"], dtype, (n_edges,))
        del2_leith(_grid(n_edges_loop * n_levels), (_BLOCK,), (
            tend, viscosity, divergence, relative_vorticity, *common, mesh["meshScalingDel2"], mesh["dcEdge"],
            mesh["dvEdge"], mesh["edgeMask"], np.int32(0), dtype(config_mom_del2), dtype(0), dtype(0),
            np.int32(n_edges_loop), np.int32(n_levels)))
    tensor = None
    if config_use_mom_del2_tensor or config_use_mom_del4_tensor:
        tensor = _TensorOperators(mesh, normal_velocity, tangential_velocity, precision, n_cells, n_edges,
                                  n_levels)
    if config_use_mom_del2_tensor:
        _check("meshScalingDel2", mesh["meshScalingDel2"], dtype, (n_edges,))
        tensor.strain_rate_edges(normal_velocity, tangential_velocity, viscosity, mesh["meshScalingDel2"],
                                 dtype(config_mom_del2_tensor), mode=0)
        tensor.divergence_to_tend(tend, subtract=False)
    if config_use_Leith_del2:
        _check("meshScaling", mesh["meshScaling"], dtype, (n_edges,))
        del2_leith(_grid(n_edges_loop * n_levels), (_BLOCK,), (
            tend, viscosity, divergence, relative_vorticity, *common, mesh["meshScaling"], mesh["dcEdge"],
            mesh["dvEdge"], mesh["edgeMask"], np.int32(1), dtype(config_Leith_parameter), dtype(config_Leith_dx),
            dtype(config_Leith_visc2_max), np.int32(n_edges_loop), np.int32(n_levels)))
    if del4_on:
        max_edges = mesh["edgesOnCell"].shape[1]
        vertex_degree = mesh["edgesOnVertex"].shape[1]
        _check("meshScalingDel4", mesh["meshScalingDel4"], dtype, (n_edges,))
        _check("maxLevelCell", mesh["maxLevelCell"], cp.int32, (n_cells,))
        _check("maxLevelVertexTop", mesh["maxLevelVertexTop"], cp.int32, (n_vertices,))
        _check("nEdgesOnCell", mesh["nEdgesOnCell"], cp.int32, (n_cells,))
        _check("edgesOnCell", mesh["edgesOnCell"], cp.int32, (n_cells, max_edges))
        _check("edgeSignOnCell", mesh["edgeSignOnCell"], cp.int32, (n_cells, max_edges))
        _check("edgesOnVertex", mesh["edgesOnVertex"], cp.int32, (n_vertices, vertex_degree))
        _check("edgeSignOnVertex", mesh["edgeSignOnVertex"], cp.int32, (n_vertices, vertex_degree))
        _check("areaCell", mesh["areaCell"], dtype, (n_cells,))
        _check("areaTriangle", mesh["areaTriangle"], dtype, (n_vertices,))
        delsq_u = _scratch((n_edges, n_levels), dtype)
        delsq_vorticity = _scratch((n_vertices, n_levels), dtype)
        delsq_divergence = _scratch((n_cells, n_levels), dtype)
        n_edges_loop = loop_extent("edges", 3, n_edges)
        _function(precision, "ocn_vel_hmix_del4_delsq_u_v842")(_grid(n_edges_loop), (_BLOCK,), (
            delsq_u, divergence, relative_vorticity, *common, mesh["dcEdge"], mesh["dvEdge"],
            np.int32(n_edges_loop), np.int32(n_levels)))
        n_vertices_loop = loop_extent("vertices", 2, n_vertices)
        _function(precision, "ocn_vel_hmix_del4_delsq_vorticity_v842")(_grid(n_vertices_loop), (_BLOCK,), (
            delsq_vorticity, delsq_u, mesh["maxLevelVertexTop"], mesh["edgesOnVertex"], mesh["edgeSignOnVertex"],
            mesh["dcEdge"], mesh["areaTriangle"], np.int32(n_vertices_loop), np.int32(n_levels),
            np.int32(vertex_degree)))
        n_cells_loop = loop_extent("cells", 2, n_cells)
        _function(precision, "ocn_vel_hmix_del4_delsq_divergence_v842")(_grid(n_cells_loop), (_BLOCK,), (
            delsq_divergence, delsq_u, mesh["maxLevelCell"], mesh["nEdgesOnCell"], mesh["edgesOnCell"],
            mesh["edgeSignOnCell"], mesh["dvEdge"], mesh["areaCell"], np.int32(n_cells_loop), np.int32(n_levels),
            np.int32(max_edges)))
        n_edges_loop = loop_extent("edges", 1, n_edges)
        _function(precision, "ocn_vel_hmix_del4_tend_v842")(_grid(n_edges_loop), (_BLOCK,), (
            tend, delsq_divergence, delsq_vorticity, *common, mesh["meshScalingDel4"], mesh["dcEdge"],
            mesh["dvEdge"], mesh["edgeMask"], dtype(config_mom_del4), dtype(config_mom_del4_div_factor),
            np.int32(n_edges_loop), np.int32(n_levels)))
    if config_use_mom_del4_tensor:
        _check("meshScalingDel4", mesh["meshScalingDel4"], dtype, (n_edges,))
        coef = dtype(config_mom_del4_tensor)
        # first div(grad()): the vector's normal and tangential components at every edge
        tensor.strain_rate_edges(normal_velocity, tangential_velocity, viscosity, mesh["meshScalingDel4"], coef,
                                 mode=1)
        normal, tangential = tensor.divergence_to_edges()
        # second div(grad()), from those components
        tensor.strain_rate_edges(normal, tangential, viscosity, mesh["meshScalingDel4"], coef, mode=2,
                                 visc_all_levels=visc_all_levels)
        tensor.divergence_to_tend(tend, subtract=True)


class _TensorOperators:
    """MPAS's tensor operators on one block, for the tensor hmix forms: the
    scratch fields (strainRateR3Cell, strainRateR3Edge, divTensorR3Cell,
    outerProductEdge, normalVectorEdge, tangentialVectorEdge), zeroed.

    The cell and edge scratch carry one row past the arrays: the integrators
    cut the pools to nCells and nEdges rows, but a boundary edge still names
    cell nCells+1 and an outermost halo cell edge nEdges+1. MPAS zeroes
    those garbage elements of strainRateR3Cell and divTensorR3Cell; the
    extra rows here stay zero. The edge-indexed mesh fields the cell kernels
    read (dvEdge, edgeNormalVectors) get a zero row there too (MPAS's
    garbage edge; it reaches only the outermost halo cells)."""

    def __init__(self, mesh, normal_velocity, tangential_velocity, precision, n_cells, n_edges, n_levels):
        import cupy as cp
        from .tend_v842 import _EXTENTS
        dtype = PRECISIONS[precision]
        self.max_edges = mesh["edgesOnCell"].shape[1]
        for name, a in (("normalVelocity", normal_velocity), ("tangentialVelocity", tangential_velocity)):
            if a is None:
                raise ValueError(f"the tensor hmix forms read {name}")
            _check(name, a, dtype, (n_edges, n_levels))
        _check("maxLevelEdgeTop", mesh["maxLevelEdgeTop"], cp.int32, (n_edges,))
        _check("cellsOnEdge", mesh["cellsOnEdge"], cp.int32, (n_edges, 2))
        _check("edgeMask", mesh["edgeMask"], cp.int32, (n_edges, n_levels))
        _check("nEdgesOnCell", mesh["nEdgesOnCell"], cp.int32, (n_cells,))
        _check("edgesOnCell", mesh["edgesOnCell"], cp.int32, (n_cells, self.max_edges))
        _check("edgeSignOnCell", mesh["edgeSignOnCell"], cp.int32, (n_cells, self.max_edges))
        _check("areaCell", mesh["areaCell"], dtype, (n_cells,))
        for name in TENSOR_MESH_FIELDS:
            if mesh.get(name) is None:
                raise ConfigurationRefusal(
                    knob="config_use_mom_del2_tensor | config_use_mom_del4_tensor", value=True,
                    reason=f"the tensor hmix forms read {name}, which v8.4.2 forms at start-up "
                           "(mpas_initialize_vectors, not ported); the mesh pool must carry it",
                    declaration=f"no tensor hmix form, or a mesh pool with {name}")
            _check(name, mesh[name], dtype, (n_edges, 3))
        self.mesh, self.precision, self.dtype = mesh, precision, dtype
        self.n_cells, self.n_edges, self.n_levels = n_cells, n_edges, n_levels
        extents = _EXTENTS.get()
        # 'nCells' and 'nEdges' (= nCellsArray/nEdgesArray(size)); the owned edges nEdgesArray(1)
        self.n_cells_compute = n_cells if extents is None else extents["cells"][-1]
        self.n_edges_compute = n_edges if extents is None else extents["edges"][-1]
        self.n_edges_owned = loop_extent("edges", 1, n_edges)
        n_cell_rows = max(n_cells, int(mesh["cellsOnEdge"].max()) if n_edges else 0)
        # MPAS's arrays end at nCells+1 / nEdges+1; past that is an index no MPAS mesh holds
        inside = cp.arange(self.max_edges)[None, :] < mesh["nEdgesOnCell"][:, None]
        n_edge_rows = max(n_edges, int(cp.where(inside, mesh["edgesOnCell"], 0).max()) if n_cells else 0)
        if n_cell_rows > n_cells + 1 or n_edge_rows > n_edges + 1:
            raise ValueError("cellsOnEdge or edgesOnCell names an element past nCells+1 or nEdges+1")
        self.outer = cp.zeros((n_edge_rows, n_levels, 6), dtype)
        self.strain_cell = cp.zeros((n_cell_rows, n_levels, 6), dtype)
        self.strain_edge = cp.zeros((n_edge_rows, n_levels, 6), dtype)
        self.div_cell = cp.zeros((n_cell_rows, n_levels, 3), dtype)

        def padded(a):
            if a.shape[0] == n_edge_rows:
                return a
            out = cp.zeros((n_edge_rows,) + a.shape[1:], a.dtype)
            out[:n_edges] = a
            return out
        self.dv_edge = padded(mesh["dvEdge"])
        self.edge_normals = padded(mesh["edgeNormalVectors"])
        self.normal = cp.zeros((n_edges, n_levels), dtype)
        self.tangential = cp.zeros((n_edges, n_levels), dtype)

    def _launch(self, name, n_threads, args):
        _function(self.precision, name)(_grid(n_threads), (_BLOCK,), args)

    def strain_rate_edges(self, normal, tangential, viscosity, mesh_scaling, coef, *, mode, visc_all_levels=False):
        """mpas_strain_rate_R3Cell, mpas_matrix_cell_to_edge and the tensor
        tendency's scaling loop (mode 0 del2, 1 and 2 del4's two passes)."""
        m, nl = self.mesh, np.int32(self.n_levels)
        ne, nc = self.n_edges_compute, self.n_cells_compute
        self._launch("ocn_tensor_outer_product_v842", ne * self.n_levels, (
            self.outer, normal, tangential, m["edgeNormalVectors"], m["edgeTangentVectors"], np.int32(ne), nl))
        self._launch("ocn_tensor_strain_rate_cells_v842", self.n_cells * self.n_levels, (
            self.strain_cell, self.outer, m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"], self.dv_edge,
            m["areaCell"], np.int32(nc), np.int32(self.n_cells), nl, np.int32(self.max_edges)))
        self._launch("ocn_tensor_cell_to_edge_scaled_v842", ne * self.n_levels, (
            self.strain_edge, viscosity, self.strain_cell, m["cellsOnEdge"], m["maxLevelEdgeTop"], mesh_scaling,
            coef, np.int32(mode), np.int32(bool(visc_all_levels)), np.int32(ne), nl))

    def _divergence(self):
        m = self.mesh
        self._launch("ocn_tensor_divergence_cells_v842", self.n_cells * self.n_levels, (
            self.div_cell, self.strain_edge, m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"], self.dv_edge,
            m["areaCell"], self.edge_normals, np.int32(self.n_cells_compute), np.int32(self.n_cells),
            np.int32(self.n_levels), np.int32(self.max_edges)))

    def divergence_to_edges(self):
        """mpas_divergence_of_tensor_R3Cell, then mpas_vector_R3Cell_to_2DEdge."""
        m, ne = self.mesh, self.n_edges_compute
        self._divergence()
        self._launch("ocn_tensor_vector_to_edge_v842", ne * self.n_levels, (
            self.normal, self.tangential, self.div_cell, m["cellsOnEdge"], m["edgeNormalVectors"],
            m["edgeTangentVectors"], np.int32(1), np.int32(ne), np.int32(self.n_levels)))
        return self.normal, self.tangential

    def divergence_to_tend(self, tend, *, subtract):
        """mpas_divergence_of_tensor_R3Cell, mpas_vector_R3Cell_to_normalVectorEdge
        and the tendency over the owned edges."""
        m, ne = self.mesh, self.n_edges_compute
        self._divergence()
        result = self.normal
        self._launch("ocn_tensor_vector_to_edge_v842", ne * self.n_levels, (
            result, self.tangential, self.div_cell, m["cellsOnEdge"], m["edgeNormalVectors"], m["edgeTangentVectors"],
            np.int32(0), np.int32(ne), np.int32(self.n_levels)))
        self._launch("ocn_tensor_tend_v842", self.n_edges_owned * self.n_levels, (
            tend, result, m["maxLevelEdgeTop"], m["edgeMask"], np.int32(int(subtract)),
            np.int32(self.n_edges_owned), np.int32(self.n_levels)))
