"""MPAS-Ocean v8.4.2: the forward mode's mesh initialisation on the GPU.

What ``ocn_forward_mode_init`` and ``ocn_init_routines_block`` derive from the
mesh (and init) file before the first step, which an MPAS file does not
carry (a v8.4.2 init file has no ``derivTwo`` or ``coeffs_reconstruct``):

- :func:`vert_coord`: ``ocn_init_routines_vert_coord`` (the reference grid's
  top interfaces, thicknesses and mid-depths, and
  ``vertCoordMovementWeights`` for 'fixed' and 'uniform_stretching'). Its
  consistency checks only write to MPAS's log; they are not ported;
- :func:`compute_max_level`: ``ocn_init_routines_compute_max_level`` (the
  edge and vertex level extents, the boundary and mask fields);
- :func:`setup_sign_and_index_fields`:
  ``ocn_init_routines_setup_sign_and_index_fields``;
- :func:`initialize_deriv_two` and :func:`tracer_advection_coefficients`:
  ``mpas_initialize_deriv_two`` (the quadratic fit's second derivatives,
  ``mpas_poly_fit_2``) and ``mpas_tracer_advection_coefficients`` (the
  stencils sorted by global cell id, the coefficients, the high-order mask);
- :func:`initialize_vectors` (``mpas_rbf_interp_initialize``),
  :func:`initialize_tangent_vectors` and :func:`init_reconstruct`
  (``mpas_init_reconstruct(includeHalos=.true.)``), periodic meshes included;
- :func:`forward_mode_init`: all of it in v8.4.2's order around
  :func:`woof.hex.mpas_ocean.forward_v842.cold_start`, then the startup
  ``mpas_reconstruct`` of the velocity.

The kernels (``mesh_init_v842.cu``) are held word for word to the native
v8.4.2 ocean_model (``tools/mpas_ocean_native``, built with gfortran -O0
-ffp-contract=off -ffrontend-optimize at RKIND 4 and 8;
``tests/test_mpas_ocean_stream_io.py``).

libm (decision D4 of the MPAS-Ocean plan): RKIND 4 calls glibc's sinf, cosf
and asinf. At RKIND 8 the planar fit calls binary64 ``sin`` and ``cos``: exact
mode (``config_physics_mode = 'exact'``) takes glibc's words, the opt-in
transcription (``WOOF_GLIBC239_LIBM64=1``), and is refused without it; correct
mode calls the correctly rounded ones. The sphere's fit also calls ``asin``:
in correct mode a sphere at RKIND 8 without the opt-in calls the correctly
rounded sin/cos and CORE-MATH's correctly rounded ``asin``
(``cr_asin_flt64.cuh``; within 1 ulp of glibc's, not word-exact, the same
words on every backend); exact mode needs the opt-in, and with it both modes
take glibc's words.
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
    "src/core_ocean/shared/mpas_ocn_init_routines.F:93-309,378-514,529-700",
    "src/core_ocean/mode_forward/mpas_ocn_forward_mode.F:198-260",
    "src/operators/mpas_tracer_advection_helpers.F:87-722",
    "src/operators/mpas_geometry_utils.F:27-189,239-296",
    "src/operators/mpas_matrix_operations.F:456-564",
    "src/operators/mpas_vector_operations.F:95-121,652-889",
    "src/operators/mpas_rbf_interpolation.F:131-139,1079-1145,1369-1376,1527-1570,1670-1840",
    "src/operators/mpas_vector_reconstruction.F:61-191",
)
MODULE_OPTIONS = COMPILE_OPTIONS
MATH_HEADERS = {"r4": ("glibc_trig_flt32.cuh",), "r8": ("glibc_flt64.cuh", "f64cr.cuh")}
#: the largest maxEdges the kernels' thread-local systems hold (MI_MAXE)
MAX_EDGES = 16
_BLOCK = 128


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def module_source(precision: str = "r4", trig: str = "cr") -> str:
    """The kernel unit; at RKIND 8 ``trig`` picks glibc's binary64 sin/cos/asin
    (``'glibc'``, the opt-in transcription), the correctly rounded sin/cos (``'cr'``) or those and
    CORE-MATH's correctly rounded asin (``'cr_sphere'``, corrected mode on a sphere)."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    math = "\n".join((root / name).read_text(encoding="utf-8") for name in MATH_HEADERS[precision])
    body = files("woof.hex.mpas_ocean").joinpath("mesh_init_v842.cu").read_text(encoding="utf-8")
    if precision == "r4":
        return math + "\n" + body
    prelude = "#define MPAS_RKIND8 1\n"
    if trig == "glibc":
        from woof.core import glibc239_gpu
        prelude += "#define MI_TRIG_GLIBC 1\n" + glibc239_gpu.header_text()
    elif trig == "cr_sphere":
        prelude += "#define MI_CR_SPHERE 1\n" + (root / "cr_asin_flt64.cuh").read_text(encoding="utf-8")
    return prelude + math + "\n" + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...], trig: str):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision, trig), options, None,
                                   f"ocn_mesh_init_v842_{precision}_{trig}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(precision: str, name: str, n: int, args: tuple, trig: str = "cr") -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, precision, launch_options(), trig if precision == "r8" else "cr") \
            .get_function(name)(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def _sphere(configs: dict) -> bool:
    return bool(configs.get("mesh:on_a_sphere", False))


def trig(configs: dict, precision: str) -> str:
    """The binary64 trig the fit calls ('glibc', 'cr', or 'cr_sphere': the correctly rounded sin/cos and the
    correctly rounded asin), refusing exact mode's without the opt-in."""
    if precision != "r8":
        return "cr"
    from woof.hex.mpas_ice import rkind
    if _sphere(configs):
        if rkind.trig64():
            return "glibc"
        if quirk_corrections.all_on(configs):
            return "cr_sphere"
        _refuse(quirk_corrections.MODE_KEY, "exact",
                rkind.trig_refusal("mpas_initialize_deriv_two calls glibc's double sin, cos and asin"),
                "config_physics_mode = 'correct' (the correctly rounded asin, within 1 ulp of glibc's), or "
                "WOOF_GLIBC239_LIBM64=1 for word-exact parity")
    if quirk_corrections.all_on(configs):
        return "cr"
    if not rkind.trig64():
        _refuse(quirk_corrections.MODE_KEY, "exact",
                rkind.trig_refusal("mpas_initialize_deriv_two calls glibc's double sin and cos"),
                "config_physics_mode = 'correct' (correctly rounded sin/cos), or WOOF_GLIBC239_LIBM64=1")
    return "glibc"


def check_mesh(mesh: dict) -> None:
    """Refuse, by name, a mesh the kernels' thread-local systems do not hold."""
    me = int(mesh["edgesOnCell"].shape[1])
    if me > MAX_EDGES:
        _refuse("maxEdges", me, f"the fits' thread-local systems hold at most {MAX_EDGES} edges on a cell",
                f"maxEdges <= {MAX_EDGES}")


def check_max_level_cell(mesh: dict) -> None:
    """Refuse a computed cell with ``maxLevelCell < 1``: zMid (``mpas_ocn_diagnostics.F`` ``kmax-1 = 0``) and
    KPP's surface layer (``kp-1``) index level 0, before the column, so the result is not defined (B197)."""
    import cupy as cp
    n = int(mesh["nCellsArray"][-1]) if "nCellsArray" in mesh else int(mesh["nCells"])
    bad = int(cp.count_nonzero(cp.asarray(mesh["maxLevelCell"])[:n] < 1))
    if bad:
        _refuse("maxLevelCell", bad, f"{bad} computed cell(s) have maxLevelCell < 1: zMid and KPP's surface "
                "layer read level 0, outside the column", "every computed cell with maxLevelCell >= 1")


def _dims(m: dict) -> tuple[int, int, int, int]:
    return int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"]), int(m["nVertLevels"])


def edge_angle(*, mesh: dict, configs: dict) -> tuple:
    """``cos(angleEdge)`` and ``sin(angleEdge)`` with the fit's libm (:func:`trig`)."""
    import cupy as cp
    angle, n = mesh["angleEdge"], int(mesh["nEdges"])
    precision = _precision_of(angle)
    out = tuple(cp.zeros(n + 1, PRECISIONS[precision]) for _ in range(2))
    _launch(precision, "ocn_mi_edge_angle_v842", n, (*out, angle, np.int32(n)), trig(configs, precision))
    return out


def vert_coord(*, mesh: dict, vertical_mesh: dict, configs: dict) -> None:
    """``ocn_init_routines_vert_coord`` (its log-only consistency checks aside)."""
    import cupy as cp
    m = mesh
    precision = _precision_of(m["refBottomDepth"])
    nl = int(m["nVertLevels"])
    _launch(precision, "ocn_mi_vert_coord_v842", 1, (
        m["refBottomDepthTopOfCell"], vertical_mesh["refLayerThickness"], vertical_mesh["refZMid"],
        m["refBottomDepth"], np.int32(nl)))
    movement = configs.get("config_vert_coord_movement", "uniform_stretching")
    w = m["vertCoordMovementWeights"]
    if movement == "fixed":
        w[...] = 0
        w[0] = 1
    elif movement == "uniform_stretching":
        w[...] = 1
    del cp


def compute_max_level(*, mesh: dict) -> None:
    """``ocn_init_routines_compute_max_level``."""
    m = mesh
    i32 = np.int32
    nc, ne, nv, nl = _dims(m)
    vd = int(m["cellsOnVertex"].shape[1])
    precision = _precision_of(m["dcEdge"])
    _launch(precision, "ocn_mi_max_level_edges_v842", ne + 1, (
        m["maxLevelEdgeTop"], m["maxLevelEdgeBot"], m["boundaryEdge"], m["edgeMask"], m["maxLevelCell"],
        m["cellsOnEdge"], i32(ne), i32(nl)))
    _launch(precision, "ocn_mi_max_level_vertices_v842", nv + 1, (
        m["maxLevelVertexBot"], m["maxLevelVertexTop"], m["vertexMask"], m["maxLevelCell"], m["cellsOnVertex"],
        i32(nv), i32(vd), i32(nl)))
    _launch(precision, "ocn_mi_max_level_cells_v842", nc + 1, (
        m["cellMask"], m["boundaryCell"], m["maxLevelCell"], i32(nc), i32(nl)))
    _launch(precision, "ocn_mi_zero_int_v842", (nv + 1) * nl, (m["boundaryVertex"], i32((nv + 1) * nl)))
    _launch(precision, "ocn_mi_mark_boundaries_v842", ne, (
        m["boundaryCell"], m["boundaryVertex"], m["boundaryEdge"], m["cellsOnEdge"], m["verticesOnEdge"], i32(ne),
        i32(nl)))


def setup_sign_and_index_fields(*, mesh: dict) -> None:
    """``ocn_init_routines_setup_sign_and_index_fields``; ``edgeSignOnVertex``
    as wide as the pool holds it (vertexDegree for the step, maxEdges in a file)."""
    m = mesh
    i32 = np.int32
    nc, ne, nv, _ = _dims(m)
    me, vd = int(m["edgesOnCell"].shape[1]), int(m["cellsOnVertex"].shape[1])
    precision = _precision_of(m["dcEdge"])
    _launch(precision, "ocn_mi_cell_signs_v842", nc + 1, (
        m["edgeSignOnCell"], m["kiteIndexOnCell"], m["nEdgesOnCell"], m["edgesOnCell"], m["verticesOnCell"],
        m["cellsOnEdge"], m["cellsOnVertex"], i32(nc), i32(me), i32(vd)))
    _launch(precision, "ocn_mi_vertex_signs_v842", nv + 1, (
        m["edgeSignOnVertex"], m["edgesOnVertex"], m["verticesOnEdge"], i32(nv), i32(m["edgeSignOnVertex"].shape[1]),
        i32(vd)))


def initialize_deriv_two(*, mesh: dict, configs: dict) -> None:
    """``mpas_initialize_deriv_two``: ``derivTwo`` zeroed, then each cell's sides."""
    m = mesh
    i32 = np.int32
    check_mesh(m)
    nc = int(m["nCells"])
    precision = _precision_of(m["dcEdge"])
    real = PRECISIONS[precision]
    d2 = m["derivTwo"]
    d2[...] = 0
    radius = real(configs.get("mesh:sphere_radius", 0.0))
    _launch(precision, "ocn_mi_deriv_two_v842", nc, (
        d2, m["nEdgesOnCell"], m["cellsOnCell"], m["edgesOnCell"], m["cellsOnEdge"], m["verticesOnEdge"],
        m["xCell"], m["yCell"], m["zCell"], m["xVertex"], m["yVertex"], m["zVertex"], m["angleEdge"], m["dcEdge"],
        i32(nc), i32(m["edgesOnCell"].shape[1]), i32(d2.shape[2]), i32(_sphere(configs)), radius),
        trig(configs, precision))


def tracer_advection_coefficients(*, mesh: dict, configs: dict) -> None:
    """``mpas_tracer_advection_coefficients`` with ``maxLevelCell``,
    ``highOrderAdvectionMask`` and ``boundaryCell`` given (as
    ``ocn_init_routines_block`` calls it)."""
    m = mesh
    i32 = np.int32
    nc, ne, _, nl = _dims(m)
    precision = _precision_of(m["dcEdge"])
    mask = m["highOrderAdvectionMask"]
    mask[...] = 0
    _launch(precision, "ocn_mi_adv_coefs_v842", ne, (
        m["advCoefs"], m["advCoefs3rd"], m["nAdvCellsForEdge"], m["advCellsForEdge"], mask, m["derivTwo"],
        m["boundaryCell"], m["cellsOnEdge"], m["nEdgesOnCell"], m["cellsOnCell"], m["indexToCellID"], m["dcEdge"],
        m["dvEdge"], i32(nc), i32(ne), i32(m["edgesOnCell"].shape[1]), i32(m["derivTwo"].shape[2]),
        i32(m["advCoefs"].shape[1]), i32(nl)))
    if int(configs.get("config_horiz_tracer_adv_order", 3)) == 2:
        mask[...] = 0


def _periodic(configs: dict, real) -> tuple:
    return (np.int32(bool(configs.get("mesh:is_periodic", False))), real(configs.get("mesh:x_period", 0.0)),
            real(configs.get("mesh:y_period", 0.0)))


def initialize_vectors(*, mesh: dict, configs: dict) -> None:
    """``mpas_initialize_vectors``: ``localVerticalUnitVectors``,
    ``edgeNormalVectors`` and ``cellTangentPlane`` (with
    :func:`initialize_tangent_vectors`' ``edgeTangentVectors``, which the
    same edge pass forms)."""
    m = mesh
    i32 = np.int32
    nc, ne, _, _ = _dims(m)
    precision = _precision_of(m["dcEdge"])
    real = PRECISIONS[precision]
    _launch(precision, "ocn_mi_vertical_vectors_v842", nc + 1, (
        m["localVerticalUnitVectors"], m["xCell"], m["yCell"], m["zCell"], i32(nc), i32(_sphere(configs))))
    _launch(precision, "ocn_mi_edge_vectors_v842", ne + 1, (
        m["edgeNormalVectors"], m["edgeTangentVectors"], m["cellsOnEdge"], m["verticesOnEdge"], m["xCell"],
        m["yCell"], m["zCell"], m["xEdge"], m["yEdge"], m["zEdge"], m["xVertex"], m["yVertex"], m["zVertex"],
        i32(nc), i32(ne), *_periodic(configs, real)))
    _launch(precision, "ocn_mi_tangent_plane_v842", nc, (
        m["cellTangentPlane"], m["localVerticalUnitVectors"], m["edgeNormalVectors"], m["edgesOnCell"], i32(nc),
        i32(m["edgesOnCell"].shape[1])))


def initialize_tangent_vectors(*, mesh: dict, configs: dict) -> None:
    """``mpas_initialize_tangent_vectors``: formed by :func:`initialize_vectors`' edge pass."""
    del mesh, configs


def init_reconstruct(*, mesh: dict, configs: dict, include_halos: bool = True) -> None:
    """``mpas_init_reconstruct``: ``coeffs_reconstruct`` over nCells (with the
    halos) or nCellsSolve."""
    m = mesh
    i32 = np.int32
    check_mesh(m)
    nc = int(m["nCells"])
    count = nc if include_halos else int(m["nCellsSolve"])
    precision = _precision_of(m["dcEdge"])
    real = PRECISIONS[precision]
    _launch(precision, "ocn_mi_init_reconstruct_v842", nc + 1, (
        m["coeffs_reconstruct"], m["nEdgesOnCell"], m["edgesOnCell"], m["xCell"], m["yCell"], m["zCell"],
        m["xEdge"], m["yEdge"], m["zEdge"], m["edgeNormalVectors"], m["cellTangentPlane"], i32(nc), i32(count),
        i32(m["edgesOnCell"].shape[1]), *_periodic(configs, real)))


def reconstruct_velocity(*, mesh: dict, state: dict, diagnostics: dict, configs: dict) -> None:
    """The startup ``mpas_reconstruct`` of ``normalVelocity`` (time level 1)
    to ``velocityX`` ... ``velocityMeridional``, over nCellsSolve."""
    from . import split_step_v842
    m, d = mesh, diagnostics
    i32 = np.int32
    precision = _precision_of(m["dcEdge"])
    split_step_v842.check_config({**configs, "config_time_integrator": "split_explicit"}, precision, m) \
        if _sphere(configs) else None
    nl, n_solve, me = int(m["nVertLevels"]), int(m["nCellsSolve"]), int(m["edgesOnCell"].shape[1])
    u = state["normalVelocity"]
    names = ("velocityX", "velocityY", "velocityZ", "velocityZonal", "velocityMeridional")
    split_step_v842._launch(precision, "ocn_ss_reconstruct_v842", n_solve * nl, (
        *(d[n] for n in names), u, m["coeffs_reconstruct"], m["nEdgesOnCell"], m["edgesOnCell"], m["latCell"],
        m["lonCell"], i32(n_solve), i32(nl), i32(me), i32(_sphere(configs)), i32(u.shape[1]),
        i32(d[names[0]].shape[1])))


def mesh_fields(*, mesh: dict, vertical_mesh: dict, configs: dict) -> None:
    """Every mesh field ``ocn_forward_mode_init`` derives, in its order (the
    state-independent part of ``ocn_init_routines_block`` included)."""
    check_mesh(mesh)
    check_max_level_cell(mesh)
    trig(configs, _precision_of(mesh["dcEdge"]))
    vert_coord(mesh=mesh, vertical_mesh=vertical_mesh, configs=configs)
    compute_max_level(mesh=mesh)
    setup_sign_and_index_fields(mesh=mesh)
    initialize_deriv_two(mesh=mesh, configs=configs)
    tracer_advection_coefficients(mesh=mesh, configs=configs)
    from . import init_v842
    # ocn_init_routines_compute_mesh_scaling (after the diagnostics in v8.4.2,
    # which do not read the scalings); 1 everywhere unless config_hmix_scaleWithMesh
    init_v842.compute_mesh_scaling(mesh=mesh, configs=configs)
    initialize_vectors(mesh=mesh, configs=configs)
    initialize_tangent_vectors(mesh=mesh, configs=configs)
    init_reconstruct(mesh=mesh, configs=configs, include_halos=True)


def forward_mode_init(*, pools: dict, configs: dict):
    """``ocn_forward_mode_init`` on a cold start from an MPAS init file's
    pools: :func:`mesh_fields`, then
    :func:`woof.hex.mpas_ocean.forward_v842.cold_start` (the split
    integrator's start and the state part of ``ocn_init_routines_block``),
    then the startup velocity reconstruction. Returns the clock."""
    from . import forward_v842
    mesh_fields(mesh=pools["mesh"], vertical_mesh=pools["verticalMesh"], configs=configs)
    clock = forward_v842.cold_start(pools=pools, configs=configs)
    reconstruct_velocity(mesh=pools["mesh"], state=pools["state"], diagnostics=pools["diagnostics"], configs=configs)
    return clock
