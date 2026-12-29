"""Cases and the stream layout for the oracle of E3SM MALI's flux-corrected transport.

``tools/mali_oracle/build_e3sm.sh`` compiles the transport's modules verbatim with gfortran -O0
-ffp-contract=off at RKIND 4 and 8, and ``run_e3sm_fct.F90`` makes the calls of one time step. This module
builds the cases, writes that driver's input stream, reads its output and runs the port on the same words.

The meshes are :func:`woof.verify.mali_hexmesh.torus`'s, uniform and variable resolution, and one with a hole
(:func:`culled`), whose edges name the model's extra cell ``nCells + 1``. Fields are drawn in float64 from
numpy's legacy ``RandomState`` with ``random_sample`` and rounded once to the case's precision;
``input_digest`` is pinned beside the fixture.
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from woof.verify import mali_hexmesh
from woof.verify.measure_common import load_by_case, measure_report, word_mismatches

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mali_fct_e3sm"
PRECISIONS = {"r4": np.float32, "r8": np.float64}
INT_FIELDS = ("nEdgesOnCell", "indexToCellID", "cellsOnEdge", "verticesOnEdge", "cellsOnCell", "edgesOnCell",
              "edgeSignOnCell", "cellMask")
MESH_REAL = ("xCell", "yCell", "zCell", "areaCell", "xVertex", "yVertex", "zVertex", "dcEdge", "dvEdge", "angleEdge")
STATE = ("layerThickness", "tracer", "layerNormalVelocity", "layerThicknessEdge")
STENCIL = ("nAdvCellsForEdge", "advCellsForEdge", "advCoefs", "advCoefs3rd")
MASKS = ("advMaskHighOrder", "advMask2ndOrder")
MOVED = ("layerThickness", "tracer")
YEAR = 365.0 * 86400.0

#: (name, seed, mesh, thickness advection, tracer advection, order)
CASES = (
    ("fct_fct", 20261281, "uniform", "fct", "fct", 3),
    ("fct_fct_varres", 20261282, "varres", "fct", "fct", 3),
    ("fct_fct_hole", 20261283, "hole", "fct", "fct", 3),
    ("fct_none", 20261284, "varres", "fct", "none", 3),
    ("fo_fct", 20261285, "varres", "fo", "fct", 3),
    ("order_2", 20261286, "varres", "fct", "fct", 2),
    ("order_4", 20261287, "varres", "fct", "fct", 4),
)
MESH_N, MESH_DC, LEVELS = 12, 5000.0, 4


def with_angles(mesh: dict) -> dict:
    """``mesh`` with ``angleEdge`` (rounded to 1e-12, so that its words do not depend on the host's libm),
    ``indexToCellID`` and ``edgeSignOnCell``."""
    from woof.hex.mpas_ice.forward_v842 import edge_sign_on_cell
    normals = mesh["edgeNormalVectors"]
    angle = np.array([round(math.atan2(float(n[1]), float(n[0])), 12) for n in normals])
    return dict(mesh, angleEdge=angle, indexToCellID=np.arange(1, mesh["nCells"] + 1, dtype=np.int32),
                edgeSignOnCell=edge_sign_on_cell(mesh["nEdgesOnCell"], mesh["edgesOnCell"], mesh["cellsOnEdge"]))


def culled(mesh: dict, drop: np.ndarray) -> dict:
    """``mesh`` without the cells of ``drop`` (a mask): the index of a cell that is gone is ``nCells + 1``, and
    an edge with one cell left names it first, as MPAS's mesh tools write it."""
    keep = ~drop
    n_kept = int(keep.sum())
    new_cell = np.full(mesh["nCells"] + 2, n_kept + 1, np.int32)
    new_cell[1:-1][keep] = np.arange(1, n_kept + 1)
    cells = new_cell[mesh["cellsOnEdge"]]
    edge_kept = (cells <= n_kept).any(axis=1)
    new_edge = np.zeros(mesh["nEdges"] + 1, np.int32)
    new_edge[1:][edge_kept] = np.arange(1, int(edge_kept.sum()) + 1)
    cells, vertices = cells[edge_kept], mesh["verticesOnEdge"][edge_kept].copy()
    normals = mesh["edgeNormalVectors"][edge_kept].copy()
    turn = cells[:, 0] > n_kept
    cells[turn], vertices[turn], normals[turn] = cells[turn][:, ::-1], vertices[turn][:, ::-1], -normals[turn]
    out = dict(mesh, nCells=n_kept, nEdges=cells.shape[0], cellsOnEdge=cells, verticesOnEdge=vertices,
               edgeNormalVectors=normals, cellsOnCell=new_cell[mesh["cellsOnCell"][keep]],
               edgesOnCell=new_edge[mesh["edgesOnCell"][keep]], nEdgesOnCell=mesh["nEdgesOnCell"][keep])
    for name in ("xCell", "yCell", "zCell", "areaCell"):
        out[name] = mesh[name][keep]
    for name in ("dcEdge", "dvEdge"):
        out[name] = mesh[name][edge_kept]
    return out


@lru_cache(maxsize=None)
def mesh_of(kind: str) -> dict:
    mesh = mali_hexmesh.torus(MESH_N, MESH_DC, 0.0 if kind == "uniform" else 1.2)
    if kind == "hole":
        x0, y0 = mali_hexmesh.centre(mesh)
        away = mali_hexmesh.distance(mesh, mesh["xCell"], mesh["yCell"], x0, y0)
        order = np.argsort(np.asarray(away), kind="stable")
        drop = np.zeros(mesh["nCells"], bool)
        drop[order[-9:]] = True
        mesh = culled(mesh, drop)
    return with_angles(mesh)


def make_case(name: str, seed: int, mesh_kind: str, thickness: str, tracer: str, order: int,
              precision: str = "r4") -> dict:
    """One month over an ice dome with thin ice at its rim (without the dynamic bit), ice-free cells beyond and
    layer velocities up to a few hundred metres a year, +0 and -0 among them."""
    rs, real = np.random.RandomState(seed), PRECISIONS[precision]
    m = mesh_of(mesh_kind)
    nc, ne, nl = m["nCells"], m["nEdges"], LEVELS

    def uniform(lo, hi, shape):
        return lo + (hi - lo) * rs.random_sample(shape)

    x0, y0 = mali_hexmesh.centre(m)
    r = np.asarray(mali_hexmesh.distance(m, m["xCell"], m["yCell"], x0, y0)) / (0.42 * MESH_N * MESH_DC)
    ice = np.where(r < 1.0, 1800.0 * (1.0 - r * r) * uniform(0.6, 1.0, nc), 0.0)
    ice = np.where((r >= 1.0) & (r < 1.1), 5.0, ice)
    mask = np.where(ice > 0.0, 32, 0) | np.where(ice > 10.0, 2, 0)
    layers = ice[:, None] / nl * uniform(0.9, 1.1, (nc, nl))
    tracers = np.where(ice[:, None] > 0.0, uniform(240.0, 273.0, (nc, nl)), 0.0)
    velocity = uniform(-400.0 / YEAR, 400.0 / YEAR, (ne, nl))
    still = np.flatnonzero(rs.random_sample(ne) < 0.08)
    velocity[still] = 0.0
    velocity[still[::2]] = -0.0
    extended = np.concatenate([layers, np.zeros((1, nl))])
    upstream = np.where(velocity > 0.0, extended[m["cellsOnEdge"][:, 0] - 1], extended[m["cellsOnEdge"][:, 1] - 1])
    case = {"name": name, "precision": precision, "nCells": nc, "nEdges": ne, "nVertices": m["nVertices"],
            "nVertLevels": nl, "maxEdges": m["maxEdges"], "dt": real(30.0 * 86400.0), "coef3rd": real(0.25),
            "order": order, "thicknessAdvection": thickness, "tracerAdvection": tracer,
            "layerThickness": layers, "tracer": tracers, "layerNormalVelocity": velocity,
            "layerThicknessEdge": upstream, "cellMask": mask,
            **{k: m[k] for k in INT_FIELDS[:-1] + MESH_REAL}}
    for key in INT_FIELDS:
        case[key] = np.ascontiguousarray(case[key], np.int32)
    for key in MESH_REAL + STATE:
        case[key] = np.ascontiguousarray(case[key], real)
    return case


def cases(precision: str = "r4") -> list[dict]:
    return [make_case(*row, precision=precision) for row in CASES]


def _real(case: dict) -> np.dtype:
    return np.dtype(PRECISIONS[case["precision"]]).newbyteorder("<")


def input_bytes(case: dict) -> bytes:
    head = np.array([case["nCells"], case["nEdges"], case["nVertices"], case["nVertLevels"], case["maxEdges"],
                     int(case["thicknessAdvection"] == "fct"), int(case["tracerAdvection"] == "fct"), case["order"]],
                    "<i4")
    parts = [head.tobytes(), np.array([case["dt"], case["coef3rd"]], _real(case)).tobytes()]
    parts += [case[k].astype("<i4").tobytes() for k in INT_FIELDS]
    parts += [case[k].astype(_real(case)).tobytes() for k in MESH_REAL + STATE]
    return b"".join(parts)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    nc, ne, nl, na = case["nCells"], case["nEdges"], case["nVertLevels"], 2 * case["maxEdges"]
    out, off = {}, 0
    for name, dtype, shape in (
            ("errors", "<i4", (4,)), ("nAdvCellsForEdge", "<i4", (ne,)), ("advCellsForEdge", "<i4", (ne, na)),
            ("advCoefs", _real(case), (ne, na)), ("advCoefs3rd", _real(case), (ne, na)),
            ("advMaskHighOrder", _real(case), (ne,)), ("advMask2ndOrder", _real(case), (ne,)),
            ("layerThickness", _real(case), (nc, nl)), ("tracer", _real(case), (nc, nl))):
        dtype, n = np.dtype(dtype), int(np.prod(shape))
        out[name] = np.frombuffer(raw, dtype, n, off).reshape(shape).astype(dtype.newbyteorder("="))
        off += dtype.itemsize * n
    if off != len(raw):
        raise ValueError(f"oracle output: {len(raw) - off} trailing bytes")
    return out


def load_fixture(precision: str = "r4") -> dict[str, dict[str, np.ndarray]]:
    return load_by_case(FIXTURE_DIR / f"oracle-{precision}.npz")


def run_gpu(case: dict) -> dict[str, np.ndarray]:
    """The port's words. At RKIND 8 without glibc's binary64 sin and cos the stencil's weights are the
    oracle's (and not returned)."""
    import cupy as cp
    from woof.hex.mpas_ice import advection_v842, fct_e3sm, rkind

    real = PRECISIONS[case["precision"]]
    dev = {name: cp.asarray(case[name]) for name in INT_FIELDS + MESH_REAL + STATE}
    mesh = dict({k: dev[k] for k in INT_FIELDS[:-1] + MESH_REAL}, nCellsSolve=case["nCells"])
    config = {"config_physics_mode": "exact", "config_thickness_advection": case["thicknessAdvection"],
              "config_tracer_advection": case["tracerAdvection"], "config_horiz_tracer_adv_order": case["order"],
              "config_advection_coef_3rd_order": case["coef3rd"]}
    own = case["precision"] == "r4" or bool(rkind.trig64())
    if not own:
        want = load_fixture("r8")[case["name"]]
        mesh[fct_e3sm._COEFFICIENTS] = {name: cp.asarray(want[name]) for name in STENCIL}
    stencil = fct_e3sm.coefficients(mesh, config)
    high, second = fct_e3sm.masks(mesh, dev["cellMask"], config)
    thickness, tracers = dev["layerThickness"].copy(), dev["tracer"].copy()
    if case["thicknessAdvection"] == "fo":
        nc = np.int32(case["nCells"])
        advection_v842._function(case["precision"], "li_advect_upwind_v842")(
            advection_v842._grid(case["nCells"]), (advection_v842._BLOCK,), (
                thickness, tracers, dev["layerThickness"], dev["tracer"], dev["layerNormalVelocity"],
                dev["layerThicknessEdge"], mesh["dvEdge"], mesh["areaCell"], mesh["nEdgesOnCell"],
                mesh["edgesOnCell"], mesh["edgeSignOnCell"], mesh["cellsOnEdge"], real(case["dt"]), nc,
                np.int32(case["nVertLevels"]), np.int32(case["maxEdges"])))
    fct_e3sm.transport(
        mesh=mesh, config=config, layer_thickness=thickness, layer_thickness_old=dev["layerThickness"],
        tracers=tracers, tracers_old=dev["tracer"], layer_normal_velocity=dev["layerNormalVelocity"],
        layer_thickness_edge=dev["layerThicknessEdge"], cell_mask=dev["cellMask"], dt=case["dt"],
        advect_tracers=case["tracerAdvection"] != "none")
    out = {"layerThickness": thickness, "tracer": tracers, "advMaskHighOrder": high, "advMask2ndOrder": second}
    if own:
        out.update(stencil)
    return {name: cp.asnumpy(value) for name, value in out.items()}


def measure(reference: dict | None = None, precision: str = "r4") -> dict[str, dict[str, int]]:
    """Per case and field, the GPU words at ``precision`` that differ from the oracle's."""
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, over="got")
