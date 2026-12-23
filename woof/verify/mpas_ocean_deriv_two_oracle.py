"""Cases for ``mpas_initialize_deriv_two`` (the tracer advection's second derivatives) on spheres.

The reference is v8.4.2's own routine with ``mpas_poly_fit_2``, ``mpas_migs``, ``mpas_elgs``,
``mpas_sphere_angle``, ``mpas_arc_length`` and ``mpas_arc_bisect`` cut verbatim out of ``src/operators``
(``tools/mpas_ocean_oracle/build.sh``, ``deriv/``), compiled with gfortran -O0 -ffp-contract=off -ffrontend-optimize at RKIND 4
and 8 (8 with the default reals promoted) and driven by ``tools/mpas_ocean_oracle/run_deriv_two.F90``. The meshes are
:func:`woof.hex.graded_mesh.graded_sphere_mesh` (a closed variable-resolution spherical Voronoi mesh), cast to the
precision, so the fit sees real cells, edges and vertices on a sphere of radius 1 and of the Earth's. The
native-model fixture (``mpas_ocean_native``) carries the planar fits only.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS
from woof.verify.measure_common import measure_report

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_deriv_two")
CASES_PER_PRECISION = True
REAL, INT, DIM = _stream.REAL, _stream.INT, _stream.DIM
MAX_EDGES, MAX_EDGES2 = 6, 14
FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nEdges", DIM, ()), ("mesh", "maxEdges", DIM, ()),
    ("mesh", "maxEdges2", DIM, ()),
    ("mesh", "nEdgesOnCell", INT, ("C1",)), ("mesh", "cellsOnCell", INT, ("ME", "C1")),
    ("mesh", "edgesOnCell", INT, ("ME", "C1")), ("mesh", "cellsOnEdge", INT, (2, "E1")),
    ("mesh", "verticesOnEdge", INT, (2, "E1")),
    ("mesh", "xCell", REAL, ("C1",)), ("mesh", "yCell", REAL, ("C1",)), ("mesh", "zCell", REAL, ("C1",)),
    ("mesh", "xVertex", REAL, ("V1",)), ("mesh", "yVertex", REAL, ("V1",)), ("mesh", "zVertex", REAL, ("V1",)),
    ("mesh", "angleEdge", REAL, ("E1",)), ("mesh", "dvEdge", REAL, ("E1",)), ("mesh", "dcEdge", REAL, ("E1",)),
    ("mesh", "derivTwo", REAL, (MAX_EDGES2 + 1, 2, "E1")),
)
#: (name, level, zoom, radius, owned cells (nCells; the rest a halo the fit skips, 0 = all), seed)
CASES = (
    ("unit_sphere", 2, 1.0, 1.0, 0, 20262111),
    ("earth_zoom3", 2, 3.0, 6371229.0, 0, 20262112),
    ("earth_halo_cut", 2, 2.0, 6371229.0, 120, 20262113),
)


def make_case(name, level, zoom, radius, owned, seed, precision="r4") -> dict:
    from woof.hex.graded_mesh import graded_sphere_mesh

    real = PRECISIONS[precision]
    mesh = graded_sphere_mesh(level=level, zoom=zoom, radius=radius, dtype=np.float64)
    nc, ne, nv = len(mesh["xCell"]), len(mesh["dcEdge"]), len(mesh["xVertex"])
    rs = np.random.RandomState(seed)

    def one_based(a, pad, width=None):
        a = np.asarray(a, np.int64)
        out = np.where(a < 0, pad, a + 1).astype(np.int32)
        return out if width is None else np.pad(out, ((0, 0), (0, width - out.shape[1])), constant_values=pad)

    cells_on_cell = np.vstack([one_based(mesh["cellsOnCell"], nc + 1, MAX_EDGES), np.full((1, MAX_EDGES), nc + 1, np.int32)])
    edges_on_cell = np.vstack([one_based(mesh["edgesOnCell"], ne + 1, MAX_EDGES), np.full((1, MAX_EDGES), ne + 1, np.int32)])
    n_edges = np.concatenate([np.asarray(mesh["nEdgesOnCell"], np.int32), [0]]).astype(np.int32)
    cells_on_edge = np.vstack([one_based(mesh["cellsOnEdge"], nc + 1), np.full((1, 2), nc + 1, np.int32)])
    vertices_on_edge = np.vstack([one_based(mesh["verticesOnEdge"], nv + 1), np.full((1, 2), nv + 1, np.int32)])
    dims = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": 1, "maxEdges": MAX_EDGES, "maxEdges2": MAX_EDGES2}
    config = {"mesh:on_a_sphere": True, "mesh:sphere_radius": float(radius), "config_physics_mode": "exact"}
    case = {"name": name, "precision": precision, "dims": dims, "config": config, "dt": 1.0}
    values = {
        "nCells": owned or nc, "nEdges": ne, "maxEdges": MAX_EDGES, "maxEdges2": MAX_EDGES2,
        "nEdgesOnCell": n_edges, "cellsOnCell": cells_on_cell, "edgesOnCell": edges_on_cell,
        "cellsOnEdge": cells_on_edge, "verticesOnEdge": vertices_on_edge,
        **{k: np.concatenate([np.asarray(mesh[k], np.float64), [0.0]]) for k in ("xCell", "yCell", "zCell", "xVertex", "yVertex", "zVertex", "dvEdge", "dcEdge")},
        "angleEdge": rs.uniform(-3.1, 3.1, ne + 1),
        "derivTwo": rs.uniform(-1.0, 1.0, (ne + 1, 2, MAX_EDGES2 + 1)),
    }
    pools: dict[str, dict] = {}
    for pool, field, kind, fshape in FIELDS:
        value = values[field]
        if kind == REAL:
            value = np.asarray(value).astype(real)
        pools.setdefault(pool, {})[field] = value
    case["pools"] = pools
    return case


def cases(precision: str = "r4", recorded: bool = True) -> list[dict]:
    """The cases, with the input words the fixture's Fortran run read (``recorded``).

    :func:`make_case` builds its meshes with the host's sin/cos, so the RKIND 8 words differ by a last bit or so
    between libms (Apple arm64 against x86 glibc). The stream the driver writes echoes every input it read, so a
    case takes those words from the fixture and the digests and word comparisons hold on any host.
    ``recorded=False`` gives this host's own generated words. A fixture that is rebuilt therefore keeps its
    inputs; delete the ``.npz`` first to record newly generated ones.
    """
    made = [make_case(*row, precision=precision) for row in CASES]
    if recorded and (FIXTURE_DIR / f"oracle-{precision}.npz").is_file():
        fixture = load_fixture(precision)
        for case in made:
            words = fixture.get(case["name"], {})
            for pool, name, kind, _ in FIELDS:
                # derivTwo is the routine's output: its input is the seeded noise make_case already set.
                value = words.get(f"{pool}/{name}")
                if kind in (REAL, INT) and name != "derivTwo" and value is not None \
                        and value.shape == case["pools"][pool][name].shape:
                    case["pools"][pool][name] = value.astype(case["pools"][pool][name].dtype)
    return made


def input_bytes(case: dict) -> bytes:
    return _stream.input_bytes(FIELDS, case)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    return _stream.read_outputs(FIELDS, raw, case)


word_mismatches = _stream.word_mismatches


def load_fixture(precision: str) -> dict[str, dict[str, np.ndarray]]:
    return _tend.load_fixture(precision, FIXTURE_DIR)


def runs(case: dict) -> bool:
    """Whether this checkout runs the case: RKIND 8 on a sphere needs the glibc 2.39 opt-in
    (``WOOF_GLIBC239_LIBM64=1``); without it exact mode refuses it by name."""
    from woof.hex.mpas_ice import rkind
    return not (case["precision"] == "r8" and not rkind.trig64())


def run_gpu(case: dict) -> dict[str, np.ndarray]:
    """Run ``woof.hex.mpas_ocean.mesh_init_v842.initialize_deriv_two`` on ``case``."""
    import cupy as cp
    from woof.hex.mpas_ocean import mesh_init_v842 as mi

    dev = _stream.on_device(FIELDS, case)
    mi.initialize_deriv_two(mesh=dev["mesh"], configs=case["config"])
    return {f"{pool}/{name}": cp.asnumpy(dev[pool][name]) for pool, name, kind, _ in FIELDS
            if kind in (REAL, INT) and dev[pool][name] is not None}


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
