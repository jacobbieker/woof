"""Cases and the stream layout for MPAS-Seaice's mesh init (``seaice_init_mesh``).

The reference is ``tools/mpas_seaice_oracle/run_mesh_init.F90``: ``seaice_init_mesh``, ``rescale_mesh``,
``coriolis_parameter``, ``init_boundary`` and the ``interior_*`` routines cut verbatim out of v8.4.2's
``mpas_seaice_mesh.F`` (53-615), compiled with gfortran -O0 -ffp-contract=off at RKIND 8 and run on a
mesh each case builds. The port (:mod:`woof.hex.mpas_seaice.mesh_init_v842`) is held to its words.

The meshes are synthetic (random positions, areas and connectivity: the routines do arithmetic on what they
are given, so the words, not the geometry, are what is compared). The cases cover:

- a cold start on a sphere that is not the sea ice's: the radius rescale of every position, area, kite
  area, ``dvEdge`` and ``dcEdge`` (the unit sphere, and one a little off ``earthRadius``), with the
  Coriolis parameter;
- a cold start on ``earthRadius`` itself (v8.4.2 still runs the rescale: the words may move);
- a restart on ``earthRadius`` (nothing rescaled), the Coriolis parameter off (``fVertex`` left alone),
  a mesh not on a sphere (no rescale);
- halo elements (``nXSolve < nX``: left alone), missing neighbours as 0 and as ``nCells + 1``, entries
  past ``nEdgesOnCell``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_stream as _stream

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_seaice_mesh_init"
REAL, INT, DIM = _stream.REAL, _stream.INT, _stream.DIM
PRECISION = "r8"
_C, _E, _V = ("C1",), ("E1",), ("V1",)
FIELDS = (
    *(("mesh", name, DIM, ()) for name in ("nCells", "nEdges", "nVertices", "vertexDegree", "nCellsSolve",
                                            "nEdgesSolve", "nVerticesSolve")),
    *(("mesh", name, REAL, _C) for name in ("xCell", "yCell", "zCell", "areaCell")),
    *(("mesh", name, REAL, _V) for name in ("xVertex", "yVertex", "zVertex", "areaTriangle", "latVertex",
                                            "fVertex")),
    ("mesh", "kiteAreasOnVertex", REAL, ("VD", "V1")),
    *(("mesh", name, REAL, _E) for name in ("xEdge", "yEdge", "zEdge", "dvEdge", "dcEdge")),
    ("mesh", "cellsOnVertex", INT, ("VD", "V1")), ("mesh", "cellsOnCell", INT, ("ME", "C1")),
    ("mesh", "nEdgesOnCell", INT, _C), ("mesh", "cellsOnEdge", INT, (2, "E1")),
    ("boundary", "interiorVertex", INT, _V), ("boundary", "interiorCell", INT, _C),
    ("boundary", "interiorEdge", INT, _E), ("boundary", "blockIDout", INT, (1,)),
)
#: the fields the init writes (the oracle's output words, in this order, then sphere_radius)
OUTPUTS = tuple(f"{pool}/{name}" for pool, name, kind, _ in FIELDS if kind in (REAL, INT))
#: the mesh's sphere radius when the sea ice's init is done with it (the output's last word)
EARTH_RADIUS = 6371229.0
#: (name, seed, nCells, nEdges, nVertices, solve fractions, sphere_radius, overrides)
CASES = (
    ("unit_sphere_cold_start", 20261701, 60, 150, 100, (50, 130, 85), 1.0, {}),
    ("earth_radius_off_a_little", 20261702, 48, 120, 80, (48, 120, 80), 6371220.0, {}),
    ("earth_radius_cold_start", 20261703, 36, 90, 60, (30, 80, 50), EARTH_RADIUS, {}),
    ("restart_on_earth_radius", 20261704, 40, 100, 66, (36, 90, 60), EARTH_RADIUS, {"config_do_restart": True}),
    ("coriolis_off", 20261705, 30, 75, 50, (26, 66, 44), 1.0, {"config_calculate_coriolis": False}),
    ("not_on_a_sphere", 20261706, 24, 60, 40, (24, 60, 40), 1.0, {"mesh:on_a_sphere": False,
                                                                  "config_calculate_coriolis": False}),
)
_BASE = {"config_do_restart": False, "config_calculate_coriolis": True, "mesh:on_a_sphere": True}
_MAX_EDGES, _DEGREE = 6, 3


def make_case(name, seed, nc, ne, nv, solve, radius, overrides) -> dict:
    rs = np.random.RandomState(seed)

    def uniform(lo, hi, shp):
        return lo + (hi - lo) * rs.random_sample(shp)

    def position(n, scale):
        # correctly rounded operations only (no libm log, no BLAS norm), so the words are the same on every host
        v = uniform(-1.0, 1.0, (n + 1, 3))
        v = v / np.sqrt(v[:, 0:1] * v[:, 0:1] + v[:, 1:2] * v[:, 1:2] + v[:, 2:3] * v[:, 2:3])
        v = v * (scale * uniform(0.97, 1.03, (n + 1, 1)))   # not on the sphere: the norm matters
        return v[:, 0].copy(), v[:, 1].copy(), v[:, 2].copy()

    def ids(shape, count, p_missing=0.08):
        """Cell ids 1..count, with some missing as 0 and some as count + 1 (the framework's dummy)."""
        out = rs.randint(1, count + 1, shape)
        pick = rs.random_sample(shape)
        out[pick < p_missing / 2] = 0
        out[(pick >= p_missing / 2) & (pick < p_missing)] = count + 1
        return out.astype(np.int32)

    config = dict(_BASE, **overrides)
    config["mesh:sphere_radius"] = float(radius)
    config["config_dt"] = 1800.0
    cell_area = 4.0 * 3.141592653589793 * radius ** 2 / nc
    xc, yc, zc = position(nc, radius)
    xv, yv, zv = position(nv, radius)
    xe, ye, ze = position(ne, radius)
    nedges_on_cell = rs.randint(5, _MAX_EDGES + 1, nc + 1).astype(np.int32)
    coc = ids((nc + 1, _MAX_EDGES), nc, 0.12)
    coc[np.arange(_MAX_EDGES)[None, :] >= nedges_on_cell[:, None]] = nc + 1   # past nEdgesOnCell
    # entries past nEdgesOnCell that would flip interiorCell if read
    past = np.arange(_MAX_EDGES)[None, :] >= nedges_on_cell[:, None]
    coc[past & (rs.random_sample(coc.shape) < 0.5)] = nc + 7
    pools = {
        "mesh": {
            "nCells": nc, "nEdges": ne, "nVertices": nv, "vertexDegree": _DEGREE,
            "nCellsSolve": solve[0], "nEdgesSolve": solve[1], "nVerticesSolve": solve[2],
            "xCell": xc, "yCell": yc, "zCell": zc, "areaCell": cell_area * uniform(0.7, 1.3, nc + 1),
            "xVertex": xv, "yVertex": yv, "zVertex": zv, "areaTriangle": uniform(0.5, 1.5, nv + 1) * cell_area,
            "latVertex": uniform(-1.5707963267948966, 1.5707963267948966, nv + 1), "fVertex": np.full(nv + 1, -123.0),
            "kiteAreasOnVertex": cell_area * uniform(0.1, 0.5, (nv + 1, _DEGREE)),
            "xEdge": xe, "yEdge": ye, "zEdge": ze,
            "dvEdge": radius * uniform(0.05, 0.3, ne + 1), "dcEdge": radius * uniform(0.05, 0.3, ne + 1),
            "cellsOnVertex": ids((nv + 1, _DEGREE), nc), "cellsOnCell": coc, "nEdgesOnCell": nedges_on_cell,
            "cellsOnEdge": ids((ne + 1, 2), nc),
        },
        "boundary": {"interiorVertex": np.full(nv + 1, -1, np.int32), "interiorCell": np.full(nc + 1, -1, np.int32),
                     "interiorEdge": np.full(ne + 1, -1, np.int32), "blockIDout": np.full(1, -1, np.int32)},
    }
    dims = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": 1, "vertexDegree": _DEGREE,
            "maxEdges": _MAX_EDGES}
    return {"name": name, "precision": PRECISION, "dims": dims, "config": config, "dt": 1800.0, "pools": pools}


def cases() -> list[dict]:
    return [make_case(*row) for row in CASES]


def input_bytes(case: dict) -> bytes:
    return _stream.input_bytes(FIELDS, case)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    """The driver's output: every real and integer field, then ``sphere_radius`` (``sphere_radius`` key)."""
    out = _stream.read_outputs(FIELDS, raw[:-8], case)
    out["sphere_radius"] = np.frombuffer(raw[-8:], "<f8").astype(np.float64)
    return out


def load_fixture() -> dict[str, dict[str, np.ndarray]]:
    with np.load(FIXTURE_DIR / "oracle-r8.npz") as data:
        out: dict[str, dict[str, np.ndarray]] = {}
        for key in data.files:
            case, field = key.split("::", 1)
            out.setdefault(case, {})[field] = data[key]
        return out


def run_gpu(case: dict) -> dict[str, np.ndarray]:
    """The port on the case, as ``seaice_init_mesh`` runs it: every output field and ``sphere_radius``."""
    import cupy as cp
    from woof.hex.mpas_seaice import mesh_init_v842 as mi

    pools = _stream.on_device(FIELDS, case)
    configs = dict(case["config"])
    mi.initialize(pools, configs, restart=bool(configs["config_do_restart"]))
    out = {f"{pool}/{name}": cp.asnumpy(pools[pool][name]) for pool, name, kind, _ in FIELDS if kind in (REAL, INT)}
    out["sphere_radius"] = np.array([configs["mesh:sphere_radius"]])
    return out


def word_mismatches(got: dict[str, np.ndarray], want: dict[str, np.ndarray]) -> dict[str, int]:
    """Per field, the words that differ as bit patterns (the fields that differ only)."""
    bad = {k: _stream.word_mismatches(got[k], want[k]) for k in want}
    return {k: v for k, v in bad.items() if v}
