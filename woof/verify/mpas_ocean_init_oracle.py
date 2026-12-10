"""Cases and the stream layout for the MPAS-Ocean init-mode oracle.

``tools/mpas_ocean_oracle/run_init.F90`` drives MPAS-Model v8.4.2's init mode
(``src/core_ocean/mode_init``, compiled verbatim) with gfortran -O0
-ffp-contract=off at RKIND 4 and 8, on one block. A case's
``oracle_init_piece`` picks what it drives:

- ``shared``: every vertical grid generator, ``ocn_alter_bottomDepth_for_pbcs``
  and ``ocn_compute_layerThickness_zMid_from_bottomDepth`` per column, the five
  cell markers, and the forward mode's maximum mesh density with
  ``ocn_init_routines_compute_mesh_scaling``;
- ``case``: ``ocn_init_mode_run``'s case setup for ``config_init_configuration``.

The planar meshes have halo cells and edges beyond ``nCellsSolve`` and
``nEdgesSolve`` (the halo edges shortest, so a minimum taken over the halo
shows), and every output field starts from noise, so a word the routine does
not write is checked too. The stream is :mod:`woof.verify.mpas_ocean_stream`'s.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.measure_common import measure_report
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_init"
CASES_PER_PRECISION = True
REAL, INT, DIM, DIMS = _stream.REAL, _stream.INT, _stream.DIM, _stream.DIMS
#: the fixed-size vertical grids and their interface counts
FIXED_GRIDS = {"60layerPHC": 61, "42layerWOCE": 43, "100layerACMEv1": 101}

SHARED_FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nEdges", DIM, ()), ("mesh", "nVertLevels", DIM, ()),
    ("mesh", "xCell", REAL, ("C1",)), ("mesh", "yCell", REAL, ("C1",)),
    ("mesh", "refBottomDepth", REAL, ("L",)), ("mesh", "bottomDepth", REAL, ("C1",)),
    ("mesh", "maxLevelCell", INT, ("C1",)), ("mesh", "cullCell", INT, ("C1",)),
    ("mesh", "pbcBottomDepth", REAL, ("C1",)), ("mesh", "pbcMaxLevelCell", INT, ("C1",)),
    ("mesh", "pbcErr", INT, ("C1",)), ("mesh", "zErr", INT, ("C1",)),
    ("mesh", "meshDensity", REAL, ("C1",)), ("mesh", "cellsOnEdge", INT, (2, "E1")),
    ("mesh", "meshScalingDel2", REAL, ("E1",)), ("mesh", "meshScalingDel4", REAL, ("E1",)),
    ("mesh", "meshScaling", REAL, ("E1",)),
    ("state", "ssh", REAL, ("C1",)),
    ("verticalMesh", "interfaceLocations_uniform", REAL, ("LP1",)),
    ("verticalMesh", "interfaceLocations_1dCVTgenerator", REAL, ("LP1",)),
    *(("verticalMesh", f"interfaceLocations_{g}", REAL, (n,)) for g, n in FIXED_GRIDS.items()),
    *(("diagnostics", name, REAL, ("L", "C1"))
      for name in ("ltBare", "zMidBare", "ltRest", "zMidRest", "restRest", "ltSsh", "zMidSsh", "restSsh")),
)

#: debugTracers' group size (index_tracer1 is its first tracer)
N_DEBUG = 2
CASE_FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nEdges", DIM, ()), ("mesh", "nVertices", DIM, ()),
    ("mesh", "nVertLevels", DIM, ()), ("mesh", "nVertLevelsP1", DIM, ()),
    ("mesh", "nCellsSolve", DIM, ()), ("mesh", "nEdgesSolve", DIM, ()),
    ("mesh", "xCell", REAL, ("C1",)), ("mesh", "yCell", REAL, ("C1",)), ("mesh", "dcEdge", REAL, ("E1",)),
    ("mesh", "refBottomDepth", REAL, ("L",)), ("mesh", "refBottomDepthTopOfCell", REAL, ("LP1",)),
    ("mesh", "vertCoordMovementWeights", REAL, ("L",)), ("mesh", "bottomDepth", REAL, ("C1",)),
    ("mesh", "maxLevelCell", INT, ("C1",)), ("mesh", "cullCell", INT, ("C1",)),
    ("mesh", "fCell", REAL, ("C1",)), ("mesh", "fEdge", REAL, ("E1",)), ("mesh", "fVertex", REAL, ("V1",)),
    ("state", "layerThickness", REAL, ("L", "C1")),
    ("tracers", "index_temperature", DIM, ()), ("tracers", "index_salinity", DIM, ()),
    ("tracers", "index_tracer1", DIM, ()),
    ("tracers", "activeTracers", REAL, ("T", "L", "C1")),
    ("tracers", "debugTracers", REAL, (N_DEBUG, "L", "C1")),
    ("verticalMesh", "refZMid", REAL, ("L",)), ("verticalMesh", "restingThickness", REAL, ("L", "C1")),
)

#: Registry defaults (v8.4.2, mode_init/Registry*.xml) of the init configs the drivers read
BASE_CONFIG = {
    "config_density0": 1026.0, "config_vertical_grid": "uniform", "config_1dCVTgenerator_stretch1": 1.0770,
    "config_1dCVTgenerator_stretch2": 1.0275, "config_1dCVTgenerator_dzSeed": 1.2,
    "config_alter_ICs_for_pbcs": False, "config_pbc_alteration_type": "full_cell", "config_min_pbc_fraction": 0.10,
    "config_hmix_scaleWithMesh": False, "config_maxMeshDensity": -1.0,
    "config_baroclinic_channel_use_distances": False, "config_baroclinic_channel_surface_temperature": 13.1,
    "config_baroclinic_channel_bottom_temperature": 10.1,
    "config_baroclinic_channel_temperature_difference": 1.2,
    "config_baroclinic_channel_gradient_width_frac": 0.08, "config_baroclinic_channel_gradient_width_dist": 40e3,
    "config_baroclinic_channel_bottom_depth": 1000.0, "config_baroclinic_channel_salinity": 35.0,
    "config_baroclinic_channel_coriolis_parameter": -1.2e-4,
    "config_lock_exchange_bottom_depth": 20.0, "config_lock_exchange_cold_temperature": 5.0,
    "config_lock_exchange_warm_temperature": 30.0, "config_lock_exchange_direction": "y",
    "config_lock_exchange_salinity": 35.0, "config_lock_exchange_layer_type": "z-level",
    "config_lock_exchange_isopycnal_min_thickness": 0.01,
    "config_overflow_use_distances": False, "config_overflow_bottom_depth": 2000.0,
    "config_overflow_ridge_depth": 500.0, "config_overflow_plug_temperature": 10.0,
    "config_overflow_domain_temperature": 20.0, "config_overflow_salinity": 35.0,
    "config_overflow_plug_width_frac": 0.10, "config_overflow_slope_center_frac": 0.20,
    "config_overflow_slope_width_frac": 0.05, "config_overflow_plug_width_dist": 20e3,
    "config_overflow_slope_center_dist": 40e3, "config_overflow_slope_width_dist": 7e3,
    "config_overflow_layer_type": "z-level", "config_overflow_isopycnal_min_thickness": 0.01,
}

#: (name, seed, piece, (nx, ny) cells, nVertLevels, halo cells, debug tracers present, overrides)
CASES = (
    ("shared_partial_cell", 20263001, "shared", (8, 6), 12, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "partial_cell",
        "config_hmix_scaleWithMesh": True}),
    ("shared_full_cell_given_density", 20263002, "shared", (7, 6), 9, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "full_cell",
        "config_hmix_scaleWithMesh": True, "config_maxMeshDensity": 3.5, "mesh:on_a_sphere": True}),
    ("shared_unaltered_cvt", 20263003, "shared", (6, 5), 17, 0, False, {
        "config_1dCVTgenerator_stretch1": 1.05, "config_1dCVTgenerator_stretch2": 1.11,
        "config_1dCVTgenerator_dzSeed": 0.7, "config_min_pbc_fraction": 0.3}),
    ("shared_partial_cell_coarse", 20263004, "shared", (6, 6), 5, 0, False, {
        "config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "partial_cell",
        "config_min_pbc_fraction": 0.45}),
    ("baroclinic_channel", 20263101, "case", (10, 12), 20, 14, True, {
        "config_init_configuration": "baroclinic_channel"}),
    ("baroclinic_channel_distances_60layer", 20263102, "case", (6, 10), 60, 8, False, {
        "config_init_configuration": "baroclinic_channel", "config_vertical_grid": "60layerPHC",
        "config_baroclinic_channel_use_distances": True, "config_baroclinic_channel_gradient_width_dist": 12e3,
        "config_baroclinic_channel_bottom_depth": 1500.0, "config_baroclinic_channel_coriolis_parameter": 1.0e-4}),
    ("lock_exchange_y", 20263201, "case", (6, 12), 20, 10, True, {"config_init_configuration": "lock_exchange"}),
    ("lock_exchange_x_42layer", 20263202, "case", (12, 6), 42, 8, False, {
        "config_init_configuration": "lock_exchange", "config_lock_exchange_direction": "x",
        "config_vertical_grid": "42layerWOCE"}),
    ("lock_exchange_z_odd", 20263203, "case", (6, 7), 9, 6, True, {
        "config_init_configuration": "lock_exchange", "config_lock_exchange_direction": "z"}),
    ("lock_exchange_isopycnal", 20263204, "case", (6, 12), 2, 6, True, {
        "config_init_configuration": "lock_exchange", "config_lock_exchange_layer_type": "isopycnal",
        "config_lock_exchange_isopycnal_min_thickness": 0.05}),
    ("overflow_z_level", 20263301, "case", (4, 24), 30, 8, True, {"config_init_configuration": "overflow"}),
    ("overflow_sigma_distances", 20263302, "case", (4, 20), 12, 8, False, {
        "config_init_configuration": "overflow", "config_overflow_layer_type": "sigma",
        "config_overflow_use_distances": True, "config_overflow_plug_width_dist": 6e3,
        "config_overflow_slope_center_dist": 14e3, "config_overflow_slope_width_dist": 3e3}),
    ("overflow_isopycnal", 20263303, "case", (4, 20), 2, 6, True, {
        "config_init_configuration": "overflow", "config_overflow_layer_type": "isopycnal"}),
    ("overflow_z_level_100layer", 20263304, "case", (3, 16), 100, 4, False, {
        "config_init_configuration": "overflow", "config_vertical_grid": "100layerACMEv1",
        "config_overflow_ridge_depth": 3500.0, "config_overflow_bottom_depth": 5900.0}),
)


def fields_of(case: dict) -> tuple:
    return SHARED_FIELDS if case["config"]["oracle_init_piece"] == "shared" else CASE_FIELDS


def _uniform(rs: np.random.RandomState, low: float, high: float, size=None):
    """``rs.uniform``'s draw with the scaling done here: numpy's own
    ``low + (high - low) * u`` may be contracted to a fused multiply-add on one
    platform and not another, and the inputs' bytes are pinned."""
    u = rs.random_sample(size)
    return np.float64(low) + np.float64(high - low) * u


def _planar_mesh(nx: int, ny: int, rs: np.random.RandomState) -> dict:
    """A doubly indexed hexagonal layout's planar coordinates (x right, y up),
    slightly perturbed, with three edges a cell, two vertices a cell, and
    edge lengths drawn about the cell spacing."""
    dc = 10.0e3 * (1.0 + 0.2 * rs.random_sample())
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    x = dc * (i + 0.5 * (j % 2)) + 13.0e3
    y = dc * math.sqrt(3.0) / 2.0 * j - 4.0e3
    x = x.ravel() + _uniform(rs, -0.02, 0.02, nx * ny) * dc
    y = y.ravel() + _uniform(rs, -0.02, 0.02, nx * ny) * dc
    return {"dc": dc, "x": x, "y": y}


def make_case(name, seed, piece, cells, n_levels, halo, debug, overrides, precision="r4") -> dict:
    rs = np.random.RandomState(seed)
    real = PRECISIONS[precision]
    nl = n_levels
    grid = _planar_mesh(*cells, rs)
    nc = grid["x"].size
    ne, nv = 3 * nc, 2 * nc
    config = {**BASE_CONFIG, "oracle_init_piece": piece, "mesh:on_a_sphere": False,
              **{k: v for k, v in overrides.items()}}
    dims = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": nl, "nTracers": 2}
    case = {"name": name, "precision": precision, "dims": dims, "config": config, "dt": 0.0}
    order = rs.permutation(nc)  # the halo is a random share of the cells, not a band
    x = np.append(grid["x"][order], 0.0)
    y = np.append(grid["y"][order], 0.0)
    values: dict = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": nl, "nVertLevelsP1": nl + 1,
                    "nCellsSolve": nc - halo, "nEdgesSolve": ne - 3 * halo, "xCell": x, "yCell": y}
    if piece == "shared":
        ref = np.cumsum(_uniform(rs, 5.0, 60.0, nl))
        mlc = np.zeros(nc + 1, np.int32)
        mlc[:nc] = rs.randint(0, nl + 1, nc)
        mlc[:3] = (nl, 1, 0)
        bottom = np.zeros(nc + 1)
        for c in range(nc):
            k = mlc[c]
            top = ref[k - 2] if k >= 2 else 0.0
            bottom[c] = top + (ref[k - 1] - top) * _uniform(rs, 0.02, 1.0) if k >= 1 else _uniform(rs, 0.0, ref[0])
        bottom[nc] = 0.0
        # the shared extents: the markers cull cells within 0.8 of edgeMin of them
        edge_min = 0.5 * grid["dc"]
        config.update({"oracle_xMin": float(x[:nc].min()), "oracle_xMax": float(x[:nc].max()),
                       "oracle_yMin": float(y[:nc].min()), "oracle_yMax": float(y[:nc].max()),
                       "oracle_edgeMin": float(edge_min)})
        density = np.append(_uniform(rs, 0.2, 3.0, nc), 0.0)
        density[rs.randint(nc)] = 3.0
        cells_on_edge = np.zeros((ne + 1, 2), np.int32)
        cells_on_edge[:ne] = rs.randint(1, nc + 1, (ne, 2))
        cells_on_edge[:ne:7, 1] = nc + 1  # a boundary edge's missing cell
        values.update({
            "refBottomDepth": ref, "bottomDepth": bottom, "maxLevelCell": mlc,
            "cullCell": (rs.random_sample(nc + 1) < 0.1).astype(np.int32),
            "pbcBottomDepth": bottom.copy(), "pbcMaxLevelCell": mlc.copy(),
            "pbcErr": np.full(nc + 1, -7, np.int32), "zErr": np.full(nc + 1, -7, np.int32),
            "meshDensity": density, "cellsOnEdge": cells_on_edge,
            "ssh": _uniform(rs, -3.0, 3.0, nc + 1),
        })
    else:
        dc_edge = np.append(grid["dc"] * _uniform(rs, 0.9, 1.1, ne), 0.0)
        if halo:
            dc_edge[ne - 3 * halo:ne] *= 0.5  # shorter than any owned edge: a halo-inclusive minimum shows
        values.update({
            "dcEdge": dc_edge, "maxLevelCell": rs.randint(-3, nl + 3, nc + 1).astype(np.int32),
            "cullCell": (rs.random_sample(nc + 1) < 0.05).astype(np.int32),
            "index_temperature": 1, "index_salinity": 2, "index_tracer1": 1,
        })
        if not debug:
            values["debugTracers"] = None
    pools: dict[str, dict] = {}
    for pool, field, kind, fshape in fields_of(case):
        if kind in (DIM, DIMS) or field in values:
            value = values[field]
        elif kind == INT:
            value = rs.randint(-5, 50, _stream.shape(case, fshape)).astype(np.int32)
        else:
            value = _uniform(rs, -1.0e3, 1.0e3, _stream.shape(case, fshape))
        if kind == REAL and value is not None:
            value = np.asarray(value).astype(real)
        pools.setdefault(pool, {})[field] = value
    case["pools"] = pools
    return case


def cases(precision: str = "r4") -> list[dict]:
    return [make_case(*row, precision=precision) for row in CASES]


def input_bytes(case: dict) -> bytes:
    return _stream.input_bytes(fields_of(case), case)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    return _stream.read_outputs(fields_of(case), raw, case)


word_mismatches = _stream.word_mismatches


def load_fixture(precision: str) -> dict[str, dict[str, np.ndarray]]:
    return _tend.load_fixture(precision, FIXTURE_DIR)


def calls_double_trig(case: dict) -> bool:
    """Whether the case's port calls glibc's binary64 sin or cos (RKIND 8 only)."""
    from woof.hex.mpas_ocean import init_v842
    return case["precision"] == "r8" and case["config"].get("config_init_configuration") in init_v842.TRIG_CASES


def runs(case: dict) -> bool:
    """Whether this checkout runs the case word for word: a case whose RKIND 8
    port calls binary64 sin or cos needs the glibc opt-in (exact mode)."""
    from woof.hex.mpas_ice import rkind
    return not calls_double_trig(case) or rkind.trig64()


def run_gpu(case: dict, configs: dict | None = None) -> dict[str, np.ndarray]:
    """Run woof.hex.mpas_ocean.init_v842 on ``case`` as run_init.F90 drives the
    Fortran; every array by the allocation it was given to. A case that calls
    binary64 trig runs in exact mode (the glibc words) unless ``configs`` says
    otherwise."""
    import cupy as cp
    from woof.hex.mpas_ocean import init_v842

    fields = fields_of(case)
    dev = _stream.on_device(fields, case)
    given = {(pool, name): dev[pool][name] for pool, name, kind, _ in fields
             if kind in (REAL, INT) and dev[pool][name] is not None}
    config = dict(case["config"])
    if configs is None and calls_double_trig(case):
        config["config_physics_mode"] = "exact"
    config.update(configs or {})
    if config["oracle_init_piece"] == "shared":
        init_v842.oracle_shared(pools=dev, configs=config)
    else:
        init_v842.init_mode_run(pools=dev, configs=config)
    return {f"{pool}/{name}": cp.asnumpy(array) for (pool, name), array in given.items()}


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    """Word mismatches per case and field, over the cases this checkout runs."""
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
