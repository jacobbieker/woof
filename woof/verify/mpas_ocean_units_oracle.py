"""Cases and the stream layout for the MPAS-Ocean units oracle.

``tools/mpas_ocean_oracle/run_units.F90`` drives three MPAS-Model v8.4.2
units the forward oracles reach only through whole steps, one per case
(the config ``oracle_unit``), with gfortran -O0 -ffp-contract=off at RKIND 4
and 8:

- ``fraction_absorbed``: ``ocn_forcing_build_fraction_absorbed_array``
  (``mpas_ocn_forcing.F`` verbatim);
- ``time_average_coupled``: ``ocn_time_average_coupled_accumulate``
  ``oracle_n_accumulate`` times, after ``ocn_time_average_coupled_init`` when
  ``oracle_reset`` (``mpas_ocn_time_average_coupled.F`` verbatim), with the
  land-ice means in ``config_land_ice_flux_mode = 'coupled'``;
- ``freq_filtered_thickness``: ``ocn_tend_freq_filtered_thickness`` after
  ``ocn_tendency_init`` and ``ocn_high_freq_thickness_hmix_del2_init``
  (``mpas_ocn_tendency.F`` and ``mpas_ocn_high_freq_thickness_hmix_del2.F``
  verbatim).

The stream is :mod:`woof.verify.mpas_ocean_stream`'s; a field's time level 2
is ``NAME@2``. Every output field starts from noise, so a word a unit must
leave alone (halo cells, levels below ``maxLevelCell``, the other units'
fields) is checked too.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS
from woof.verify.measure_common import measure_report

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_units")
CASES_PER_PRECISION = True
REAL, INT, DIM, DIMS = _stream.REAL, _stream.INT, _stream.DIM, _stream.DIMS
FIELDS = (
    ("mesh", "nCells", DIM, ()), ("mesh", "nVertLevels", DIM, ()), ("mesh", "nCellsArray", DIMS, (4,)),
    ("mesh", "maxLevelCell", INT, ("C1",)), ("mesh", "maxLevelEdgeTop", INT, ("E1",)),
    ("mesh", "maxLevelEdgeBot", INT, ("E1",)), ("mesh", "nEdgesOnCell", INT, ("C1",)),
    ("mesh", "edgesOnCell", INT, ("ME", "C1")), ("mesh", "edgeSignOnCell", INT, ("ME", "C1")),
    ("mesh", "cellsOnEdge", INT, (2, "E1")), ("mesh", "edgeMask", INT, ("L", "E1")),
    ("mesh", "areaCell", REAL, ("C1",)), ("mesh", "dvEdge", REAL, ("E1",)), ("mesh", "dcEdge", REAL, ("E1",)),
    ("mesh", "meshScalingDel2", REAL, ("E1",)),
    ("state", "layerThickness", REAL, ("L", "C1")), ("state", "layerThickness@2", REAL, ("L", "C1")),
    ("state", "normalVelocity", REAL, ("L", "E1")), ("state", "normalVelocity@2", REAL, ("L", "E1")),
    ("state", "lowFreqDivergence", REAL, ("L", "C1")), ("state", "lowFreqDivergence@2", REAL, ("L", "C1")),
    ("state", "highFreqThickness", REAL, ("L", "C1")), ("state", "highFreqThickness@2", REAL, ("L", "C1")),
    ("state", "effectiveDensityInLandIce", REAL, ("C1",)), ("state", "effectiveDensityInLandIce@2", REAL, ("C1",)),
    ("diagnostics", "layerThicknessEdge", REAL, ("L", "E1")),
    ("diagnostics", "surfaceFluxAttenuationCoefficient", REAL, ("C1",)),
    ("diagnostics", "surfaceFluxAttenuationCoefficientRunoff", REAL, ("C1",)),
    ("diagnostics", "tracersSurfaceValue", REAL, ("T", "C1")), ("diagnostics", "surfaceVelocity", REAL, (2, "C1")),
    ("diagnostics", "gradSSHZonal", REAL, ("C1",)), ("diagnostics", "gradSSHMeridional", REAL, ("C1",)),
    ("diagnostics", "landIceBoundaryLayerTracers", REAL, (2, "C1")),
    ("diagnostics", "landIceTracerTransferVelocities", REAL, (2, "C1")),
    ("forcing", "nCells", DIM, ()), ("forcing", "nAccumulatedCoupled", DIM, ()),
    ("forcing", "index_avgTemperatureSurfaceValue", DIM, ()), ("forcing", "index_avgSSHGradientZonal", DIM, ()),
    ("forcing", "index_avgSSHGradientMeridional", DIM, ()),
    ("forcing", "avgTracersSurfaceValue", REAL, ("T", "C1")), ("forcing", "avgSurfaceVelocity", REAL, (2, "C1")),
    ("forcing", "avgSSHGradient", REAL, (2, "C1")),
    ("forcing", "avgLandIceBoundaryLayerTracers", REAL, (2, "C1")),
    ("forcing", "avgLandIceTracerTransferVelocities", REAL, (2, "C1")),
    ("forcing", "avgEffectiveDensityInLandIce", REAL, ("C1",)),
    ("forcing", "fractionAbsorbed", REAL, ("L", "C1")), ("forcing", "fractionAbsorbedRunoff", REAL, ("L", "C1")),
    ("tend", "lowFreqDivergence", REAL, ("L", "C1")), ("tend", "highFreqThickness", REAL, ("L", "C1")),
)
#: Registry.xml defaults (v8.4.2) of the configs the three units read
BASE_CONFIG = {
    "config_density0": 1026.0, "config_land_ice_flux_mode": "off",
    "config_use_ecosysTracers": False, "config_use_DMSTracers": False, "config_use_MacroMoleculesTracers": False,
    "config_thickness_filter_timescale": 5.0, "config_use_highFreqThick_restore": False,
    "config_highFreqThick_restore_time": 30.0, "config_use_highFreqThick_del2": False,
    "config_highFreqThick_del2": 100.0,
    "oracle_time_level": 1, "oracle_reset": False, "oracle_n_accumulate": 1,
}
#: (name, unit, seed, nCells, nVertLevels, nTracers, cells solved (nCellsArray(2)), overrides)
CASES = (
    ("fraction_absorbed", "fraction_absorbed", 20262101, 40, 12, 2, 40, {}),
    ("fraction_absorbed_halo_level2", "fraction_absorbed", 20262102, 46, 15, 2, 31, {"oracle_time_level": 2}),
    ("time_average_reset", "time_average_coupled", 20262103, 38, 8, 2, 38,
     {"oracle_reset": True, "oracle_n_accumulate": 3}),
    ("time_average_running_coupled", "time_average_coupled", 20262104, 42, 8, 3, 42,
     {"config_land_ice_flux_mode": "coupled", "oracle_n_accumulate": 2, "oracle_time_level": 2}),
    ("time_average_reset_coupled", "time_average_coupled", 20262105, 36, 6, 2, 36,
     {"config_land_ice_flux_mode": "coupled", "oracle_reset": True, "oracle_n_accumulate": 4}),
    ("freq_filtered_thickness", "freq_filtered_thickness", 20262106, 40, 12, 2, 40, {}),
    ("freq_filtered_thickness_restore_del2", "freq_filtered_thickness", 20262107, 44, 10, 2, 44, {
        "config_use_highFreqThick_restore": True, "config_highFreqThick_restore_time": 12.5,
        "config_use_highFreqThick_del2": True, "config_highFreqThick_del2": 250.0,
        "config_thickness_filter_timescale": 3.0, "oracle_time_level": 2}),
)


def make_case(name, unit, seed, n_cells, n_levels, n_tracers, solved, overrides, precision="r4") -> dict:
    rs = np.random.RandomState(seed)
    real = PRECISIONS[precision]
    nc, nl, nt = n_cells, n_levels, n_tracers
    ne, me = 3 * nc, 7
    config = dict(BASE_CONFIG, oracle_unit=unit, **overrides)

    def uniform(lo, hi, shp):
        return lo + (hi - lo) * rs.random_sample(shp)

    mlc = np.zeros(nc + 1, np.int32)
    mlc[:nc] = rs.randint(max(1, nl // 3), nl + 1, nc)
    mlc[:nc][rs.random_sample(nc) < 0.05] = 0
    mlet = np.zeros(ne + 1, np.int32)
    mlet[:ne] = rs.randint(0, nl + 1, ne)
    mlet[:ne][rs.random_sample(ne) < 0.08] = 0
    mleb = np.zeros(ne + 1, np.int32)
    mleb[:ne] = np.minimum(nl, mlet[:ne] + rs.randint(0, 4, ne))
    n_edges_on_cell = np.zeros(nc + 1, np.int32)
    n_edges_on_cell[:nc] = np.array([5, 6, 6, 6, 7], np.int32)[rs.randint(0, 5, nc)]
    edges_on_cell = np.full((nc + 1, me), ne + 9, np.int32)
    edge_sign = np.zeros((nc + 1, me), np.int32)
    for c in range(nc):
        k = n_edges_on_cell[c]
        edges_on_cell[c, :k] = rs.randint(1, ne + 1, k)
        edge_sign[c, :k] = 2 * rs.randint(0, 2, k) - 1
    cells_on_edge = np.full((ne + 1, 2), nc + 1, np.int32)
    cells_on_edge[:ne] = rs.randint(1, nc + 1, (ne, 2))
    edge_mask = np.zeros((ne + 1, nl), np.int32)
    for e in range(ne):
        edge_mask[e, :mlet[e]] = 1
    edge_mask[:ne][rs.random_sample((ne, nl)) < 0.03] = 0
    # attenuation lengths from 0.2 m (the -100 clamp binds within a layer) to 40 m, skewed short;
    # arithmetic only, so the inputs are the same bytes on every libm
    attenuation = 0.2 + 39.8 * uniform(0.0, 1.0, nc + 1) ** 2
    attenuation_runoff = 0.2 + 39.8 * uniform(0.0, 1.0, nc + 1) ** 2
    dims = {"nCells": nc, "nEdges": ne, "nVertLevels": nl, "nTracers": nt, "maxEdges": me}
    case = {"name": name, "precision": precision, "dims": dims, "config": config, "dt": 600.0}
    values = {
        "nCells": nc, "nVertLevels": nl, "nCellsArray": np.array([solved, solved, nc, nc], np.int32),
        "maxLevelCell": mlc, "maxLevelEdgeTop": mlet, "maxLevelEdgeBot": mleb, "nEdgesOnCell": n_edges_on_cell,
        "edgesOnCell": edges_on_cell, "edgeSignOnCell": edge_sign, "cellsOnEdge": cells_on_edge,
        "edgeMask": edge_mask, "areaCell": uniform(1.0e8, 8.0e8, nc + 1), "dvEdge": uniform(5.0e3, 2.0e4, ne + 1),
        "dcEdge": uniform(1.0e4, 3.0e4, ne + 1), "meshScalingDel2": uniform(0.5, 1.5, ne + 1),
        "layerThickness": uniform(1.0, 60.0, (nc + 1, nl)), "layerThickness@2": uniform(1.0, 60.0, (nc + 1, nl)),
        "normalVelocity": uniform(-1.2, 1.2, (ne + 1, nl)), "normalVelocity@2": uniform(-1.2, 1.2, (ne + 1, nl)),
        "lowFreqDivergence": uniform(-1.0e-5, 1.0e-5, (nc + 1, nl)),
        "lowFreqDivergence@2": uniform(-1.0e-5, 1.0e-5, (nc + 1, nl)),
        "highFreqThickness": uniform(-2.0, 2.0, (nc + 1, nl)), "highFreqThickness@2": uniform(-2.0, 2.0, (nc + 1, nl)),
        "effectiveDensityInLandIce": uniform(900.0, 1030.0, nc + 1),
        "effectiveDensityInLandIce@2": uniform(900.0, 1030.0, nc + 1),
        "layerThicknessEdge": uniform(1.0, 60.0, (ne + 1, nl)),
        "surfaceFluxAttenuationCoefficient": attenuation,
        "surfaceFluxAttenuationCoefficientRunoff": attenuation_runoff,
        "tracersSurfaceValue": uniform(-1.5, 30.0, (nc + 1, nt)), "surfaceVelocity": uniform(-0.8, 0.8, (nc + 1, 2)),
        "gradSSHZonal": uniform(-1.0e-5, 1.0e-5, nc + 1), "gradSSHMeridional": uniform(-1.0e-5, 1.0e-5, nc + 1),
        "landIceBoundaryLayerTracers": np.column_stack((uniform(-2.5, 1.0, nc + 1), uniform(30.0, 35.0, nc + 1))),
        "landIceTracerTransferVelocities": uniform(1.0e-6, 1.0e-4, (nc + 1, 2)),
        "nAccumulatedCoupled": int(rs.randint(1, 6)), "index_avgTemperatureSurfaceValue": 1,
        "index_avgSSHGradientZonal": 1, "index_avgSSHGradientMeridional": 2,
        "avgTracersSurfaceValue": uniform(0.0, 300.0, (nc + 1, nt)),
        "avgSurfaceVelocity": uniform(-0.3, 0.3, (nc + 1, 2)), "avgSSHGradient": uniform(-1.0e-5, 1.0e-5, (nc + 1, 2)),
        "avgLandIceBoundaryLayerTracers": uniform(-2.0, 35.0, (nc + 1, 2)),
        "avgLandIceTracerTransferVelocities": uniform(1.0e-6, 1.0e-4, (nc + 1, 2)),
        "avgEffectiveDensityInLandIce": uniform(900.0, 1030.0, nc + 1),
    }
    pools: dict[str, dict] = {}
    for pool, field, kind, fshape in FIELDS:
        if kind in (DIM, DIMS):
            value = values[field]
        elif field in values:
            value = values[field]
        else:
            value = uniform(-1.0, 1.0, _stream.shape(case, fshape))
        if kind == REAL and value is not None:
            value = np.asarray(value).astype(real)
        pools.setdefault(pool, {})[field] = value
    case["pools"] = pools
    return case


def cases(precision: str = "r4") -> list[dict]:
    return [make_case(*row, precision=precision) for row in CASES]


def input_bytes(case: dict) -> bytes:
    return _stream.input_bytes(FIELDS, case)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    return _stream.read_outputs(FIELDS, raw, case)


word_mismatches = _stream.word_mismatches


def load_fixture(precision: str) -> dict[str, dict[str, np.ndarray]]:
    return _tend.load_fixture(precision, FIXTURE_DIR)


def _level(name: str, time_level: int) -> str:
    return f"{name}@2" if time_level == 2 else name


def run_gpu(case: dict) -> dict[str, np.ndarray]:
    """Run the hex ports on ``case`` as run_units.F90 drives the Fortran:
    ``forcing_v842.fraction_absorbed``, ``split_step_v842.time_average_accumulate``
    (with ``land_ice_v842.coupled_means``) or ``freq_filtered_thickness_v842.tend``."""
    import cupy as cp

    dev = _stream.on_device(FIELDS, case)
    config, mesh, state = case["config"], dev["mesh"], dev["state"]
    level = int(config["oracle_time_level"])
    unit = config["oracle_unit"]
    if unit == "fraction_absorbed":
        from woof.hex.mpas_ocean import forcing_v842
        forcing_v842.fraction_absorbed(mesh=mesh, layer_thickness=state[_level("layerThickness", level)],
                                       diagnostics=dev["diagnostics"], forcing=dev["forcing"])
    elif unit == "time_average_coupled":
        from woof.hex.mpas_ocean import split_step_v842
        forcing = dev["forcing"]
        if config["oracle_reset"]:
            # ocn_time_average_coupled_init: the means zeroed over the forcing pool's cells, the count reset
            n = int(forcing["nCells"])
            names = ["avgTracersSurfaceValue", "avgSurfaceVelocity", "avgSSHGradient"]
            if config["config_land_ice_flux_mode"] == "coupled":
                names += ["avgLandIceBoundaryLayerTracers", "avgLandIceTracerTransferVelocities",
                          "avgEffectiveDensityInLandIce"]
            for name in names:
                forcing[name][:n] = 0
            forcing["nAccumulatedCoupled"] = 0
        for _ in range(int(config["oracle_n_accumulate"])):
            split_step_v842.time_average_accumulate(
                diagnostics=dev["diagnostics"], forcing=forcing,
                effective_density=state[_level("effectiveDensityInLandIce", level)], configs=config)
    elif unit == "freq_filtered_thickness":
        from woof.hex.mpas_ocean import freq_filtered_thickness_v842 as fft
        fft.tend(mesh=mesh, normal_velocity=state[_level("normalVelocity", level)],
                 layer_thickness=state[_level("layerThickness", level)],
                 low_freq_divergence=state[_level("lowFreqDivergence", level)],
                 high_freq_thickness=state[_level("highFreqThickness", level)],
                 layer_thickness_edge=dev["diagnostics"]["layerThicknessEdge"],
                 tend_low_freq_divergence=dev["tend"]["lowFreqDivergence"],
                 tend_high_freq_thickness=dev["tend"]["highFreqThickness"], configs=config)
    else:
        raise ValueError(f"unknown oracle_unit {unit!r}")
    return {f"{pool}/{name}": cp.asnumpy(dev[pool][name]) for pool, name, kind, _ in FIELDS
            if kind in (REAL, INT) and dev[pool][name] is not None}


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference)
