"""Cases and the stream layout for the oracle of E3SM MALI's ice-shelf melt.

``tools/mali_oracle/build_e3sm.sh`` compiles ``mpas_li_iceshelf_melt.F`` verbatim with gfortran -O0
-ffp-contract=off at RKIND 4 and 8, and ``run_e3sm_melt.F90`` makes one ``li_basal_melt_floating_ice`` call.
This module builds the cases, writes that driver's input stream, reads its output and runs the port on the
same words, from the masks the oracle started from.

The ice is a grounded dome with a fringing shelf on :func:`woof.verify.mali_hexmesh.torus`, open ocean
beyond, a floating hole inside the dome (a subglacial lake, which must not melt) and thin floating ice.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from woof.verify import mali_hexmesh
from woof.verify.measure_common import load_by_case, measure_report, word_mismatches

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mali_melt_e3sm"
PRECISIONS = {"r4": np.float32, "r8": np.float64}
MESH_INTS = ("nEdgesOnCell", "cellsOnCell", "cellsOnVertex", "cellsOnEdge", "edgesOnCell")
CELL_REALS = ("xCell", "areaCell", "thickness", "bedTopography", "lowerSurface", "deltaT", "offset")
OCEAN = ("zOcean", "TF3d", "S3d")
INT_OUTPUTS = ("cellMask", "connectedOceanMask")
REAL_OUTPUTS = ("floatingBasalMassBal", "TFdraft", "Sdraft")
OPTIONS = {"temperature_profile": 1, "ismip6": 2, "ismip7": 3}
#: run_e3sm_melt.F90's real options, in its order
SCALARS = {
    "config_ice_density": 910.0, "config_ocean_density": 1028.0, "config_sea_level": 0.0,
    "config_dynamic_thickness": 10.0, "config_thermal_thickness": 1.0, "config_invalid_value_TF": 1.0e36,
    "config_temperature_profile_melt_scale_factor": 6.0, "config_temperature_profile_sill_elevation": -700.0,
    "config_temperature_profile_plume_thickness": 30.0, "config_temperature_profile_draft_slope": 1.0e-2,
    "config_temperature_profile_thermocline_upper_depth": -200.0,
    "config_temperature_profile_thermocline_upper_temp": -1.0,
    "config_temperature_profile_thermocline_lower_depth": -600.0,
    "config_temperature_profile_thermocline_lower_temp": 1.2,
    "config_temperature_profile_variability_amplitude": 0.0,
    "config_temperature_profile_variability_period": 1.0, "config_temperature_profile_variability_phase": 0.0,
    "config_temperature_profile_GL_depth_fraction": 0.25, "config_ismip7_melt_sin_slope": 0.0051117,
    "config_ismip7_melt_salinity": 34.5, "config_ismip7_melt_coriolis": 1.4e-4, "config_bmlt_float_flux": 0.0,
    "config_bmlt_float_xlimit": 0.0, "config_basal_mass_bal_seroussi_amplitude": 0.0,
    "config_basal_mass_bal_seroussi_period": 1.0, "config_basal_mass_bal_seroussi_phase": 0.0,
}
_TP = "config_temperature_profile_"
#: (name, seed, stretch, option, salinity source, overrides of SCALARS)
CASES = (
    ("profile", 20261291, 0.0, "temperature_profile", "constant", {}),
    ("profile_shallow_sill", 20261292, 1.2, "temperature_profile", "constant",
     {_TP + "sill_elevation": -350.0, _TP + "GL_depth_fraction": 0.6, "config_sea_level": 12.5}),
    ("profile_variability", 20261293, 1.2, "temperature_profile", "constant",
     {_TP + "variability_amplitude": 80.0, _TP + "variability_period": 7.3, _TP + "variability_phase": 0.2}),
    ("ismip6", 20261294, 0.0, "ismip6", "constant", {}),
    ("ismip6_varres", 20261295, 1.2, "ismip6", "constant", {"config_ice_density": 918.0}),
    ("ismip7_constant", 20261296, 0.0, "ismip7", "constant", {}),
    ("ismip7_data", 20261297, 1.2, "ismip7", "data", {"config_ismip7_melt_coriolis": 1.3e-4}),
    # layers that end above the deeper drafts, and a bed close under the shelf
    ("ismip6_shallow_layers", 20261298, 1.2, "ismip6", "constant", {"layer_step": 22.0}),
    ("ismip7_near_bed", 20261299, 1.2, "ismip7", "data", {"bed_gap": 30.0}),
)
MESH_N, MESH_DC, LAYERS = 20, 4000.0, 9


@lru_cache(maxsize=None)
def mesh_of(stretch: float) -> dict:
    return mali_hexmesh.torus(MESH_N, MESH_DC, stretch)


def make_case(name: str, seed: int, stretch: float, option: str, salinity: str, changes: dict,
              precision: str = "r4") -> dict:
    rs, real = np.random.RandomState(seed), PRECISIONS[precision]
    m = mesh_of(stretch)
    nc = m["nCells"]

    def uniform(lo, hi, shape):
        return lo + (hi - lo) * rs.random_sample(shape)

    scalars = dict(SCALARS, **changes)
    layer_step, bed_gap = scalars.pop("layer_step", 75.0), scalars.pop("bed_gap", 0.0)
    x0, y0 = mali_hexmesh.centre(m)
    r = np.asarray(mali_hexmesh.distance(m, m["xCell"], m["yCell"], x0, y0)) / (0.45 * MESH_N * MESH_DC)
    bed = -250.0 - 900.0 * r * r + uniform(-60.0, 60.0, nc)
    # grounded inside, a shelf that thins outwards, thin floating ice at its front, then open ocean
    ice = np.where(r < 0.5, 1900.0 * (1.0 - r * r), np.where(r < 0.95, (620.0 - 560.0 * r) * uniform(0.8, 1.2, nc), 0.0))
    ice = np.where((r >= 0.9) & (r < 0.98), uniform(2.0, 30.0, nc), ice)
    lake = r < 0.12
    ice, bed = np.where(lake, 500.0, ice), np.where(lake, -900.0, bed)
    if bed_gap:
        # float the ring of the shelf with the bed at most bed_gap below its draft
        draft = scalars["config_sea_level"] - scalars["config_ice_density"] / scalars["config_ocean_density"] * ice
        bed = np.where((r >= 0.5) & (r < 0.9), draft - uniform(1.0, bed_gap, nc), bed)
    ice, bed, sea = real(ice), real(bed), real(scalars["config_sea_level"])
    ratio = real(scalars["config_ice_density"]) / real(scalars["config_ocean_density"])
    lower = np.where(ice > 0, np.maximum(bed, sea - ratio * ice), np.maximum(bed, sea)).astype(real)
    z_ocean = -(40.0 + layer_step * np.arange(LAYERS))
    forcing = 1.4 + 0.0025 * -z_ocean[None, :] + uniform(-1.8, 1.2, (nc, LAYERS))
    salt = 33.8 + 0.0012 * -z_ocean[None, :] + uniform(-0.3, 0.3, (nc, LAYERS))
    case = {"name": name, "precision": precision, "nCells": nc, "nEdges": m["nEdges"], "nVertices": m["nVertices"],
            "maxEdges": m["maxEdges"], "nLayers": LAYERS, "option": option, "salinity": salinity,
            "scalars": {k: real(v) for k, v in scalars.items()}, "daysSinceStart": real(1234.5),
            "gamma0": real(14477.0), "K": real(8.5e-5), "xCell": m["xCell"], "areaCell": m["areaCell"],
            "thickness": ice, "bedTopography": bed, "lowerSurface": lower, "deltaT": uniform(-0.8, 0.8, nc),
            "offset": uniform(-1.0e-6, 1.0e-6, nc), "zOcean": z_ocean, "TF3d": forcing, "S3d": salt,
            "basin": np.floor(uniform(0.0, 5.0, nc)), **{k: m[k] for k in MESH_INTS}}
    for key in MESH_INTS + ("basin",):
        case[key] = np.ascontiguousarray(case[key], np.int32)
    for key in CELL_REALS + OCEAN:
        case[key] = np.ascontiguousarray(case[key], real)
    return case


def cases(precision: str = "r4") -> list[dict]:
    return [make_case(*row, precision=precision) for row in CASES]


def _real(case: dict) -> np.dtype:
    return np.dtype(PRECISIONS[case["precision"]]).newbyteorder("<")


def input_bytes(case: dict) -> bytes:
    head = np.array([case["nCells"], case["nEdges"], case["nVertices"], case["maxEdges"], case["nLayers"],
                     OPTIONS[case["option"]], int(case["salinity"] == "data")], "<i4")
    scalars = np.array([*(case["scalars"][k] for k in SCALARS), case["daysSinceStart"], case["gamma0"], case["K"]],
                       _real(case))
    parts = [head.tobytes(), scalars.tobytes()]
    parts += [case[k].astype("<i4").tobytes() for k in MESH_INTS + ("basin",)]
    parts += [case[k].astype(_real(case)).tobytes() for k in CELL_REALS + OCEAN]
    return b"".join(parts)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    nc = case["nCells"]
    out, off = {}, 0
    for name, dtype, n in [("errors", np.dtype("<i4"), 3)] + [(k, np.dtype("<i4"), nc) for k in INT_OUTPUTS] \
            + [(k, _real(case), nc) for k in REAL_OUTPUTS]:
        out[name] = np.frombuffer(raw, dtype, n, off).astype(dtype.newbyteorder("="))
        off += dtype.itemsize * n
    if off != len(raw):
        raise ValueError(f"oracle output: {len(raw) - off} trailing bytes")
    return out


def load_fixture(precision: str = "r4") -> dict[str, dict[str, np.ndarray]]:
    return load_by_case(FIXTURE_DIR / f"oracle-{precision}.npz")


def config_of(case: dict) -> dict:
    return {**{k: float(v) for k, v in case["scalars"].items()}, "config_basal_mass_bal_float": case["option"],
            "config_ismip7_melt_salinity_source": case["salinity"], "config_velocity_solver": "sia"}


def runs(case: dict) -> bool:
    """Whether the port runs ``case`` here: a varying thermocline at RKIND 8 needs glibc's binary64 sin."""
    from woof.hex.mpas_ice import rkind
    return (case["precision"] == "r4" or bool(rkind.trig64())
            or case["scalars"][_TP + "variability_amplitude"] == 0.0)


def run_gpu(case: dict) -> dict[str, np.ndarray]:
    import cupy as cp
    from woof.hex.mpas_ice import iceshelf_melt_e3sm as melt

    nc = case["nCells"]
    real = PRECISIONS[case["precision"]]
    names = {"deltaT": "ismip6shelfMelt_deltaT", "offset": "ismip6shelfMelt_offset", "basin": "ismip6shelfMelt_basin",
             "zOcean": "ismip6shelfMelt_zOcean", "TF3d": "ismip6shelfMelt_3dThermalForcing",
             "S3d": "ismip7shelfMelt_3dSalinity"}
    mesh = {k: cp.asarray(case[k]) for k in MESH_INTS + ("xCell", "areaCell")}
    mesh["nCellsSolve"] = nc
    geometry = {names.get(k, k): cp.asarray(case[k]) for k in CELL_REALS[2:] + OCEAN + ("basin",)}
    geometry.update(
        cellMask=cp.asarray(load_fixture(case["precision"])[case["name"]]["cellMask"]),
        vertexMask=cp.zeros(case["nVertices"], cp.int32), edgeMask=cp.zeros(case["nEdges"], cp.int32),
        connectedOceanMask=cp.zeros(nc, cp.int32), floatingBasalMassBal=cp.full(nc, 7.0, real),
        ismip6shelfMelt_TFdraft=cp.zeros(nc, real), ismip7shelfMelt_Sdraft=cp.zeros(nc, real),
        ismip6shelfMelt_gamma0=cp.asarray(np.array([case["gamma0"]], real)),
        ismip7shelfMelt_K=cp.asarray(np.array([case["K"]], real)))
    melt.melt(mesh=mesh, geometry=geometry, config=config_of(case), days_since_start=float(case["daysSinceStart"]))
    return {"connectedOceanMask": cp.asnumpy(geometry["connectedOceanMask"]),
            "floatingBasalMassBal": cp.asnumpy(geometry["floatingBasalMassBal"]),
            "TFdraft": cp.asnumpy(geometry["ismip6shelfMelt_TFdraft"]),
            "Sdraft": cp.asnumpy(geometry["ismip7shelfMelt_Sdraft"])}


def measure(reference: dict | None = None, precision: str = "r4") -> dict[str, dict[str, int]]:
    """Per case and field, the GPU words at ``precision`` that differ from the oracle's."""
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs, over="got")
