"""Cases and the stream layout for MPAS-Seaice's conservation-check analysis member.

The reference is ``tools/mpas_seaice_oracle/run_conservation_check.F90``:
``mpas_seaice_conservation_check.F`` compiled verbatim, its precompute and
compute called around each step as ``seaice_core_run`` calls them, over a
run of steps whose pools each come in as a stream
(:mod:`woof.verify.mpas_ocean_stream`). After each step the driver writes 31
words: ``performConservationPrecompute``, the 12 accumulators and the 18
results (:data:`WORDS`). The port
(:class:`woof.hex.mpas_seaice.conservation_check_v842.ConservationCheck`) is
held to them word for word with ``summation="serial"``.

The cases cover:

- the surface temperature computed (the absorbed shortwave, sensible heat and
  longwave terms, longwaveDown by the initial ice area) and not (surface heat
  less latent heat);
- the frazil rows (``config_update_ocean_fluxes`` with the mushy
  thermodynamics) and their absence (BL99; mushy without the ocean fluxes);
- the topographic ponds' mass terms;
- the log file on (the precompute again after each ringing step, so each
  output period starts from its own totals) and off (one precompute; the
  accumulators run on across rings);
- a negative freezing potential (``max(0, .)``), halo cells beyond
  ``nCellsSolve`` (not read), one category with one ice and one snow layer.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_stream as _stream

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_seaice_conservation"
REAL, DIM = _stream.REAL, _stream.DIM
PRECISION = "r8"
_CELL = ("C1",)
_CAT = (1, "NCAT", "C1")
FIELDS = (
    ("mesh", "nCellsSolve", DIM, ()), ("mesh", "nCategories", DIM, ()), ("mesh", "nIceLayers", DIM, ()),
    ("mesh", "nSnowLayers", DIM, ()), ("mesh", "areaCell", REAL, _CELL),
    ("tracers", "iceEnthalpy", REAL, ("NIL", "NCAT", "C1")), ("tracers", "snowEnthalpy", REAL, ("NSL", "NCAT", "C1")),
    ("tracers", "iceVolumeCategory", REAL, _CAT), ("tracers", "snowVolumeCategory", REAL, _CAT),
    ("tracers", "iceAreaCategory", REAL, _CAT), ("tracers", "levelIceArea", REAL, _CAT),
    ("tracers", "levelIceVolume", REAL, _CAT),
    ("tracers_aggregate", "iceAreaCell", REAL, _CELL), ("tracers_aggregate", "iceVolumeCell", REAL, _CELL),
    ("tracers_aggregate", "snowVolumeCell", REAL, _CELL),
    ("icestate", "iceAreaCellInitial", REAL, _CELL),
    ("shortwave", "absorbedShortwaveFlux", REAL, _CELL),
    *(("ocean_fluxes", name, REAL, _CELL) for name in (
        "oceanShortwaveFlux", "oceanHeatFluxArea", "oceanFreshWaterFluxArea", "oceanSaltFluxArea")),
    *(("atmos_fluxes", name, REAL, _CELL) for name in (
        "sensibleHeatFlux", "longwaveUp", "surfaceHeatFlux", "latentHeatFlux", "evaporativeWaterFlux")),
    *(("atmos_coupling", name, REAL, _CELL) for name in ("longwaveDown", "snowfallRate", "rainfallRate")),
    ("diagnostics", "freezingMeltingPotentialInitial", REAL, _CELL),
    ("melt_growth_rates", "frazilFormation", REAL, _CELL),
)
#: the driver's 31 words after each step
WORDS = ("performConservationPrecompute",
         "accumulatedSurfaceHeatFlux", "accumulatedOceanHeatFlux", "accumulatedFreezingPotential",
         "accumulatedSnowfallHeat", "accumulatedLatentHeat", "accumulatedRainfallRate", "accumulatedSnowfallRate",
         "accumulatedEvaporation", "accumulatedFreshWater", "accumulatedFrazilWater", "accumulatedOceanSaltFlux",
         "accumulatedFrazilSaltFlux",
         "initialEnergy", "finalEnergy", "energyChange", "netEnergyFlux", "absoluteEnergyError",
         "relativeEnergyError", "initialMass", "finalMass", "massChange", "netMassFlux", "absoluteMassError",
         "relativeMassError", "initialSalt", "finalSalt", "saltChange", "netSaltFlux", "absoluteSaltError",
         "relativeSaltError")
_BASE = {"config_calc_surface_temperature": True, "config_update_ocean_fluxes": True,
         "config_thermodynamics_type": "BL99", "config_use_topo_meltponds": False,
         "config_AM_conservationCheck_write_to_logfile": True}
#: (name, seed, nCells, nCellsSolve, nCategories, nIceLayers, nSnowLayers, config_dt, rings, overrides)
CASES = (
    ("bl99_surface_temperature", 20261601, 40, 33, 5, 7, 5, 1800.0, "001", {}),
    ("mushy_frazil_topo_two_periods", 20261602, 36, 36, 5, 7, 5, 3600.0, "0101",
     {"config_calc_surface_temperature": False, "config_thermodynamics_type": "mushy",
      "config_use_topo_meltponds": True}),
    ("no_logfile_runs_on", 20261603, 30, 24, 3, 4, 2, 600.0, "011",
     {"config_AM_conservationCheck_write_to_logfile": False, "config_thermodynamics_type": "mushy"}),
    ("one_category_mushy_no_ocean_fluxes", 20261604, 20, 20, 1, 1, 1, 900.0, "11",
     {"config_thermodynamics_type": "mushy", "config_update_ocean_fluxes": False}),
)


def _step_case(name, seed, n_cells, solved, ncat, nil, nsl, dt, config, step: int) -> dict:
    rs = np.random.RandomState(seed * 16 + step)
    nc = n_cells

    def uniform(lo, hi, shp):
        return lo + (hi - lo) * rs.random_sample(shp)

    dims = {"nCells": nc, "nEdges": 0, "nVertLevels": 1, "nCategories": ncat, "nIceLayers": nil,
            "nSnowLayers": nsl}
    area_cat = uniform(0.0, 1.0 / ncat, (nc + 1, ncat, 1))
    area_cat[rs.random_sample(nc + 1) < 0.2] = 0.0  # open water
    vol_cat = area_cat * uniform(0.2, 3.0, (nc + 1, ncat, 1))
    snow_cat = area_cat * uniform(0.0, 0.4, (nc + 1, ncat, 1))
    values = {
        "nCellsSolve": solved, "nCategories": ncat, "nIceLayers": nil, "nSnowLayers": nsl,
        "areaCell": uniform(1.0e9, 4.0e10, nc + 1),
        "iceEnthalpy": uniform(-3.4e8, -2.6e8, (nc + 1, ncat, nil)),
        "snowEnthalpy": uniform(-1.2e8, -1.0e8, (nc + 1, ncat, nsl)),
        "iceVolumeCategory": vol_cat, "snowVolumeCategory": snow_cat, "iceAreaCategory": area_cat,
        "levelIceArea": uniform(0.0, 1.0, (nc + 1, ncat, 1)), "levelIceVolume": uniform(0.0, 1.0, (nc + 1, ncat, 1)),
        "iceAreaCell": area_cat.sum(axis=(1, 2)), "iceVolumeCell": vol_cat.sum(axis=(1, 2)),
        "snowVolumeCell": snow_cat.sum(axis=(1, 2)),
        "iceAreaCellInitial": np.clip(area_cat.sum(axis=(1, 2)) + uniform(-0.05, 0.05, nc + 1), 0.0, 1.0),
        "absorbedShortwaveFlux": uniform(0.0, 250.0, nc + 1), "oceanShortwaveFlux": uniform(0.0, 30.0, nc + 1),
        "oceanHeatFluxArea": uniform(-40.0, 5.0, nc + 1),
        "oceanFreshWaterFluxArea": uniform(-2.0e-5, 2.0e-5, nc + 1),
        "oceanSaltFluxArea": uniform(-1.0e-6, 1.0e-6, nc + 1),
        "sensibleHeatFlux": uniform(-40.0, 40.0, nc + 1), "longwaveUp": uniform(-320.0, -200.0, nc + 1),
        "surfaceHeatFlux": uniform(-100.0, 100.0, nc + 1), "latentHeatFlux": uniform(-40.0, 5.0, nc + 1),
        "evaporativeWaterFlux": uniform(-1.0e-5, 1.0e-6, nc + 1), "longwaveDown": uniform(150.0, 320.0, nc + 1),
        "snowfallRate": uniform(0.0, 5.0e-5, nc + 1), "rainfallRate": uniform(0.0, 5.0e-5, nc + 1),
        "freezingMeltingPotentialInitial": uniform(-200.0, 200.0, nc + 1),
        "frazilFormation": uniform(0.0, 1.0e-3, nc + 1),
    }
    pools: dict[str, dict] = {}
    for pool, field, kind, _ in FIELDS:
        value = values[field]
        pools.setdefault(pool, {})[field] = value if kind == DIM else np.asarray(value, np.float64)
    return {"name": f"{name}/{step}", "precision": PRECISION, "dims": dims, "config": dict(config, config_dt=dt),
            "dt": dt, "pools": pools}


def make_case(name, seed, n_cells, solved, ncat, nil, nsl, dt, rings, overrides) -> dict:
    config = dict(_BASE, **overrides)
    steps = [_step_case(name, seed, n_cells, solved, ncat, nil, nsl, dt, config, k) for k in range(len(rings))]
    return {"name": name, "rings": rings, "config": dict(config, config_dt=dt), "steps": steps}


def cases() -> list[dict]:
    return [make_case(*row) for row in CASES]


def input_bytes(step: dict) -> bytes:
    return _stream.input_bytes(FIELDS, step)


def input_digest(case: dict) -> str:
    h = hashlib.sha256(case["rings"].encode())
    for step in case["steps"]:
        h.update(input_bytes(step))
    return h.hexdigest()


def read_outputs(raw: bytes, case: dict) -> np.ndarray:
    """The driver's words: (steps, 31) float64."""
    words = np.frombuffer(raw, "<f8")
    if words.size != len(case["rings"]) * len(WORDS):
        raise ValueError(f"oracle output: {words.size} words for {len(case['rings'])} steps")
    return words.reshape(len(case["rings"]), len(WORDS)).astype(np.float64)


def load_fixture() -> dict[str, np.ndarray]:
    with np.load(FIXTURE_DIR / "oracle-r8.npz") as data:
        return {key: data[key] for key in data.files}


def run_gpu(case: dict, summation: str = "serial") -> np.ndarray:
    """The port over the case's steps as run_conservation_check.F90 drives the Fortran: (steps, 31)."""
    from woof.hex.mpas_seaice.conservation_check_v842 import ConservationCheck

    check = ConservationCheck(case["config"], summation=summation)
    out = []
    for ring, step in zip(case["rings"], case["steps"]):
        pools = _stream.on_device(FIELDS, step)
        check.precompute(pools, step["config"])
        check.compute(pools, step["config"], ringing=ring == "1")
        out.append([float(check.values[name]) for name in WORDS])
    return np.asarray(out, dtype=np.float64)


def word_mismatches(a: np.ndarray, b: np.ndarray) -> int:
    return _stream.word_mismatches(a, b)
