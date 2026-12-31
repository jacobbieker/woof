"""Cases for the MPAS-Ocean forward mode with ``config_hmix_scaleWithMesh`` on.

The driver is the forward oracle's (``tools/mpas_ocean_oracle/run_forward.F90``,
:mod:`woof.verify.mpas_ocean_forward_oracle`): with the option on, the cold
start takes the maximum mesh density over ``meshDensity`` when
``config_maxMeshDensity`` is negative (``ocn_forward_mode_init``,
``mpas_ocn_forward_mode.F:296-308``) and sets ``meshScalingDel2``,
``meshScalingDel4`` and ``meshScaling`` (``ocn_init_routines_compute_mesh_scaling``,
``mpas_ocn_init_routines.F:670``) in place of the input's; each step's
momentum and tracer mixing then read them. The field table is the forward
oracle's with ``meshDensity``; the cases are the forward oracle's cold start
with the density drawn from its own seed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_forward_oracle as _fw
from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.measure_common import measure_report
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS  # noqa: F401  (make_fixture reads it)

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles"
               / "mpas_ocean_forward_mesh_scaling")
CASES_PER_PRECISION = True
REAL = _stream.REAL
FIELDS = _fw.FIELDS + (("mesh", "meshDensity", REAL, ("C1",)),)
_ON = {"config_hmix_scaleWithMesh": True}
#: (name, seed, (nq, nr), nVertLevels, steps, config_dt, config_btr_dt, config overrides)
CASES = (
    # the maximum density computed; del2 momentum and tracer mixing (the forward
    # stream carries no del4 scratch: meshScalingDel4 is set, the step does not read it)
    ("scaled_split_computed_density", 20261801, (7, 6), 8, 3, "00:02:00", "0000_00:00:50", {**_ON}),
    # a given maximum below the mesh's (scalings above one) on RK4
    ("scaled_rk4_given_density", 20261802, (6, 6), 7, 2, "00:02:00", "0000_00:00:40", {
        **_ON, "config_time_integrator": "RK4", "config_maxMeshDensity": 2.0}),
    # Leith's viscosity scaled, the unsplit integrator
    ("scaled_unsplit_leith", 20261803, (6, 5), 6, 2, "00:01:00", "0000_00:00:20", {
        **_ON, "config_time_integrator": "unsplit_explicit", "config_use_mom_del2": False,
        "config_use_Leith_del2": True}),
)


def make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision="r4") -> dict:
    """The forward oracle's cold start with a mesh density (from its own seed:
    the forward oracle's draws are unchanged) of 0.2 to 3, one cell at 3; the
    missing cell's density 0, as the init mode's cases have it."""
    case = _fw.make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision)
    nc = case["dims"]["nCells"]
    rs = np.random.RandomState(seed + 11)
    density = np.append(np.float64(0.2) + np.float64(2.8) * rs.random_sample(nc), 0.0)
    density[rs.randint(nc)] = 3.0
    real = _stream.real_dtype(case)
    case["pools"]["mesh"]["meshDensity"] = density.astype(real.newbyteorder("="))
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


def run_gpu(case: dict, n_steps: int | None = None) -> dict[str, np.ndarray]:
    """Run woof.hex.mpas_ocean.forward_v842 on ``case`` as run_forward.F90 drives
    the Fortran; every array by the allocation it was given to."""
    import cupy as cp
    from woof.hex.mpas_ocean import forward_v842 as fw

    dev = _stream.on_device(FIELDS, case)
    given = {(pool, name): dev[pool][name] for pool, name, kind, _ in FIELDS
             if kind in (REAL, _stream.INT) and dev[pool][name] is not None}
    config = _stream.run_configs(case)
    clock = fw.cold_start(pools=dev, configs=config)
    fw.advance(pools=dev, configs=config, clock=clock,
               n_steps=int(config["oracle_n_steps"]) if n_steps is None else n_steps)
    return {f"{pool}/{name}": cp.asnumpy(array) for (pool, name), array in given.items()}


def runs(case: dict) -> bool:
    return _fw.runs(case)


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
