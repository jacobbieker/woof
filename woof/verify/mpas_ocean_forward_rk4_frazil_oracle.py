"""Cases for the MPAS-Ocean forward mode on the RK4 integrator with frazil ice formation on.

:mod:`woof.verify.mpas_ocean_forward_rk4_oracle`'s driver with the cold start and field table of
:mod:`woof.verify.mpas_ocean_forward_frazil_oracle` (the temperature redrawn about the freezing point, the frazil fields).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_forward_frazil_oracle as _base
from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.measure_common import measure_report
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS  # noqa: F401  (make_fixture reads it)

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_forward_rk4_frazil")
CASES_PER_PRECISION = True
FIELDS = _base.FIELDS
_ON = {**_base._ON, "config_time_integrator": "RK4"}
#: (name, seed, (nq, nr), nVertLevels, steps, config_dt, config_btr_dt, config overrides)
CASES = (
    ("rk4_frazil_three_steps", 20262401, (7, 6), 8, 3, "00:01:00", "0000_00:00:50", {**_ON}),
    ("rk4_frazil_land_ice_nested_halos", 20262402, (12, 6), 8, 3, "00:01:00", "0000_00:00:30", {
        **_ON, "_owned": 3, "config_land_ice_flux_mode": "pressure_only",
        "config_land_ice_cavity_freezing_temperature_reference_pressure": 1.0e5}),
)


def make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision="r4") -> dict:
    return _base.make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision)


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


run_gpu = _base.run_gpu
runs = _base.runs


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
