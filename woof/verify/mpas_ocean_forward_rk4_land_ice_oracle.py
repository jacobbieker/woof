"""Cases for the MPAS-Ocean forward mode on the RK4 integrator with the land-ice fluxes on.

:mod:`woof.verify.mpas_ocean_forward_rk4_oracle`'s driver with the cold start and field table of
:mod:`woof.verify.mpas_ocean_forward_land_ice_oracle` (a third of the cells under land ice).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_forward_land_ice_oracle as _base
from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.measure_common import measure_report
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS  # noqa: F401  (make_fixture reads it)

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_forward_rk4_land_ice")
CASES_PER_PRECISION = True
FIELDS = _base.FIELDS
_ON = {**_base._ON, "config_time_integrator": "RK4"}
#: (name, seed, (nq, nr), nVertLevels, steps, config_dt, config_btr_dt, config overrides)
CASES = (
    ("rk4_standalone_jenkins_three_steps", 20262501, (7, 6), 8, 3, "00:01:00", "0000_00:00:50", {
        **_ON, "config_land_ice_flux_boundaryLayerNeighborWeight": 0.3}),
    ("rk4_standalone_isomip_nested_halos", 20262502, (12, 6), 8, 3, "00:01:00", "0000_00:00:30", {
        **_ON, "_owned": 3, "config_land_ice_flux_formulation": "ISOMIP",
        "config_land_ice_flux_boundaryLayerThickness": 30.0}),
    ("rk4_coupled_jenkins_two_steps", 20262503, (6, 5), 6, 2, "00:01:30", "0000_00:01:00", {
        **_ON, "config_land_ice_flux_mode": "coupled", "config_land_ice_flux_boundaryLayerNeighborWeight": 1.0,
        "config_land_ice_flux_attenuation_coefficient": 25.0}),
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
present = _base.present


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
