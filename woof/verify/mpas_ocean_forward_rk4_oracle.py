"""Cases for the MPAS-Ocean forward mode on the RK4 integrator.

The driver is the forward oracle's (``tools/mpas_ocean_oracle/run_forward.F90``,
:mod:`woof.verify.mpas_ocean_forward_oracle`) with ``config_time_integrator``
'RK4': ``ocn_timestep`` (cut verbatim) calls ``ocn_time_integrator_rk4``, the
whole ``mpas_ocn_time_integration_rk4.F`` compiled verbatim, every module it
reaches compiled verbatim with gfortran -O0 -ffp-contract=off at RKIND 4 and
8. The stream and field table are the forward oracle's; the cases are
:mod:`~woof.verify.mpas_ocean_forward_oracle`'s cold start with RK4's
options. ``mpas_pool_clone_pool`` (the provisional state) is the stubs'
(``tools/mpas_ocean_oracle/stubs.F90``).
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

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_forward_rk4")
CASES_PER_PRECISION = True
FIELDS = _fw.FIELDS
RK4 = {"config_time_integrator": "RK4"}
#: (name, seed, (nq, nr), nVertLevels, steps, config_dt, config_btr_dt, config overrides)
CASES = (
    ("rk4_three_steps", 20262101, (7, 6), 8, 3, "00:01:00", "0000_00:00:20", {**RK4}),
    ("rk4_jm_rich_bulk", 20262102, (8, 6), 10, 4, "00:01:30", "0000_00:00:30", {
        **RK4, "config_eos_type": "jm", "config_pressure_gradient_type": "Jacobian_from_TS",
        "config_use_rich_visc": True, "config_use_rich_diff": True,
        "config_use_activeTracers_surface_bulk_forcing": True, "config_use_bulk_thickness_flux": True,
        "config_sw_absorption_type": "jerlov", "config_compute_active_tracer_budgets": True,
        "config_use_tracer_del2": True, "config_tracer_del2": 50.0}),
    # one block of a decomposition: three owned columns, three halo layers
    ("rk4_nested_halos", 20262103, (12, 6), 8, 3, "00:01:00", "0000_00:00:30", {**RK4, "_owned": 3}),
    ("rk4_filter_btr_mode", 20262104, (6, 6), 7, 2, "00:01:00", "0000_00:00:40", {
        **RK4, "config_filter_btr_mode": True, "config_start_time": "2000-02-28_23:59:00",
        "diagnostics:simulationStartTime": "2000-01-01_00:00:00"}),
    ("rk4_prescribed", 20262105, (6, 5), 6, 2, "00:01:00", "0000_00:00:20", {
        **RK4, "config_prescribe_velocity": True, "config_prescribe_thickness": True,
        "config_use_const_visc": True, "config_use_const_diff": True}),
    ("rk4_active_tracers_off", 20262106, (6, 5), 6, 3, "00:01:00", "0000_00:00:20", {
        **RK4, "config_use_activeTracers": False}),
)


def make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision="r4") -> dict:
    return _fw.make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision)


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


run_gpu = _fw.run_gpu
runs = _fw.runs


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
