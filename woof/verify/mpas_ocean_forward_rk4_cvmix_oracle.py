"""Cases for the MPAS-Ocean forward mode on the RK4 integrator with CVMix and KPP on (RKIND 8).

:mod:`woof.verify.mpas_ocean_forward_rk4_oracle`'s driver linked with CVMix
v0.84-beta and ``mpas_ocn_vmix_cvmix.F`` verbatim (``run_forward_cvmix_r8``;
build.sh), on :mod:`~woof.verify.mpas_ocean_forward_cvmix_oracle`'s meshes and
field table. The substeps' ``ocn_diagnostic_solve`` hands KPP's surface-layer
values the old state's tracers and the equation of state the provisional
ones; the tracer tendency's KPP input fields read the provisional tracers.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_forward_cvmix_oracle as _cv
from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.measure_common import measure_report

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_forward_rk4_cvmix")
#: RKIND 8 only: CVMix does not compile at RKIND 4
PRECISIONS = ("r8",)
CASES_PER_PRECISION = True
FIELDS = _cv.FIELDS
_KPP = {**_cv.KPP, "config_time_integrator": "RK4"}
#: (name, seed, (nq, nr), nVertLevels, steps, config_dt, config_btr_dt, config overrides)
CASES = (
    ("rk4_kpp_uniform", 20262301, (7, 6), 12, 3, "00:01:00", "0000_00:00:50", {**_KPP, "_resolution": "uniform"}),
    ("rk4_kpp_variable_jm_bulk", 20262302, (8, 6), 14, 3, "00:01:30", "0000_00:01:00", {
        **_KPP, "config_eos_type": "jm", "config_pressure_gradient_type": "Jacobian_from_TS",
        "config_use_activeTracers_surface_bulk_forcing": True, "config_use_bulk_thickness_flux": True,
        "config_sw_absorption_type": "jerlov", "_resolution": "variable"}),
    ("rk4_kpp_nested_halos_implicit", 20262303, (12, 6), 12, 3, "00:01:00", "0000_00:00:30", {
        **_KPP, "config_cvmix_kpp_nonlocal_with_implicit_mix": True, "_owned": 3, "_resolution": "variable"}),
)


def make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision="r8") -> dict:
    return _cv.make_case(name, seed, torus, n_levels, steps, dt, btr_dt, overrides, precision)


def cases(precision: str = "r8") -> list[dict]:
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


run_gpu = _cv.run_gpu
runs = _cv.runs


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
