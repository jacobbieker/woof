"""Cases for the MPAS-Ocean forward mode with the frequency-filtered thickness on the RK4 integrator.

The driver is the forward oracle's (``tools/mpas_ocean_oracle/run_forward.F90``,
:mod:`woof.verify.mpas_ocean_forward_oracle`) with
``config_use_freq_filtered_thickness`` (z-tilde) on and the ``thicknessFilter``
package active and ``config_time_integrator = 'RK4'``:
``ocn_time_integrator_rk4`` (``mpas_ocn_time_integration_rk4.F``, verbatim)
calls ``ocn_tend_freq_filtered_thickness`` on the provisional state (``mpas_ocn_tendency.F``) and
``ocn_high_freq_thickness_hmix_del2_tend``, and the ALE thickness
(``mpas_ocn_thick_ale.F``) adds the new high-frequency thickness, every
module compiled verbatim with gfortran -O0 -ffp-contract=off at RKIND 4 and
8. The stream and field table are the forward oracle's (the package's fields
present); the cases are its cold start with a drawn ``highFreqThickness`` and
``lowFreqDivergence``.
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

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_forward_rk4_ztilde")
CASES_PER_PRECISION = True
FIELDS = _fw.FIELDS
RK4 = {"config_time_integrator": "RK4"}
ZTILDE = {"config_use_freq_filtered_thickness": True, "package:thicknessFilterActive": True}
#: the filter's own options: a short filter timescale, the restoring and the del2 mixing on
FILTER_ALL = {"config_thickness_filter_timescale": 0.25, "config_use_highFreqThick_restore": True,
              "config_highFreqThick_restore_time": 2.0, "config_use_highFreqThick_del2": True,
              "config_highFreqThick_del2": 400.0}
#: (name, seed, (nq, nr), nVertLevels, steps, config_dt, config_btr_dt, config overrides)
CASES = (
    ("rk4_ztilde_three_steps", 20262211, (7, 6), 8, 3, "00:01:00", "0000_00:00:20", {**RK4, **ZTILDE}),
    ("rk4_ztilde_restore_del2", 20262212, (8, 6), 10, 4, "00:01:30", "0000_00:00:30", {
        **RK4, **ZTILDE, **FILTER_ALL, "config_eos_type": "jm", "config_use_rich_visc": True,
        "config_use_rich_diff": True, "config_use_min_max_thickness": True}),
    # one block of a decomposition: three owned columns, three halo layers
    ("rk4_ztilde_nested_halos", 20262213, (12, 6), 8, 2, "00:01:00", "0000_00:00:30", {
        **RK4, **ZTILDE, **FILTER_ALL, "_owned": 3}),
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
