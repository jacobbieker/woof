"""Cases for the MPAS-Ocean forward mode with the frequency-filtered thickness, split-explicit.

The driver is the forward oracle's (``tools/mpas_ocean_oracle/run_forward.F90``,
:mod:`woof.verify.mpas_ocean_forward_oracle`) with
``config_use_freq_filtered_thickness`` (z-tilde) on and the ``thicknessFilter``
package active: ``ocn_time_integrator_split`` (cut verbatim) calls
``ocn_tend_freq_filtered_thickness`` (``mpas_ocn_tendency.F``) and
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

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_forward_ztilde")
CASES_PER_PRECISION = True
FIELDS = _fw.FIELDS
ZTILDE = {"config_use_freq_filtered_thickness": True, "package:thicknessFilterActive": True}
#: the filter's own options: a short filter timescale, the restoring and the del2 mixing on
FILTER_ALL = {"config_thickness_filter_timescale": 0.25, "config_use_highFreqThick_restore": True,
              "config_highFreqThick_restore_time": 2.0, "config_use_highFreqThick_del2": True,
              "config_highFreqThick_del2": 400.0}
#: (name, seed, (nq, nr), nVertLevels, steps, config_dt, config_btr_dt, config overrides)
CASES = (
    ("ztilde_split_three_steps", 20262201, (7, 6), 8, 3, "00:02:00", "0000_00:00:50", {**ZTILDE}),
    ("ztilde_split_restore_del2", 20262202, (8, 6), 10, 4, "00:03:00", "0000_00:01:00", {
        **ZTILDE, **FILTER_ALL, "config_eos_type": "jm", "config_use_rich_visc": True,
        "config_use_rich_diff": True, "config_use_min_max_thickness": True}),
    ("ztilde_unsplit_two_steps", 20262203, (6, 5), 6, 2, "00:01:00", "0000_00:00:20", {
        **ZTILDE, "config_time_integrator": "unsplit_explicit", "config_use_const_visc": True,
        "config_use_const_diff": True, "config_use_highFreqThick_restore": True}),
    # one block of a decomposition, three iterations (two half steps)
    ("ztilde_split_nested_halos", 20262204, (12, 6), 8, 3, "00:02:00", "0000_00:00:30", {
        **ZTILDE, **FILTER_ALL, "_owned": 3, "config_n_ts_iter": 3}),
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
