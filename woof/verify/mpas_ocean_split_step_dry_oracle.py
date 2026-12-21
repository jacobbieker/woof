"""Cases for one MPAS-Ocean split-explicit step with dry columns and dry edges.

The driver is the split step oracle's (``tools/mpas_ocean_oracle/run_split_step.F90``,
:mod:`woof.verify.mpas_ocean_split_step_oracle`). An eighth of the edges have both
cells outside the mesh (``cellsOnEdge`` = ``nCells + 1`` twice, ``maxLevelEdgeTop`` and
``maxLevelEdgeBot`` 0), so the edge's level extent is empty and its column sums and
divisions are the empty ones, as v8.4.2 does them (it has no guard). The first cases
tried had dry columns (``maxLevelCell`` 0); the Fortran reads before the array there
(SIGBUS at RKIND 8), so they are not a reference.
"""
from __future__ import annotations

from pathlib import Path

from woof.verify import mpas_ocean_split_step_oracle as _ss
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.mpas_ocean_split_step_oracle import (  # noqa: F401
    FIELDS, PRECISIONS, input_bytes, input_digest, read_outputs, run_gpu, runs, word_mismatches)
from woof.verify.measure_common import measure_report

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_split_step_dry")
CASES_PER_PRECISION = True
CASES = _ss.DRY_CASES


def cases(precision: str = "r4") -> list[dict]:
    return [_ss.make_case(*row, precision=precision) for row in CASES]


def load_fixture(precision: str) -> dict[str, dict]:
    return _tend.load_fixture(precision, FIXTURE_DIR)


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference, runs=runs)
