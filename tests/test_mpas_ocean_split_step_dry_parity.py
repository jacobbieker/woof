"""One MPAS-Ocean split-explicit step with dry edges, word for word against v8.4.2, at RKIND 4 and 8.

The reference is the split-step oracle's driver (``tools/mpas_ocean_oracle/run_split_step.F90``, v8.4.2
verbatim, gfortran -O0 -ffp-contract=off) on cases whose edges include ones with both cells outside the mesh
(``maxLevelEdgeTop`` 0, ``maxLevelEdgeBot`` 0); fixture tests/data/oracles/mpas_ocean_split_step_dry.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that differs from v8.4.2 on an edge with no levels (a column sum, a division by it, a mask).
2. A case generator whose bytes drift: the input digests are pinned.
3. A fixture with no dry edge, or one whose words are NaN (the outputs of every case are finite).
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify import mpas_ocean_split_step_dry_oracle as oo

BOTH = ("r4", "r8")


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_has_dry_edges_and_finite_words(precision):
    fixture = oo.load_fixture(precision)
    cases = {case["name"]: case for case in oo.cases(precision)}
    assert set(fixture) == set(cases)
    for name, out in fixture.items():
        mesh = cases[name]["pools"]["mesh"]
        nc = cases[name]["dims"]["nCells"]
        ne = cases[name]["dims"]["nEdges"]
        dry = (mesh["cellsOnEdge"][:ne] == nc + 1).all(axis=1)
        assert dry.sum() >= ne // 8 and (mesh["maxLevelEdgeTop"][:ne][dry] == 0).all()
        assert (out["mesh/maxLevelEdgeBot"][:ne][dry] == 0).all()
        assert all(np.isfinite(v).all() for v in out.values() if v.dtype.kind == "f"), name


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_gpu_matches_the_v842_oracle_word_for_word(precision):
    fixture = oo.load_fixture(precision)
    bad = {}
    for case in oo.cases(precision):
        if not oo.runs(case):
            continue
        got = oo.run_gpu(case)
        want = fixture[case["name"]]
        fields = {k: n for k in want if (n := oo.word_mismatches(got[k], want[k]))}
        if fields:
            bad[case["name"]] = fields
    assert not bad, bad
