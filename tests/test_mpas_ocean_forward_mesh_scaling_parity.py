"""MPAS-Ocean's forward mode with ``config_hmix_scaleWithMesh`` on, word for word against v8.4.2 at RKIND 4 and 8.

The reference is the forward oracle (``tools/mpas_ocean_oracle/run_forward.F90``)
with the option on: the cold start's maximum mesh density
(``mpas_ocn_forward_mode.F:296-308``, transcribed) and
``ocn_init_routines_compute_mesh_scaling`` (cut verbatim) set the three
scalings, which each step's momentum and tracer mixing read. The outputs are
committed (tests/data/oracles/mpas_ocean_forward_mesh_scaling, PROVENANCE.md).

THE BREAKAGES THESE PREVENT
---------------------------
1. The option refused, or ignored: the cold start must replace the input's
   scalings, computed and given maximum densities both.
2. The scalings computed after the step reads them, or not on every
   integrator: split, unsplit and RK4 over several steps.
3. A port exact only under strict numerics: the gate runs in fast and strict
   child processes too.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
import _oracle_toolchains
from woof.verify import mpas_ocean_forward_mesh_scaling_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
SCALINGS = ("mesh/meshScalingDel2", "mesh/meshScalingDel4", "mesh/meshScaling")


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_branches(precision):
    fixture = oo.load_fixture(precision)
    cases = {case["name"]: case for case in oo.cases(precision)}
    assert set(fixture) == set(cases)
    above = below = 0
    for name, out in fixture.items():
        case = cases[name]
        ne, nc = case["dims"]["nEdges"], case["dims"]["nCells"]
        assert case["config"]["config_hmix_scaleWithMesh"]
        assert np.isfinite(out["state/ssh"][:nc]).all()
        for key in SCALINGS:
            # the cold start's scalings, not the input's noise
            assert (out[key][:ne] != case["pools"]["mesh"][key.split("/")[1]][:ne]).all(), (name, key)
        above += int((out["mesh/meshScaling"][:ne] > 1).sum())
        below += int((out["mesh/meshScaling"][:ne] < 1).sum())
    configs = [c["config"] for c in cases.values()]
    assert {c["config_time_integrator"] for c in configs} == {"split_explicit", "unsplit_explicit", "RK4"}
    assert any(c["config_maxMeshDensity"] < 0 for c in configs) and any(c["config_maxMeshDensity"] > 0
                                                                        for c in configs)
    assert any(c["config_use_Leith_del2"] for c in configs) and any(c["config_use_mom_del2"] for c in configs)
    assert above and below


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_gpu_matches_the_v842_oracle_word_for_word_over_the_steps(precision):
    report = oo.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_v842_oracle_word_for_word_over_the_steps"], numerics, exact)


@requires_gpu
def test_the_cold_start_without_the_scaling_is_caught(monkeypatch):
    """The input's scalings kept (the option ignored): the state differs."""
    from woof.hex.mpas_ocean import init_v842
    monkeypatch.setattr(init_v842, "compute_mesh_scaling", lambda **kw: None)
    case = next(c for c in oo.cases("r8") if c["name"] == "scaled_split_computed_density")
    got = oo.run_gpu(case)
    want = oo.load_fixture("r8")[case["name"]]
    assert sum(oo.word_mismatches(got[f], want[f]) for f in ("state/normalVelocity", *SCALINGS)) > 0


def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_ocean")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the MPAS-Ocean oracle build needs gfortran (pixi -e mpas-oracle) and "
                           "WOOF_MPAS_V842_SOURCE naming an MPAS-Model v8.4.2 tree")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_ocean_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_ocean_oracle" / "make_fixture.py"),
                    str(tmp_path / "build"), "--piece", "forward_mesh_scaling", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in BOTH:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.word_mismatches(fresh[key], pinned[key]) == 0, (precision, key)
