"""MPAS-Ocean's frequency-filtered thickness (z-tilde) over N forward steps, word for word against v8.4.2.

The reference is the forward oracle (``tools/mpas_ocean_oracle/run_forward.F90``)
with ``config_use_freq_filtered_thickness`` on, on the split-explicit (and
unsplit) and the RK4 integrators: ``ocn_tend_freq_filtered_thickness`` and
``ocn_high_freq_thickness_hmix_del2_tend`` compiled verbatim, the ALE
thickness adding the new high-frequency thickness, gfortran -O0
-ffp-contract=off at RKIND 4 and 8. The outputs are committed
(tests/data/oracles/mpas_ocean_forward{,_rk4}_ztilde, PROVENANCE.md).

THE BREAKAGES THESE PREVENT
---------------------------
1. A filter that drifts from MPAS: the relaxation of the low-frequency
   divergence (2 pi over the timescale in seconds), the baroclinic share of
   the divergence, the restoring and the del2 mixing of the high-frequency
   thickness.
2. The integrators' places: the split step's h^{hf}_{n+1} at stage 1, both
   fields at n+1/2 before the last iteration and the divergence at n+1 at it;
   RK4's tendencies from the provisional state, the provisional
   high-frequency thickness at the top of each stage (read by that stage's
   ALE thicknesses), the provisional divergence with the substep state, and
   the accumulation.
3. The ALE thickness not adding the high-frequency thickness.
4. A gate that cannot fail: a mutated filter must produce mismatches.
5. A port exact only under strict numerics: the gate runs in fast and strict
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
from woof.hex.errors import ConfigurationRefusal
from woof.verify import mpas_ocean_forward_rk4_ztilde_oracle as rko
from woof.verify import mpas_ocean_forward_ztilde_oracle as sso

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
MODULES = {"forward_ztilde": sso, "forward_rk4_ztilde": rko}
FILTER_FIELDS = ("state/highFreqThickness", "state/highFreqThickness@2", "state/lowFreqDivergence",
                 "state/lowFreqDivergence@2")


@pytest.mark.parametrize("name", sorted(MODULES))
def test_case_inputs_are_the_recorded_bytes(name):
    module = MODULES[name]
    recorded = dict(reversed(line.split()) for line in
                    (module.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": module.input_digest(case) for p in BOTH
                        for case in module.cases(p)}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_fixture_covers_the_branches(name):
    module = MODULES[name]
    for precision in BOTH:
        fixture = module.load_fixture(precision)
        cases = {case["name"]: case for case in module.cases(precision)}
        assert set(fixture) == set(cases)
        for case_name, out in fixture.items():
            case = cases[case_name]
            nc = case["dims"]["nCells"]
            assert case["config"]["config_use_freq_filtered_thickness"]
            for field in FILTER_FIELDS:
                assert np.isfinite(out[field][:nc]).all()
            # the filter moved both fields
            given = case["pools"]["state"]
            for field in ("highFreqThickness", "lowFreqDivergence"):
                assert (out[f"state/{field}"][:nc] != given[field][:nc]).any()
    configs = [c["config"] for c in module.cases("r8")]
    assert any(c["config_use_highFreqThick_restore"] for c in configs)
    assert any(c["config_use_highFreqThick_del2"] for c in configs)
    assert any(c["config_use_min_max_thickness"] for c in configs)
    assert any(c["config_thickness_filter_timescale"] != 5.0 for c in configs)
    if module is sso:
        assert {c["config_time_integrator"] for c in configs} == {"split_explicit", "unsplit_explicit"}
        assert any(c["config_n_ts_iter"] > 2 for c in configs)
    else:
        assert {c["config_time_integrator"] for c in configs} == {"RK4"}


def test_the_filter_runs_on_both_integrators_and_needs_its_fields():
    from woof.hex.mpas_ocean import freq_filtered_thickness_v842 as fft
    from woof.hex.mpas_ocean import rk4_v842
    from woof.hex.mpas_ocean import split_step_v842 as ss
    from woof.hex.mpas_ocean import vert_transport_v842 as vt
    for module, check in ((sso, lambda c, m: ss.check_config(c, "r8", m)),
                          (rko, lambda c, m: rk4_v842.check_config(c, "r8", m))):
        case = module.cases("r8")[0]
        check(case["config"], case["pools"]["mesh"])
        fft.check_pools(case["pools"])
        pools = {**case["pools"], "state": dict(case["pools"]["state"], lowFreqDivergence=None)}
        with pytest.raises(ConfigurationRefusal, match="config_use_freq_filtered_thickness"):
            fft.check_pools(pools)
    with pytest.raises(ConfigurationRefusal, match="config_use_freq_filtered_thickness"):
        vt.check_config({"config_use_freq_filtered_thickness": True})
    vt.check_config({"config_use_freq_filtered_thickness": True}, new_high_freq_thickness=np.zeros(1))


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("module", [sso, rko], ids=["split", "rk4"])
def test_gpu_matches_the_v842_oracle_word_for_word_over_the_steps(module, precision):
    report = module.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_v842_oracle_word_for_word_over_the_steps"], numerics, exact)


@requires_gpu
@pytest.mark.parametrize("mutation", ["no_ale_filter", "no_del2", "no_half_step", "rk4_no_accumulate"])
def test_a_mutated_filter_is_caught(monkeypatch, mutation):
    from woof.hex.mpas_ocean import freq_filtered_thickness_v842 as fft
    from woof.hex.mpas_ocean import vert_transport_v842 as vt
    module, name = sso, "ztilde_split_restore_del2"
    real_launch = fft._launch
    if mutation == "no_ale_filter":
        monkeypatch.setattr(vt, "filter_package", lambda configs: False)
    elif mutation == "no_del2":
        monkeypatch.setattr(fft, "_launch", lambda p, n, k, a: None if n == "ocn_fft_hmix_del2_v842"
                            else real_launch(p, n, k, a))
    elif mutation == "no_half_step":
        monkeypatch.setattr(fft, "_launch", lambda p, n, k, a: None if n == "ocn_fft_split_mid_v842"
                            else real_launch(p, n, k, a))
    else:
        # RK4's accumulation of the two fields skipped (the only update with out = a)
        module, name = rko, "rk4_ztilde_three_steps"
        real_axpy = fft.axpy
        monkeypatch.setattr(fft, "axpy", lambda out, a, w, b, *, mesh, to_max_level: None if out is a
                            else real_axpy(out, a, w, b, mesh=mesh, to_max_level=to_max_level))
    case = next(c for c in module.cases("r8") if c["name"] == name)
    got = module.run_gpu(case)
    want = module.load_fixture("r8")[name]
    fields = ("state/normalVelocity@2", "state/normalVelocity", "state/layerThickness@2", "state/layerThickness",
              *FILTER_FIELDS)
    assert sum(module.word_mismatches(got[f], want[f]) for f in fields) > 0



def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_ocean")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the MPAS-Ocean oracle build needs gfortran (pixi -e mpas-oracle) and "
                           "WOOF_MPAS_V842_SOURCE naming an MPAS-Model v8.4.2 tree")
def test_the_oracle_rebuilt_here_writes_the_fixtures(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_ocean_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    for piece, module in MODULES.items():
        subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_ocean_oracle" / "make_fixture.py"),
                        str(tmp_path / "build"), "--piece", piece, "--out", str(tmp_path / piece)], check=True)
        for precision in BOTH:
            fresh = np.load(tmp_path / piece / f"oracle-{precision}.npz")
            pinned = np.load(module.FIXTURE_DIR / f"oracle-{precision}.npz")
            assert sorted(fresh.files) == sorted(pinned.files)
            for key in pinned.files:
                assert module.word_mismatches(fresh[key], pinned[key]) == 0, (piece, precision, key)
