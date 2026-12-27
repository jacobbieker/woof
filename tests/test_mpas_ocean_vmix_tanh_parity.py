"""MPAS-Ocean's tanh vertical-mixing coefficients and the debug tracers' implicit
mixing, word for word against v8.4.2, at RKIND 4 and 8.

The reference is MPAS-Model v8.4.2's own ``ocn_vmix_init`` and
``ocn_vmix_implicit`` (``tools/mpas_ocean_oracle/run_vmix.F90``:
``mpas_ocn_vmix.F`` and its coefficient modules, ``mpas_ocn_vmix_coefs_tanh.F``
among them, compiled verbatim with gfortran -O0 -ffp-contract=off; ``tanh`` is
the oracle host's glibc 2.44, CORE-MATH's correctly rounded ``tanhf`` and
``tanh``). The outputs are committed (tests/data/oracles/mpas_ocean_vmix_tanh,
PROVENANCE.md). When ``GFORTRAN`` and ``WOOF_MPAS_V842_SOURCE`` are set, the
fixture itself is rebuilt and compared.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance, in either precision.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: the tanh viscosity and diffusivity alone,
   together and on top of the constant, Richardson and Redi coefficients, the
   profile saturated down the column; the debug tracers mixed beside the active
   ones, with KPP's non-local term on each group's own surface flux, and with
   the tracer mixing off.
4. A gate that cannot fail: a mutated coefficient or group must produce
   mismatches.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
import _oracle_toolchains
from woof.hex.errors import ConfigurationRefusal
from woof.verify import mpas_ocean_vmix_tanh_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
VISC, DIFF = "diagnostics/vertViscTopOfEdge", "diagnostics/vertDiffTopOfCell"
DEBUG = "tracers/debugTracers"


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_branches(precision):
    fixture = oo.load_fixture(precision)
    cases = {case["name"]: case for case in oo.cases(precision)}
    assert set(fixture) == set(cases)
    seen = set()
    for name, case in cases.items():
        out, c = fixture[name], case["config"]
        assert all(np.isfinite(v).all() for k, v in out.items() if k != "tracers/activeTracers"), name
        nl = case["dims"]["nVertLevels"]
        if c["config_use_tanh_visc"]:
            seen.add("visc")
        if c["config_use_tanh_diff"]:
            seen.add("diff")
            # the profile in float64: every level 2..nVertLevels carries it (the top interface stays zero)
            diff = out[DIFF][: case["dims"]["nCells"]].astype(np.float64)
            depth = case["pools"]["mesh"]["refBottomDepth"].astype(np.float64)[: nl - 1]
            profile = ((c["config_max_diff_tanh"] + c["config_min_diff_tanh"]) / 2
                       - (c["config_max_diff_tanh"] - c["config_min_diff_tanh"]) / 2
                       * np.tanh((depth + c["config_zMid_tanh"]) / c["config_zWidth_tanh"]))
            if not (c["config_use_const_diff"] or c["config_use_rich_diff"] or c["config_use_standardGM"]):
                assert np.allclose(diff[:, 1:nl], profile[None, :], rtol=1.0e-5), name
                assert (diff[:, 0] == 0).all() and (diff[:, nl] == 0).all(), name
        if c["config_use_tanh_visc"] and (c["config_use_const_visc"] or c["config_use_rich_visc"]):
            seen.add("combined")
        if c["config_use_tanh_visc"]:
            depth = case["pools"]["mesh"]["refBottomDepth"].astype(np.float64)[: nl - 1]
            arg = (depth + c["config_zMid_tanh"]) / c["config_zWidth_tanh"]
            if arg.min() > 6.0:
                seen.add("saturated")  # tanh at 1 to within a few words down the whole column
        debug = case["pools"]["tracers"]["debugTracers"]
        if debug is not None:
            changed = oo.word_mismatches(out[DEBUG], debug)
            if c["config_disable_tr_vmix"]:
                assert changed == 0, name
                seen.add("debug off")
            else:
                assert changed > 0, name
                seen.add("debug nonlocal" if c["config_cvmix_kpp_nonlocal_with_implicit_mix"] else "debug")
    assert seen == {"visc", "diff", "combined", "saturated", "debug", "debug nonlocal", "debug off"}, seen


def test_the_tanh_options_are_ported_and_other_groups_refused():
    from woof.hex.mpas_ocean import vmix_v842 as vm
    vm.check_config(dict(oo._base.BASE_CONFIG, **oo.TANH_CONFIG, config_use_tanh_visc=True,
                         config_use_tanh_diff=True))
    with pytest.raises(ConfigurationRefusal, match="config_use_ecosysTracers"):
        vm._groups({"activeTracers": np.zeros((2, 2, 2)), "ecosysTracers": np.zeros((2, 2, 2))})
    assert vm._groups({"activeTracers": 1, "debugTracers": None}) == ["activeTracers"]
    assert vm._groups({"debugTracers": 1, "activeTracers": 1}) == ["activeTracers", "debugTracers"]


@requires_gpu
def test_a_group_without_its_surface_flux_is_refused_by_name():
    from woof.hex.mpas_ocean import vmix_v842 as vm
    case = next(c for c in oo.cases("r8") if c["name"] == "tanh_nonlocal_implicit_debug")
    dev = oo._stream.on_device(oo.FIELDS, case)
    flux = {k: v for k, v in dev["tracersSurfaceFlux"].items() if k != "debugTracersSurfaceFlux"}
    with pytest.raises(ConfigurationRefusal, match="debugTracersSurfaceFlux"):
        vm.vmix_implicit(dt=case["dt"], mesh=dev["mesh"], state=dev["state"], tracers=dev["tracers"],
                         diagnostics=dev["diagnostics"], configs=case["config"], tracers_surface_flux=flux)


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_gpu_matches_the_v842_oracle_word_for_word(precision):
    report = oo.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("original, mutated, case_name, field", [
    # zMid taken as a depth below the surface rather than v8.4.2's negative height
    ("A(refBottomDepth[k - 1], zMid)", "S(refBottomDepth[k - 1], zMid)", "tanh", DIFF),
    # the profile read at the interface's own depth (k) rather than the level above's (k-1)
    ("refBottomDepth[k - 1], zMid)", "refBottomDepth[k], zMid)", "tanh_visc_only_narrow", VISC),
    # the mean subtracted from the tanh term before it comes off the coefficient
    ("*c = A(S(*c, M(half, th)), D(A(maxCoef, minCoef), C(2.0)));",
     "*c = S(*c, S(M(half, th), D(A(maxCoef, minCoef), C(2.0))));", "tanh_const_rich_budgets", VISC),
    # each group's non-local term on the active tracers' first surface flux
    ("const rk *sf = surfaceFlux + (size_t)iCell * nTracers;", "const rk *sf = surfaceFlux + (size_t)iCell * 2;",
     "tanh_nonlocal_implicit_debug", DEBUG),
])
def test_a_mutated_port_is_caught(monkeypatch, precision, original, mutated, case_name, field):
    from woof.hex.mpas_ocean import vmix_v842
    real = vmix_v842.module_source
    assert real(precision).count(original) == 1
    monkeypatch.setattr(vmix_v842, "module_source", lambda p="r4", *a: real(p, *a).replace(original, mutated))
    vmix_v842._module_on.cache_clear()
    try:
        case = next(c for c in oo.cases(precision) if c["name"] == case_name)
        got = oo.run_gpu(case)
        assert oo.word_mismatches(got[field], oo.load_fixture(precision)[case_name][field]) > 0
    finally:
        vmix_v842._module_on.cache_clear()


@requires_gpu
def test_the_debug_tracers_are_mixed_on_their_own_surface_flux():
    """The debug group's non-local term reads debugTracersSurfaceFlux: handing it the active
    tracers' flux instead must change the words."""
    from woof.hex.mpas_ocean import vmix_v842 as vm
    case = next(c for c in oo.cases("r8") if c["name"] == "tanh_nonlocal_implicit_debug")
    dev = oo._stream.on_device(oo.FIELDS, case)
    flux = dict(dev["tracersSurfaceFlux"])
    flux["debugTracersSurfaceFlux"] = flux["debugTracersSurfaceFlux"] * 2.0
    vm.vmix_implicit(dt=case["dt"], mesh=dev["mesh"], state=dev["state"], tracers=dev["tracers"],
                     diagnostics=dev["diagnostics"], configs=oo._stream.run_configs(case),
                     tracers_surface_flux=flux)
    ref = oo.load_fixture("r8")["tanh_nonlocal_implicit_debug"]
    import cupy as cp
    assert oo.word_mismatches(cp.asnumpy(dev["tracers"]["debugTracers"]), ref[DEBUG]) > 0
    assert oo.word_mismatches(cp.asnumpy(dev["tracers"]["activeTracers"]), ref["tracers/activeTracers"]) == 0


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
                    str(tmp_path / "build"), "--piece", "vmix_tanh", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in BOTH:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.word_mismatches(fresh[key], pinned[key]) == 0, (precision, key)
