"""MPAS-Ocean's RK4 integrator over N forward steps, word for word against v8.4.2 at RKIND 4 and 8.

The reference is the forward oracle (``tools/mpas_ocean_oracle/run_forward.F90``)
with ``config_time_integrator = 'RK4'``: ``ocn_timestep`` (cut verbatim) calls
``ocn_time_integrator_rk4``, ``mpas_ocn_time_integration_rk4.F`` compiled
verbatim with every module it reaches, gfortran -O0 -ffp-contract=off at
RKIND 4 and 8 (RKIND 8 with CVMix v0.84-beta for the KPP cases). The meshes
are :mod:`woof.verify.mpas_ocean_hexmesh`'s culled hexagonal tori. The outputs
are committed (tests/data/oracles/mpas_ocean_forward_rk4{,_gm,_cvmix,_frazil,_land_ice},
PROVENANCE.md).

THE BREAKAGES THESE PREVENT
---------------------------
1. An RK4 that drifts from MPAS: the stage weights (dt/6, dt/3, dt/3, dt/6 and
   dt/2, dt/2, dt), the order of the substep state, the diagnostics and the
   accumulation, the thickness-weighted tracers, the cleanup's division.
2. The provisional state's two quirks of v8.4.2: the substep's
   ``ocn_diagnostic_solve`` reads the OLD state's tracers for the surface
   values and KPP but the provisional state's own for the equation of state,
   and the provisional ``ssh`` is a copy the diagnostics overwrite.
3. GM's bolus velocity and ``k33`` computed from the provisional state at the
   substeps, and KPP's input fields on the provisional tracers; frazil ice and
   the land-ice fluxes ('standalone' and 'coupled') read the provisional
   state's tracers.
4. A gate that cannot fail: mutated weights, equation-of-state tracers or
   accumulation must produce mismatches.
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
from woof.verify import mpas_ocean_forward_rk4_cvmix_oracle as cvo
from woof.verify import mpas_ocean_forward_rk4_frazil_oracle as fzo
from woof.verify import mpas_ocean_forward_rk4_gm_oracle as gmo
from woof.verify import mpas_ocean_forward_rk4_land_ice_oracle as lio
from woof.verify import mpas_ocean_forward_rk4_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
MODULES = {"rk4": (oo, BOTH), "rk4_gm": (gmo, BOTH), "rk4_cvmix": (cvo, ("r8",)), "rk4_frazil": (fzo, BOTH),
           "rk4_land_ice": (lio, BOTH)}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_case_inputs_are_the_recorded_bytes(name):
    module, precisions = MODULES[name]
    recorded = dict(reversed(line.split()) for line in
                    (module.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": module.input_digest(case) for p in precisions
                        for case in module.cases(p)}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_fixture_covers_the_branches(name):
    module, precisions = MODULES[name]
    for precision in precisions:
        fixture = module.load_fixture(precision)
        cases = {case["name"]: case for case in module.cases(precision)}
        assert set(fixture) == set(cases)
        for case_name, out in fixture.items():
            case = cases[case_name]
            nc = case["dims"]["nCells"]
            assert case["config"]["config_time_integrator"] == "RK4"
            assert np.isfinite(out["state/ssh"][:nc]).all() and np.isfinite(out["state/ssh@2"][:nc]).all()
            # the step moved the state
            given = case["pools"]["state"]["layerThickness"][:nc]
            assert (out["state/layerThickness"][:nc] != given).any() or (out["state/layerThickness@2"][:nc]
                                                                         != given).any() or case_name == "rk4_prescribed"
    if name == "rk4":
        configs = [c["config"] for c in oo.cases("r8")]
        assert any(c["config_filter_btr_mode"] for c in configs)
        assert any(c["config_prescribe_velocity"] for c in configs)
        assert any(not c["config_use_activeTracers"] for c in configs)
        assert any(c["oracle_n_steps"] % 2 for c in configs) and any(c["oracle_n_steps"] % 2 == 0 for c in configs)
        nested = next(c for c in oo.cases("r8") if c["name"] == "rk4_nested_halos")["pools"]["mesh"]
        assert nested["nCellsArray"][0] < nested["nCellsArray"][1] < nested["nCellsArray"][3]


def test_rk4_refuses_the_high_frequency_thickness_filter_and_other_integrators():
    from woof.hex.mpas_ocean import forward_v842 as fw
    from woof.hex.mpas_ocean import rk4_v842
    config = oo.cases("r8")[0]["config"]
    fw.check_config(config)
    mesh = {}
    with pytest.raises(ConfigurationRefusal, match="config_use_freq_filtered_thickness"):
        rk4_v842.check_config(dict(config, config_use_freq_filtered_thickness=True), "r8", mesh)
    with pytest.raises(ConfigurationRefusal, match="config_time_integrator"):
        rk4_v842.check_config(dict(config, config_time_integrator="split_explicit"), "r8", mesh)
    with pytest.raises(ConfigurationRefusal, match="config_time_integrator"):
        fw.check_config(dict(config, config_time_integrator="LTS"))
    with pytest.raises(ConfigurationRefusal, match="config_do_restart"):
        fw.check_config(dict(config, config_do_restart=True))


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("module", [oo, gmo, fzo, lio], ids=["rk4", "rk4_gm", "rk4_frazil", "rk4_land_ice"])
def test_gpu_matches_the_v842_oracle_word_for_word_over_the_steps(module, precision):
    report = module.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
def test_gpu_matches_the_v842_oracle_with_cvmix_kpp_word_for_word():
    report = cvo.measure("r8")
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_v842_oracle_word_for_word_over_the_steps"], numerics, exact)


@requires_gpu
@pytest.mark.parametrize("mutation", ["eos_on_the_old_tracers", "rounded_weights", "no_filter", "no_last_accumulate"])
def test_a_mutated_step_is_caught(monkeypatch, mutation):
    from woof.hex.mpas_ocean import rk4_v842
    fields = ("state/normalVelocity@2", "state/normalVelocity", "state/layerThickness@2", "state/layerThickness")
    name = "rk4_three_steps"
    if mutation == "eos_on_the_old_tracers":
        real = rk4_v842.diagnostics_v842.diagnostic_solve
        monkeypatch.setattr(rk4_v842.diagnostics_v842, "diagnostic_solve",
                            lambda **kw: real(**{k: v for k, v in kw.items() if k != "eos_tracers"}))
        name = "rk4_jm_rich_bulk"
    elif mutation == "rounded_weights":
        # the decimal 0.1666667 in place of the division by 6
        monkeypatch.setattr(rk4_v842, "stage_weights", lambda dt: (
            [dt * type(dt)(0.1666667), dt / type(dt)(3.0), dt / type(dt)(3.0), dt * type(dt)(0.1666667)],
            [dt / type(dt)(2.0), dt / type(dt)(2.0), dt, dt]))
    elif mutation == "no_filter":
        real_launch = rk4_v842._launch
        monkeypatch.setattr(rk4_v842, "_launch", lambda p, n, k, a: None if n == "ocn_rk4_filter_btr_tend_v842"
                            else real_launch(p, n, k, a))
        name = "rk4_filter_btr_mode"
    else:
        real_launch, calls = rk4_v842._launch, {"n": 0}

        def skip_last_accumulate(p, n, k, a):
            if n == "ocn_rk4_accumulate_cells_v842":
                calls["n"] += 1
                if calls["n"] % 4 == 0:
                    return
            real_launch(p, n, k, a)
        monkeypatch.setattr(rk4_v842, "_launch", skip_last_accumulate)
    case = next(c for c in oo.cases("r8") if c["name"] == name)
    got = oo.run_gpu(case)
    want = oo.load_fixture("r8")[name]
    assert sum(oo.word_mismatches(got[f], want[f]) for f in fields) > 0


def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_ocean")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the MPAS-Ocean oracle build needs gfortran (pixi -e mpas-oracle) and "
                           "WOOF_MPAS_V842_SOURCE naming an MPAS-Model v8.4.2 tree")
def test_the_oracle_rebuilt_here_writes_the_fixtures(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_ocean_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    for piece, module in (("forward_rk4", oo), ("forward_rk4_gm", gmo), ("forward_rk4_frazil", fzo),
                          ("forward_rk4_land_ice", lio)):
        subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_ocean_oracle" / "make_fixture.py"),
                        str(tmp_path / "build"), "--piece", piece, "--out", str(tmp_path / piece)], check=True)
        for precision in BOTH:
            fresh = np.load(tmp_path / piece / f"oracle-{precision}.npz")
            pinned = np.load(module.FIXTURE_DIR / f"oracle-{precision}.npz")
            assert sorted(fresh.files) == sorted(pinned.files)
            for key in pinned.files:
                assert module.word_mismatches(fresh[key], pinned[key]) == 0, (piece, precision, key)
