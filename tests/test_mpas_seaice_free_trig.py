"""MPAS-Seaice's column physics without the LGPL opt-in: correct mode takes the correctly rounded trig.

Exact mode keeps glibc's words behind ``WOOF_GLIBC239_LIBM64=1`` (the parity tests) and is refused without it.
Correct mode without it compiles ``cr_trig64_g239.cuh`` (:func:`column_v842.trig`). Here that route runs v8.4.2's
own arithmetic (no corrections) against the Fortran oracle, so all that differs is the trig: each call is within
1 ulp of glibc's, and the outputs stay within :data:`RELATIVE` of the oracle's.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_seaice import column_radiation_v842 as crad
from woof.hex.mpas_seaice import column_therm_v842 as ct
from woof.hex.mpas_seaice import column_v842 as cv
from woof.hex.mpas_seaice import ocean_mixed_layer_v842 as oml
from woof.verify import mpas_seaice_column_oracle as co

#: the largest difference from the oracle, relative to the field's largest magnitude
RELATIVE = 1.0e-13
GROUPS = {
    "vertical_thermodynamics": (co.VT_CASES, co.VT_FIXTURE_DIR),
    "dEdd": (co.DEDD_CASES, co.DEDD_FIXTURE_DIR),
    "ccsm3": (tuple(r for r in co.RADIATION_CASES if r[0] in co.RADIATION_TRIG_CASES), co.RADIATION_FIXTURE_DIR),
    "mixed_layer": (co.OML_CASES, co.OML_FIXTURE_DIR),
}


@pytest.fixture(autouse=True)
def default_build(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)


def _config(rows, name, **overrides):
    case = co.make_case(*next(r for r in rows if r[0] == name))
    return {**case["config"], "config_dt": case["dt"], **overrides}, case["dims"]


@pytest.mark.parametrize("mode, kind", [("correct", "cr"), ("exact", None)])
def test_the_mode_picks_the_trig(monkeypatch, mode, kind):
    assert cv.trig({"config_physics_mode": mode}) == kind
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert cv.trig({"config_physics_mode": mode}) == "glibc239"


@pytest.mark.parametrize("mode", ["correct", "exact"])
@pytest.mark.parametrize("umbrella, kind", [("all", "cr"), ("none", None)])
def test_the_umbrella_wins_over_the_mode(mode, umbrella, kind):
    assert cv.trig({"config_physics_mode": mode, "woof_quirk_corrections": umbrella}) == kind


def test_correct_mode_needs_no_opt_in_and_exact_mode_does():
    checks = ((ct.refuse_unported, co.VT_CASES, "vt_bl99_bubbly"),
              (crad.refuse_unported, co.DEDD_CASES, "dedd_default_level_ponds"),
              (crad.refuse_unported, co.RADIATION_CASES, "rad_ccsm3_albedos"),
              (lambda c, d: oml.check_config(c), co.OML_CASES, "oml_registry_defaults"))
    for check, rows, name in checks:
        check(*_config(rows, name, config_physics_mode="correct"))
        with pytest.raises(ConfigurationRefusal, match="config_physics_mode = 'correct'"):
            check(*_config(rows, name, config_physics_mode="exact"))


def test_the_free_units_carry_no_lgpl_code():
    from woof.core import glibc239_gpu
    for source in (ct.module_source(7, "cr"), crad.module_source("cr")):
        assert glibc239_gpu.CR_MACRO in source
        assert "Lesser General Public" not in source and "IBM Accurate" not in source


@requires_gpu
@pytest.mark.parametrize("group", GROUPS)
def test_the_free_trig_stays_beside_the_oracle(monkeypatch, group):
    from woof import correct_mode
    rows, fixture_dir = GROUPS[group]
    # v8.4.2's own arithmetic, no corrections: only the trig's route is correct mode's
    monkeypatch.setattr(correct_mode, "PHYSICS_MODE_DEFAULT", correct_mode.PHYSICS_MODE_EXACT)
    monkeypatch.setattr(cv, "trig", lambda configs: "cr")
    fixture, bad = co.load_fixture(fixture_dir), {}
    for case in co.cases("r8", rows):
        got, _ = co.run_gpu(case)
        want = co.expected_outputs(case, fixture.get(case["name"], {}))
        for key, oracle in want.items():
            if oracle.size == 0:
                continue
            if oracle.dtype != np.float64:
                assert np.array_equal(got[key], oracle), (case["name"], key)
                continue
            scale = np.abs(oracle).max() or 1.0
            worst = float(np.abs(got[key] - oracle).max() / scale)
            if not worst <= RELATIVE:
                bad[case["name"], key] = worst
    assert not bad, bad


@requires_gpu
def test_a_correct_mode_step_runs_in_the_default_build():
    name = "vt_bl99_bubbly"
    row = next(r for r in co.VT_CASES if r[0] == name)
    case = co.make_case(row[0], row[1], row[2], {**row[3], "config_physics_mode": "correct"})
    got, state = co.run_gpu(case)
    assert tuple(state.abort) == (0, None, None)
    assert all(np.isfinite(v).all() for v in got.values() if v.dtype == np.float64)
