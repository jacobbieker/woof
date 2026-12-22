"""The E3SM v3.2.0 MPAS-Ocean oracle (plan E0a) and what the lane holds against it.

* the fixture (``tests/data/oracles/e3sm_ocean_split_step``) was made from
  the cases this repository writes: each case's input digest matches;
* the mesh rederivation (:mod:`woof.hex.mpas_ocean_e3sm.mesh`) is word-exact
  against the oracle's ``ocn_meshCreate`` on scrambled meshes with columns
  that start below the top, and leaves the split cases' meshes unchanged;
* the framework and ocean constants are the oracle's words (recorded from
  the built objects) in exact mode, and the double-precision literals in
  correct mode;
* the split step (plan E0b, :mod:`woof.hex.mpas_ocean_e3sm.split_step`) is
  word-exact in exact mode on every field the oracle writes back; each E3SM
  correction moves only its own fields; what the lane does not carry is
  refused by name;
* the equations of state, pressure gradients and drags E3SM adds (plan E1:
  'linear' and 'wright', 'ssh_gradient' and 'constant_forced', the Rayleigh,
  log-law, spatially-variable and Manning (with vegetation) implicit bottom
  drags, the explicit bottom drag) are word-exact in exact mode case by
  case; the implicit top drag leaves the step's words alone without land ice;
* the GM bolus velocity's closures and tapers, the submesoscale eddies and
  the mixed layer depth (plan E2a, :mod:`woof.hex.mpas_ocean_e3sm.eddy`) are
  word-exact in exact mode case by case (GM with the opt-in glibc 2.39 cos);
  correction ``woof_e3sm_eddy_mld_reference`` and the refusals;
* Redi (plan E2b, :mod:`woof.hex.mpas_ocean_e3sm.redi`): its slopes and
  k33, the three horizontal terms with the quasi-monotone limiter and the
  vertical diffusivity are word-exact in exact mode case by case, on meshes
  whose edgesOnCell agree with cellsOnEdge (the others are refused);
* the del2, Leith and del4 momentum and tracer mixing (plan E2c), scaled by
  the reference cell width (``config_hmix_use_ref_cell_width``) or not,
  are word-exact in exact mode case by case; the scaling itself is held on a
  mesh case; non-positive viscosities are refused by name;
* the mesh-density scaling (plan S2b: ``config_hmix_scaleWithMesh`` without
  the reference width, ``config_maxMeshDensity`` computed or given) is
  word-exact against ``ocn_meshCreate`` on two mesh cases;
* split_explicit_ab2 (plan E4a, E3SM's default integrator) is word-exact in
  exact mode on a restart (AB2 on the old tendency and Coriolis term, the
  recomputed thickness) and on a cold start (the init's barotropic split,
  the forward-Euler first step), with upwind thickness fluxes, the
  submesoscale eddies and the barotropic filter;
* split_implicit (plan E4b) is word-exact in exact mode with s-step
  BiCGStab and the Jacobi preconditioner on a restart, with partition-match
  mode (Jacobi, s-step CG, Knuth double-double reductions), and with no
  preconditioner on a cold start with the barotropic filter and one
  iteration (two large iterations), and over three iterations of two large
  iterations each; with E3SM's default 'ras' preconditioner (plan E4c,
  Reference LAPACK's packed Cholesky inverse applied by DSPMV) under
  BiCGStab on a restart and 'block_jacobi' on a cold start;
* split_explicit's cold start (W04: ``ocn_time_integration_split_init``'s
  barotropic split, plain and with the barotropic filter) and the barotropic
  SSH corrector (``config_btr_solve_SSH2``, under split_explicit and AB2)
  are word-exact in exact mode;
* the frequency-filtered thickness (W04) is word-exact in exact mode under
  split_explicit, AB2 and split-implicit, with its restoring; its diffusion
  (E3SM crashes) is refused;
* RK4 (W04, :mod:`woof.hex.mpas_ocean_e3sm.rk4`) is word-exact in exact mode;
* the land-ice fluxes and the subglacial runoff
  (:mod:`woof.hex.mpas_ocean_e3sm.land_ice`) are word-exact in exact mode;
* frazil ice (:mod:`woof.hex.mpas_ocean_e3sm.frazil`) is word-exact in exact
  mode, and conserves salt and latent heat (the heat of melted ice by correction
  ``woof_e3sm_frazil_melt_heat``);
* the land-ice, frazil and tide options on a block with halo cells
  (``HALO_CASES``): every owned row word-exact in exact mode;
* the oracle's build lists and pins (SOURCES.sha256, registry defaults).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean_e3sm import constants, redi, split_step
from woof.verify import e3sm_ocean_split_step_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "e3sm_ocean_oracle"


@pytest.fixture(scope="module")
def reference():
    return oo.load_fixture("r8")


@pytest.fixture(scope="module")
def mesh_cases():
    return oo.mesh_cases("r8")


def _digests() -> dict[str, str]:
    lines = (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").split("\n")
    return {line.split()[1]: line.split()[0] for line in lines if line}


def test_fixture_inputs_are_the_cases(mesh_cases):
    digests = _digests()
    cases = oo.cases("r8") + mesh_cases + oo.cases("r4") + [oo.halo_case(name) for name in oo.HALO_CASES]
    assert sorted(digests) == sorted(f"{case['name']}/{case['precision']}" for case in cases)
    for case in cases:
        assert oo.input_digest(case) == digests[f"{case['name']}/{case['precision']}"], case["name"]


#: state fields of the RKIND 4 oracle against the RKIND 8 one: absolute
#: bounds, about four times the largest difference measured over the cases
#: (1e-5 m/s, 4e-5 m and 5e-5 m)
R4_BOUNDS = {"state/normalVelocity@2": 4.0e-5, "state/layerThickness@2": 2.0e-4, "state/ssh@2": 2.0e-4}
#: a flux-corrected or Redi limiter that switches on a rounding moves a
#: tracer in a few cells by more (0.052 at most, e3sm_split_ssh2)
R4_TRACER = {"median": 1.0e-5, "max": 0.2}


def test_the_r4_oracle_is_e3sm_at_single_precision(reference):
    """The RKIND 4 words (E3SM's own modules built with -DSINGLE_PRECISION)
    are binary32, finite, not the r8 words rounded, and within single
    precision's reach of them."""
    r4 = oo.load_fixture("r4")
    assert sorted(r4) == sorted(oo.R4_CASES)
    assert not any("split_implicit" in str(case["config"]["config_time_integrator"]) for case in oo.cases("r4"))
    for case in oo.cases("r4"):
        name, m = case["name"], case["pools"]["mesh"]
        out, ref = r4[name], reference[name]
        assert sorted(out) == sorted(ref), name
        for key, value in out.items():
            assert value.dtype == (np.float32 if ref[key].dtype == np.float64 else ref[key].dtype), (name, key)
        for key, bound in R4_BOUNDS.items():
            a, b = out[key][:-1], ref[key][:-1]
            held = np.abs(b) < 1.0e30
            assert np.isfinite(a).all() and np.abs(a[held] - b[held]).max() < bound, (name, key)
            assert oo.word_mismatches(out[key], ref[key].astype(np.float32)), (name, key)
        nc, nl = case["dims"]["nCells"], case["dims"]["nVertLevels"]
        wet = np.arange(nl)[None, :] < m["maxLevelCell"][:nc, None]
        diff = np.abs(out["tracers/activeTracers@2"][:nc][wet] - ref["tracers/activeTracers@2"][:nc][wet])
        assert np.median(diff) < R4_TRACER["median"] and diff.max() < R4_TRACER["max"], name


def test_the_fixture_holds_each_case(reference, mesh_cases):
    split = reference["e3sm_split_defaults"]
    for key in ("state/normalVelocity@2", "state/layerThickness@2", "state/ssh@2", "diagnostics/zMid"):
        assert key in split, key
    for case in mesh_cases:
        assert sorted(reference[case["name"]]) == sorted(oo.MESH_OUTPUTS)


def test_mesh_create_is_word_exact(reference, mesh_cases):
    for case in mesh_cases:
        host = oo.mesh_create_host(case)
        ref = reference[case["name"]]
        bad = {key: oo.word_mismatches(host[key], ref[key]) for key in oo.MESH_OUTPUTS}
        assert not any(bad.values()), (case["name"], {k: v for k, v in bad.items() if v})
        # every derived field was rewritten: the scrambled inputs differ
        pools = case["pools"]
        rewritten = [key for key in oo.MESH_OUTPUTS
                     if oo.word_mismatches(np.asarray(pools[key.split("/")[0]][key.split("/")[1]]), ref[key])]
        assert len(rewritten) >= len(oo.MESH_OUTPUTS) - 1, rewritten  # minLevelCell is an input
        # unmatched kites stay 0, as ocn_meshSignIndexFields leaves them
        assert (ref["mesh/kiteIndexOnCell"] == 0).any()


def test_split_case_meshes_are_ocn_meshcreates(reference):
    case = oo.cases("r8")[0]
    ref = reference[case["name"]]
    for key in oo.MESH_OUTPUTS:
        pool, name = key.split("/")
        assert oo.word_mismatches(np.asarray(case["pools"][pool][name]), ref[key]) == 0, key


def test_mesh_port_refuses_what_it_does_not_carry(mesh_cases):
    case = dict(mesh_cases[0])
    for knob, value, refused in (("config_vert_coord_movement", "tapered", "config_vert_coord_movement"),):
        case["config"] = {**mesh_cases[0]["config"], knob: value}
        with pytest.raises(ConfigurationRefusal, match=refused):
            oo.mesh_create_host(case)
    case["config"] = {**mesh_cases[0]["config"], **oo.REFWIDTH_BASE, "config_hmix_ref_cell_width": 0.0}
    with pytest.raises(ConfigurationRefusal, match="config_hmix_ref_cell_width"):
        oo.mesh_create_host(case)


def test_the_reference_width_scaling_is_held(reference, mesh_cases):
    """Plan E2c: the mesh case's scaling is finite and varies; on the split
    cases an edge on the dummy cell (area -1e34) takes x86's NaN word."""
    from woof.hex.mpas_ocean_e3sm import mesh as e3mesh
    ref = reference["e3sm_mesh_ref_cell_width"]
    del2, del4 = ref["mesh/meshScalingDel2"][:-1], ref["mesh/meshScalingDel4"][:-1]
    assert np.isfinite(del2).all() and del2.min() < 1.0 < del2.max()
    assert not oo.word_mismatches(del4, del2 * (del2 * del2))
    split = reference["e3sm_hmix_refwidth_del2_leith"]
    case = _case("e3sm_hmix_refwidth_del2_leith")
    dummy = (case["pools"]["mesh"]["cellsOnEdge"][:-1] == case["dims"]["nCells"] + 1).any(axis=1)
    assert dummy.any()
    words = split["mesh/meshScalingDel2"][:-1]
    assert (words[dummy].view(np.uint64) == np.float64(e3mesh.X86_DEFAULT_NAN).view(np.uint64)).all()
    assert np.isfinite(words[~dummy]).all()


DENSITY_CASES = ("e3sm_mesh_density", "e3sm_mesh_density_given_max")


def test_the_mesh_density_scaling_is_held(reference, mesh_cases):
    """Plan S2b: the scalings are finite, each the inverse fourth root (del2)
    and its cube (del4, to a few ulp: two pow calls) of the edge's mean
    density over the maximum; the computed maximum is the array's (the dummy
    cell's 0 among it), the given one leaves scalings above and below one."""
    cases = {case["name"]: case for case in mesh_cases}
    for name in DENSITY_CASES:
        case, ref = cases[name], reference[name]
        density = np.asarray(case["pools"]["mesh"]["meshDensity"])
        coe = np.asarray(case["pools"]["mesh"]["cellsOnEdge"])[:-1] - 1
        given = case["config"]["config_maxMeshDensity"]
        top = density.max() if given < 0 else given
        ratio = (density[coe[:, 0]] + density[coe[:, 1]]) / 2.0 / top
        del2, del4 = ref["mesh/meshScalingDel2"][:-1], ref["mesh/meshScalingDel4"][:-1]
        assert np.isfinite(del2).all() and np.isfinite(del4).all(), name
        np.testing.assert_allclose(del2, ratio ** -0.25, rtol=4e-16)
        np.testing.assert_allclose(del4, ratio ** -0.75, rtol=4e-16)
        assert np.ptp(del2) > 0.5, name
    assert cases["e3sm_mesh_density"]["pools"]["mesh"]["meshDensity"][-1] == 0.0
    assert reference["e3sm_mesh_density"]["mesh/meshScalingDel2"][:-1].min() >= 1.0
    given = reference["e3sm_mesh_density_given_max"]["mesh/meshScalingDel2"][:-1]
    assert given.min() < 1.0 < given.max()


def test_the_mesh_density_scaling_needs_the_density():
    from woof.hex.mpas_ocean_e3sm import mesh as e3mesh
    with pytest.raises(ValueError, match="meshDensity"):
        e3mesh.mesh_scaling(np.zeros(3), np.zeros(3), {"config_hmix_scaleWithMesh": True},
                            cells_on_edge=np.ones((3, 2), np.int32))


#: the oracle's words (z16.16 of each RKIND 8 value), printed by a program
#: that uses the built mpas_constants.o and shr_const_mod.o (E3SM v3.2.0,
#: gfortran 16.2.0, -O0 -ffp-contract=off)
ORACLE_WORDS = {
    "pii": "400921FB60000000", "a": "41584DE740000000", "omega": "3F131DA8A0000000",
    "gravity": "40239CC100000000", "rgas": "4071F00000000000", "rv": "407CD999A0000000",
    "prandtl": "3FF0000000000000", "rvord": "3FF9BBDA33BC3585", "cp": "408F640000000000",
    "cv": "40866C0000000000", "cvpm": "BFE6DB6DB6DB6DB7",
    # ocn_constants_init under MPAS_ESM_SHR_CONST
    "rho_air": "3FF4AD55F00C6E74", "pi": "400921FB54442D18", "hflux_factor": "3E905E517B4364B6",
}


def _word(x: float) -> str:
    return struct.pack(">d", x).hex().upper()


def test_constants_are_the_oracles_words_in_exact_mode():
    exact = constants.framework_constants({"config_physics_mode": "exact"})
    for name, value in exact.items():
        assert _word(value) == ORACLE_WORDS[name], name
    for name in ("rho_air", "pi", "hflux_factor"):
        assert _word(constants.OCEAN[name]) == ORACLE_WORDS[name], name
    assert constants.OCEAN["T0_Kelvin"] == 273.15 and constants.OCEAN["rho_sw"] == 1026.0


def test_constants_correction():
    default = constants.framework_constants({})
    assert default["gravity"] == 9.80616 and default["pii"] == 3.141592653589793
    assert constants.framework_constants({constants.KEY: "e3sm"})["gravity"] == float(np.float32(9.80616))
    assert constants.framework_constants({"config_physics_mode": "exact", constants.KEY: "r8"})["gravity"] == 9.80616
    with pytest.raises(ConfigurationRefusal, match=constants.KEY):
        constants.framework_constants({constants.KEY: "single"})


def test_the_step_is_word_exact_in_exact_mode(reference):
    """Plan E0b: every field the oracle writes back, word for word."""
    case = oo.cases("r8")[0]
    ref = reference[case["name"]]
    out = split_step.run_case(case)
    assert all(k in out for k in ref)
    assert not _mismatches(out, ref)


# the W04 cases (oo.W04_FIRST on) have their own tests below
_NAMES = [row[0] for row in oo.CASES]
_PLAN_NAMES = _NAMES[:_NAMES.index(oo.W04_FIRST)]
E2C_CASES = [row[0] for row in oo.CASES if row[0].startswith("e3sm_hmix_")]
E2B_CASES = [row[0] for row in oo.CASES if "_redi_" in row[0]]
E2A_CASES = [row[0] for row in oo.CASES
             if row[0].startswith(("e3sm_gm_", "e3sm_submeso")) and row[0] not in E2B_CASES]
E4A_CASES = [name for name in _PLAN_NAMES if name.startswith("e3sm_ab2_")]
E4C_CASES = [row[0] for row in oo.CASES if row[0].startswith(("e3sm_si_ras", "e3sm_si_block_jacobi"))]
E4B_CASES = [row[0] for row in oo.CASES if row[0].startswith("e3sm_si_") and row[0] not in E4C_CASES]
E1_CASES = [name for name in _PLAN_NAMES[1:]
            if name not in E2A_CASES + E2B_CASES + E2C_CASES + E4A_CASES + E4B_CASES + E4C_CASES]


def _case(name: str) -> dict:
    return oo.make_case(*next(row for row in oo.CASES if row[0] == name), precision="r8")


def _mismatches(out: dict, ref: dict) -> dict:
    return {k: n for k in ref if (n := oo.word_mismatches(out[k], ref[k]))}


@pytest.mark.parametrize("name", E1_CASES)
def test_each_e1_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """Plan E1: every field the oracle writes back, word for word (the
    'constant_forced' case with the opt-in glibc 2.39 cos and sin)."""
    case = _case(name)
    if case["config"].get("config_pressure_gradient_type") == "constant_forced":
        monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    out = split_step.run_case(case)
    ref = reference[name]
    assert not _mismatches(out, ref)


def test_e1_cases_exercise_their_options(reference):
    # each E1 case's step differs from the defaults' (the options are not inert)
    base = reference["e3sm_split_defaults"]
    for name in E1_CASES:
        assert oo.word_mismatches(reference[name]["state/normalVelocity@2"], base["state/normalVelocity@2"]), name
    # the vegetation unmasks the cells with no canopy; 'loglaw' raises the viscosity
    veg = reference["e3sm_mannings_vegetation"]
    assert "forcing/vegetationManning" in veg
    assert oo.word_mismatches(reference["e3sm_linear_forced_loglaw"]["diagnostics/vertViscTopOfEdge"],
                              base["diagnostics/vertViscTopOfEdge"])


@pytest.mark.parametrize("name", E2A_CASES)
def test_each_e2a_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """Plan E2a: every field the oracle writes back, word for word (GM's
    betaEdge with the opt-in glibc 2.39 cos)."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_e2a_cases_exercise_their_options(reference):
    base = reference["e3sm_split_defaults"]
    for name in E2A_CASES:
        assert oo.word_mismatches(reference[name]["state/normalVelocity@2"], base["state/normalVelocity@2"]), name
    for name in E2A_CASES[:-1]:
        assert np.abs(reference[name]["diagnostics/normalGMBolusVelocity"]).max() > 0, name
    for name in ("e3sm_gm_eden_greatbatch_submeso", "e3sm_submeso"):
        assert np.abs(reference[name]["diagnostics/normalMLEvelocity"]).max() > 0, name


def test_gm_in_exact_mode_needs_the_glibc_opt_in(monkeypatch):
    from woof.hex.mpas_ice import rkind
    config = _case("e3sm_gm_constant_ramp")["config"]
    monkeypatch.setattr(rkind, "trig64", lambda: False)
    with pytest.raises(ConfigurationRefusal, match="WOOF_GLIBC239_LIBM64=1"):
        split_step.check_config({**config, "config_physics_mode": "exact"})
    split_step.check_config({**config, "config_physics_mode": "correct"})
    # the submesoscale eddies alone call no trig
    split_step.check_config({**_case("e3sm_submeso")["config"], "config_physics_mode": "exact"})


def test_gm_in_correct_mode_runs(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    out = split_step.run_case(_case("e3sm_gm_n2_rossby"), physics_mode="correct")
    assert np.isfinite(out["state/normalVelocity@2"][:-1]).all()


def test_eddy_pools_missing_or_short_are_refused():
    """GM + submeso on a case whose pools were built without the submeso
    package: refused by name, not a null-pointer launch."""
    from woof.hex.mpas_ocean_e3sm import eddy
    case = _case("e3sm_gm_visbeck")
    m, d = case["pools"]["mesh"], case["pools"]["diagnostics"]
    config = case["config"]
    eddy.check_pools(mesh=m, diagnostics=d, configs=config)
    with pytest.raises(ConfigurationRefusal, match="normalMLEvelocity.*missing"):
        eddy.check_pools(mesh=m, diagnostics=d, configs={**config, "config_submesoscale_enable": True})
    short = {**d, "gradDensityEddy": d["gradDensityEddy"][:2]}
    with pytest.raises(ConfigurationRefusal, match="gradDensityEddy"):
        eddy.check_pools(mesh=m, diagnostics=short, configs=config)
    for name in ("e3sm_gm_eden_greatbatch_submeso", "e3sm_submeso", "e3sm_gm_redi_rossby", "e3sm_split_defaults"):
        ok = _case(name)
        eddy.check_pools(mesh=ok["pools"]["mesh"], diagnostics=ok["pools"]["diagnostics"], configs=ok["config"])
    with pytest.raises(ConfigurationRefusal, match="vertMLEBolusVelocityTop"):
        eddy.check_pools(mesh=m, diagnostics={**d, "normalMLEvelocity": d["normalGMBolusVelocity"]},
                         configs={**config, "config_submesoscale_enable": True})
    with pytest.raises(ConfigurationRefusal, match="config_use_Redi.*RediKappa"):
        eddy.check_pools(mesh=m, diagnostics={k: v for k, v in d.items() if k != "RediKappa"},
                         configs={**config, "config_use_GM": False, "config_use_Redi": True})


def test_e2a_options_refused_by_name():
    config = _case("e3sm_gm_constant_ramp")["config"]
    for knob, value in (("config_GM_closure", "lat_depth"), ("config_GM_horizontal_taper", "cosine"),
                        ("config_GM_minBclModeSpeed_method", "guess"),
                        ("woof_e3sm_eddy_mld_reference", "both")):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, knob: value})


@pytest.mark.parametrize("name", E2B_CASES)
def test_each_e2b_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """Plan E2b: every field the oracle writes back, word for word (Redi's
    ocn_GM_init betaEdge with the opt-in glibc 2.39 cos)."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_e2b_cases_exercise_their_options(monkeypatch, reference):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert len(E2B_CASES) == 5
    for name in E2B_CASES:
        ref = reference[name]
        # the limiter fires; k33 is on unless disabled
        assert ref["diagnostics/rediLimiterCount"].sum() > 0, name
        k33 = np.abs(ref["diagnostics/k33"]).max()
        assert (k33 == 0) == (name == "e3sm_redi_untapered_floor"), name
        # Redi moves the tracers: the same case with Redi off differs
        case = _case(name)
        off = split_step.run_case(dict(case, config={**case["config"], "config_use_Redi": False}))
        assert oo.word_mismatches(off["tracers/activeTracers@2"], ref["tracers/activeTracers@2"]), name
        if k33 > 0:
            assert oo.word_mismatches(off["diagnostics/vertDiffTopOfCell"], ref["diagnostics/vertDiffTopOfCell"]), name
    assert reference["e3sm_redi_limiter"]["diagnostics/rediLimiterCount"].sum() \
        > reference["e3sm_redi_constant_ramp"]["diagnostics/rediLimiterCount"].sum()


@pytest.mark.parametrize("name", E2C_CASES)
def test_each_e2c_case_is_word_exact_in_exact_mode(reference, name):
    """Plan E2c: every field the oracle writes back, word for word."""
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_e2c_cases_exercise_their_options(reference):
    base = reference["e3sm_split_defaults"]
    assert len(E2C_CASES) == 3
    for name in E2C_CASES:
        for key in ("state/normalVelocity@2", "tracers/activeTracers@2"):
            assert oo.word_mismatches(reference[name][key], base[key]), (name, key)
    # the scaling moves the words: the same mixing unscaled differs
    for name in ("e3sm_hmix_refwidth_del2_leith", "e3sm_hmix_refwidth_del4"):
        row = next(r for r in oo.CASES if r[0] == name)
        unscaled = oo.make_case(name, row[1], {**row[2], "config_hmix_scaleWithMesh": False}, precision="r8")
        out = split_step.run_case(unscaled)
        for key in ("state/normalVelocity@2", "tracers/activeTracers@2"):
            assert oo.word_mismatches(out[key], reference[name][key]), (name, key)


def test_e2c_refusals():
    config = oo.cases("r8")[0]["config"]
    for knob, extra in (("config_mom_del2", {"config_use_mom_del2": True, "config_mom_del2": 0.0}),
                        ("config_mom_del4", {"config_use_mom_del4": True, "config_mom_del4": -1.0})):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, **extra})
    # off with a zero viscosity is E3SM's default, not a refusal
    split_step.check_config({**config, "config_use_mom_del4": False, "config_mom_del4": 0.0})


@pytest.mark.parametrize("name", E4A_CASES)
def test_each_e4a_case_is_word_exact_in_exact_mode(reference, name):
    """Plan E4a: split_explicit_ab2, every field the oracle writes back, word for word."""
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_e4a_cases_exercise_their_options(reference):
    base = reference["e3sm_split_defaults"]
    assert len(E4A_CASES) == 4
    for name in E4A_CASES:
        for key in ("state/normalVelocity@2", "state/layerThickness@2", "tracers/activeTracers@2"):
            assert oo.word_mismatches(reference[name][key], base[key]), (name, key)
    ab2, cold = reference["e3sm_ab2_defaults"], reference["e3sm_ab2_cold_start"]
    # a restart's step is AB2 (the old Coriolis term and, on the second
    # iteration, the tendency rewritten); a cold start's records them
    case = _case("e3sm_ab2_defaults")
    for key in ("diagnostics/normalVelocityTendOld", "diagnostics/CoriolisTermOld"):
        given = np.asarray(case["pools"]["diagnostics"][key.split("/")[1]])
        assert oo.word_mismatches(ab2[key], given), key
        assert oo.word_mismatches(cold[key], ab2[key]), key
    assert oo.word_mismatches(cold["state/normalBarotropicVelocity"], ab2["state/normalBarotropicVelocity"])
    # the filter drops the barotropic part of the cold start's velocity
    assert not np.asarray(reference["e3sm_ab2_cold_filter_upwind"]["state/normalBarotropicVelocity"]).any()


def test_e4a_refusals():
    config = oo.cases("r8")[0]["config"]
    for knob, extra in (
            ("config_vert_coord_movement", {"config_filter_btr_mode": True,
                                            "config_vert_coord_movement": "uniform_stretching"}),
            ("config_transport_tests_flow_id", {"config_transport_tests_flow_id": 1})):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, **extra})
    # AB2 takes the cold start, and the filter on fixed coordinates
    split_step.check_config({**config, "config_time_integrator": "split_explicit_ab2", "config_do_restart": False,
                             "config_filter_btr_mode": True, "config_vert_coord_movement": "fixed"})
    # AB2 needs to be told whether this is the run's first step
    with pytest.raises(TypeError, match="first_step"):
        split_step.split_step(dt=1.0, n_btr_subcycles=1, pools={"mesh": {}, "state": {}, "tracers": {},
                              "diagnostics": {}, "forcing": {}, "tend": {}, "tracersTend": {},
                              "tracersSurfaceFlux": {}, "verticalMesh": {}},
                              configs={**config, "config_time_integrator": "split_explicit_ab2"})


W04_CASES = ("e3sm_split_cold_start", "e3sm_split_cold_filter_upwind", "e3sm_split_ssh2",
             "e3sm_split_ssh2_upwind_gam3", "e3sm_ab2_ssh2_gam3")


@pytest.mark.parametrize("name", W04_CASES)
def test_each_w04_case_is_word_exact_in_exact_mode(reference, name):
    """split_explicit's cold start and the barotropic SSH corrector, every field, word for word."""
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_w04_cases_exercise_their_options(reference):
    base, ab2 = reference["e3sm_split_defaults"], reference["e3sm_ab2_defaults"]
    for name in W04_CASES:
        other = ab2 if "_ab2_" in name else base
        for key in ("state/normalVelocity@2", "state/ssh@2", "diagnostics/barotropicThicknessFlux"):
            assert oo.word_mismatches(reference[name][key], other[key]), (name, key)
    # the cold start splits the velocity the restart takes as given; the filter then drops the barotropic part
    cold = np.asarray(reference["e3sm_split_cold_start"]["state/normalBarotropicVelocity"])
    assert cold.any() and oo.word_mismatches(cold, base["state/normalBarotropicVelocity"])
    assert not np.asarray(reference["e3sm_split_cold_filter_upwind"]["state/normalBarotropicVelocity"]).any()


BULK_CASES = tuple(row[0] for row in oo.CASES if row[0].startswith("e3sm_bulk_"))


@pytest.mark.parametrize("name", BULK_CASES)
def test_each_bulk_forcing_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """The bulk surface forcing and the short-wave absorption, every field,
    word for word (the wind stress with the opt-in glibc 2.39 cos and sin)."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])


def test_bulk_forcing_cases_exercise_their_options(reference):
    bases = dict(zip(BULK_CASES, ("e3sm_split_defaults", "e3sm_ab2_defaults", "e3sm_si_jacobi_sbicg",
                                  "e3sm_rk4_defaults", "e3sm_split_defaults"), strict=True))
    for name, base in bases.items():
        case, ref = _case(name), reference[name]
        nc, config = case["dims"]["nCells"], case["config"]
        assert oo.word_mismatches(ref["tracers/activeTracers@2"], reference[base]["tracers/activeTracers@2"])
        surface = ref["tracersSurfaceFlux/activeTracersSurfaceFlux"][:nc]
        removed = ref["tracersSurfaceFlux/activeTracersSurfaceFluxRemoved"][:nc]
        assert (surface != 0).all(), name
        salt = int(case["pools"]["tracers"]["index_salinity"]) - 1
        # the limiter acts on some of the cells whose sea ice takes salt, and on no other
        limited = np.flatnonzero(removed[:, salt])
        assert 0 < len(limited) < len(removed[::7]) and not (limited % 7).any(), name
        assert not np.delete(removed, salt, axis=1).any(), name
        for field, knob in (("surfaceStress", "config_use_bulk_wind_stress"),
                            ("surfaceThicknessFlux", "config_use_bulk_thickness_flux"),
                            ("surfaceThicknessFluxRunoff", "config_use_bulk_thickness_flux")):
            assert np.asarray(ref[f"forcing/{field}"][:nc]).any() == config[knob], (name, field)
        if config["config_eke_correction_enable"]:
            eke = ref["forcing/ekeCorrection"][: case["dims"]["nEdges"]]
            assert 0 < np.count_nonzero(eke) < len(eke), name  # none where there is ice
    # the shortwave reaches the bottom of some columns
    assert reference["e3sm_bulk_jerlov"]["diagnostics/bottomLayerShortwaveTemperatureFlux"][:-1].max() > 0


@pytest.mark.parametrize("name", ("e3sm_bulk_jerlov", "e3sm_bulk_ab2_eke_ohlmann"))
def test_the_energy_fixer_leaves_the_whole_penetrating_flux_in_the_column(name):
    """The absorbed short wave summed over a column, plus the flux at its
    bottom, is the penetrating flux; the fixer puts the second in the first."""
    import cupy as cp
    from woof.hex.mpas_ocean_e3sm import forcing
    from woof.verify import mpas_ocean_stream as stream
    case = _case(name)
    dev = stream.on_device(oo.fields(case), case)
    nc, nl = case["dims"]["nCells"], case["dims"]["nVertLevels"]
    flux = np.random.RandomState(3).uniform(1.0e-6, 5.0e-5, nc + 1)
    dev["forcing"]["penetrativeTemperatureFlux"] = cp.asarray(flux)
    total = {}
    for fixer in (False, True):
        tend = cp.zeros((nc + 1, nl, 2))
        forcing.short_wave(mesh=dev["mesh"], layer_thickness=dev["state"]["layerThickness"], tend=tend,
                           index_temperature=1, diagnostics=dev["diagnostics"], forcing=dev["forcing"],
                           sw_forcing=dev["swForcing"], launch=split_step._launch,
                           configs={**case["config"], "config_enable_shortwave_energy_fixer": fixer})
        assert not cp.asnumpy(tend[..., 1]).any()
        total[fixer] = cp.asnumpy(tend[..., 0]).sum(axis=1)[:nc]
    bottom = cp.asnumpy(dev["diagnostics"]["bottomLayerShortwaveTemperatureFlux"])[:nc]
    assert bottom.max() > 1.0e-9
    np.testing.assert_allclose(total[False] + bottom, flux[:nc], rtol=1.0e-13)
    np.testing.assert_allclose(total[True], flux[:nc], rtol=1.0e-13)


def test_the_bulk_wind_stress_in_correct_mode(monkeypatch, reference):
    """Exact mode needs glibc's cos and sin; correct mode takes the correctly rounded ones, a last place apart."""
    from woof.hex.mpas_ice import rkind
    case = _case("e3sm_bulk_jerlov")
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    out = split_step.run_case(case, physics_mode="correct")
    np.testing.assert_allclose(out["forcing/surfaceStress"][:-1],
                               reference["e3sm_bulk_jerlov"]["forcing/surfaceStress"][:-1], rtol=1.0e-10, atol=1.0e-16)
    monkeypatch.setattr(rkind, "trig64", lambda: False)
    with pytest.raises(ConfigurationRefusal, match="WOOF_GLIBC239_LIBM64=1"):
        split_step.check_config({**case["config"], "config_physics_mode": "exact"})


def test_bulk_forcing_refusals(monkeypatch):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    from woof.hex.mpas_ocean_e3sm import forcing
    case = _case("e3sm_bulk_ab2_eke_ohlmann")
    config, pools = case["config"], case["pools"]
    for knob, value in (("config_sw_absorption_type", "other"), ("config_jerlov_water_type", 6)):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, "config_sw_absorption_type": "jerlov", knob: value})
    with pytest.raises(ConfigurationRefusal, match="bulk forcing"):
        split_step.check_config({**config, "config_use_activeTracers_surface_bulk_forcing": False})
    mesh = pools["mesh"]
    forcing.check_pools(pools=pools, configs=config)
    with pytest.raises(ConfigurationRefusal, match="third halo"):
        forcing.check_pools(pools={**pools, "mesh": {**mesh, "nEdgesArray": mesh["nEdgesArray"][:3]}}, configs=config)
    for pool, name in (("forcing", "windStressZonal"), ("forcing", "windSpeed10m"),
                       ("forcing", "icebergFreshWaterFlux"), ("forcing", "icebergHeatFlux"),
                       ("swForcing", "zenithAngle")):
        short = {**pools, pool: {k: v for k, v in pools[pool].items() if k != name}}
        with pytest.raises(ConfigurationRefusal, match=name):
            forcing.check_pools(pools=short, configs=config)
    # the step refuses on entry, its state untouched
    from woof.verify import mpas_ocean_stream as stream
    import cupy as cp
    dev = stream.on_device(oo.fields(case), case)
    dev["forcing"]["windStressZonal"] = None
    with pytest.raises(ConfigurationRefusal, match="windStressZonal"):
        split_step.split_step(dt=case["dt"], n_btr_subcycles=int(config["nBtrSubcycles"]), pools=dev, configs=config)
    for name in ("normalVelocity@2", "layerThickness@2"):
        assert not oo.word_mismatches(cp.asnumpy(dev["state"][name]), np.asarray(pools["state"][name]))


TRACER_FORCING_CASES = ("e3sm_restoring_split", "e3sm_restoring_ab2_monthly", "e3sm_decay_split",
                        "e3sm_ideal_age_split", "e3sm_ttd_split", "e3sm_tracer_forcings_si",
                        "e3sm_tracer_forcings_rk4")


@pytest.mark.parametrize("name", TRACER_FORCING_CASES)
def test_each_tracer_forcing_case_is_word_exact_in_exact_mode(reference, name):
    """The restorings, the exponential decay, the ideal age and the transit-time distribution, every field."""
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])


def test_tracer_forcing_cases_exercise_their_options(reference):
    key = "tracers/activeTracers@2"
    held = {"e3sm_restoring_ab2_monthly": "e3sm_ab2_defaults", "e3sm_tracer_forcings_si": "e3sm_si_jacobi_sbicg",
            "e3sm_tracer_forcings_rk4": "e3sm_rk4_defaults"}
    for name in TRACER_FORCING_CASES:
        base = reference[held.get(name, "e3sm_split_defaults")]
        for tracer in (0, 1):
            assert oo.word_mismatches(reference[name][key][..., tracer], base[key][..., tracer]), (name, tracer)
    # the salinity takes the constant piston velocity times the value, whatever its own piston velocity
    case = _case("e3sm_restoring_ab2_monthly")
    nc, fields = case["dims"]["nCells"], case["pools"]["tracersSurfaceRestoringFields"]
    flux = reference[case["name"]]["tracersSurfaceFlux/activeTracersSurfaceFlux"][:nc, 1]
    assert (flux == 3.0e-5 * fields["activeTracersSurfaceRestoringValue"][:nc, 1]).all()


def test_the_ideal_age_ages_one_second_a_second():
    """h per second on every level below the top, h times the mask on the top one, nothing below the bottom."""
    import cupy as cp
    from woof.hex.mpas_ocean_e3sm import forcing
    case = _case("e3sm_ideal_age_split")
    pools, m = case["pools"], case["pools"]["mesh"]
    nc, nl = case["dims"]["nCells"], case["dims"]["nVertLevels"]
    mask, h = pools["tracersIdealAgeFields"]["activeTracersIdealAgeMask"], pools["state"]["layerThickness"]
    tend = cp.zeros((nc + 1, nl, 2))
    forcing.tracer_forcings(
        mesh={**m, "minLevelCell": cp.asarray(m["minLevelCell"]), "maxLevelCell": cp.asarray(m["maxLevelCell"])},
        layer_thickness=cp.asarray(h), group=cp.zeros((nc + 1, nl, 2)), index_salinity=2, surface_flux=None,
        tend=tend, pools={"tracersIdealAgeFields": {"activeTracersIdealAgeMask": cp.asarray(mask)}},
        configs=case["config"], launch=split_step._launch)
    want = np.repeat(h[:nc, :, None], 2, axis=2) * (np.arange(nl)[None, :, None] < m["maxLevelCell"][:nc, None, None])
    want[:, 0] *= mask[:nc]
    assert mask[:nc].any() and not mask[:nc].all()
    assert (cp.asnumpy(tend)[:nc] == want).all()


def test_the_decay_takes_its_rate_in_correct_mode(reference):
    """woof_exponential_decay = 'rate': exact mode's words change, and only
    through the key (E3SM decays at exp(-rate) a second)."""
    case = _case("e3sm_decay_split")
    ref, key = reference[case["name"]], "tracersTend/activeTracersTend"
    rated = {**case, "config": {**case["config"], "woof_exponential_decay": "rate"}}
    assert oo.word_mismatches(split_step.run_case(rated)[key], ref[key])
    # at 1e-9 a second both tracers keep the undecayed step's tendency but for rounding-sized h*tracer*rate;
    # E3SM takes about h*tracer a second
    slow = {"activeTracersExponentialDecayRate": np.full(2, 1.0e-9)}
    rated["pools"] = {**case["pools"], "tracersExponentialDecayFields": slow}
    out, base = split_step.run_case(rated)[key][:-1], reference["e3sm_split_defaults"][key][:-1]
    assert 0 < np.abs(out - base).max() < 1.0e-4 < 1.0 < np.abs(ref[key][:-1] - base).max()


def test_the_decay_correction_is_the_correct_mode_default_and_checked_on_entry():
    from woof.hex.mpas_ocean import tend_tracer_v842
    from woof.hex.mpas_ocean_e3sm import forcing
    case = _case("e3sm_decay_split")
    exact, correct = ({**case["config"], "config_physics_mode": mode} for mode in ("exact", "correct"))
    assert not tend_tracer_v842.exponential_decay_rate(exact)
    assert tend_tracer_v842.exponential_decay_rate(correct)
    with pytest.raises(ConfigurationRefusal, match="woof_exponential_decay"):
        forcing.check_pools(pools=case["pools"], configs={**exact, "woof_exponential_decay": "exp"})


def test_a_tracer_forcing_without_its_fields_is_refused():
    from woof.hex.mpas_ocean_e3sm import forcing
    case = _case("e3sm_tracer_forcings_rk4")
    forcing.check_pools(pools=case["pools"], configs=case["config"])
    for ending, (subpool, names) in forcing.TRACER_FORCINGS.items():
        for short in ({}, {"activeTracers" + names[0]: None}):
            with pytest.raises(ConfigurationRefusal, match=f"config_use_activeTracers_{ending}"):
                forcing.check_pools(pools={**case["pools"], subpool: short}, configs=case["config"])


CVMIX_CASES = tuple(row[0] for row in oo.CASES if row[0].startswith("e3sm_cvmix_"))


@pytest.mark.parametrize("name", CVMIX_CASES)
def test_each_cvmix_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """CVMix's background, shear mixing, convection and KPP, every field, in every integrator."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")  # the bulk wind stress's cos and sin
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])


def test_cvmix_cases_exercise_their_options(reference):
    assert len(CVMIX_CASES) == 8
    for name in CVMIX_CASES:
        case, ref = _case(name), reference[name]
        nc, bottom = case["dims"]["nCells"], case["pools"]["mesh"]["maxLevelCell"]
        assert ref["diagnostics/vertDiffTopOfCell"][:nc].max() > 0, name
        if name == "e3sm_cvmix_no_kpp":
            continue
        forcing = ref["diagnostics/surfaceBuoyancyForcing"][:nc]
        assert forcing.min() < 0 < forcing.max(), name
        index = np.floor(ref["diagnostics/indexBoundaryLayerDepth"][:nc])
        assert index.min() == 1 and (index == bottom[:nc]).any(), name
        flux = ref["diagnostics/vertNonLocalFlux"][:nc, :, 0].any(axis=1)  # none if stable, or one layer deep
        assert flux.any() and not flux[(forcing > 0) | (index == 1)].any(), name
    # the limits under stable forcing: the Ekman depth and the Monin-Obukhov length both act somewhere
    case, key = _case("e3sm_cvmix_kpp_ab2_match_both"), "diagnostics/boundaryLayerDepth"
    for knob in ("config_cvmix_kpp_EkmanOBL", "config_cvmix_kpp_MonObOBL"):
        out = split_step.run_case({**case, "config": {**case["config"], knob: False}})
        assert oo.word_mismatches(out[key], reference[case["name"]][key]), knob


def test_cvmix_pools_are_checked_on_entry():
    from woof.hex.mpas_ocean_e3sm import cvmix
    case = _case("e3sm_cvmix_kpp_split")
    pools, config = case["pools"], case["config"]
    mesh, d = pools["mesh"], pools["diagnostics"]
    cvmix.check_pools(pools=pools, configs=config)
    empty = np.array(mesh["maxLevelCell"])
    empty[0] = 0
    for bad, match in (({"nCellsArray": mesh["nCellsArray"][:2]}, "second halo"),
                       ({"maxLevelCell": empty}, "maxLevelCell < 1")):
        with pytest.raises(ConfigurationRefusal, match=match):
            cvmix.check_pools(pools={**pools, "mesh": {**mesh, **bad}}, configs=config)
    short = {**pools, "diagnostics": {k: v for k, v in d.items() if k != "boundaryLayerDepthSmooth"}}
    off = {**config, "config_use_cvmix_kpp": False, "config_cvmix_use_BLD_smoothing": False}
    cvmix.check_pools(pools=short, configs=off)
    for configs, match in ((config, "config_use_cvmix_kpp"),
                           ({**off, "config_cvmix_use_BLD_smoothing": True}, "config_cvmix_use_BLD_smoothing")):
        with pytest.raises(ConfigurationRefusal, match=match):
            cvmix.check_pools(pools=short, configs=configs)


def test_padded_cvmix_strings_are_the_same_options(monkeypatch, reference):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    for name in ("e3sm_cvmix_kpp_ab2_match_both", "e3sm_cvmix_kpp_linear"):
        case = _case(name)
        padded = {k: v + "  " if k.startswith("config_cvmix") and isinstance(v, str) else v
                  for k, v in case["config"].items()}
        assert padded != case["config"]
        assert not _mismatches(split_step.run_case({**case, "config": padded}), reference[name])


def test_the_implicit_non_local_flux_is_kpps_alone(monkeypatch, reference):
    """The knob without KPP reads neither the flux nor its surface part."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = _case("e3sm_split_defaults")
    knob = {"config_cvmix_kpp_nonlocal_with_implicit_mix": True}
    assert not _mismatches(split_step.run_case({**case, "config": {**case["config"], **knob}}),
                           reference["e3sm_split_defaults"])


@pytest.mark.parametrize("name, old, new", (
    ("e3sm_cvmix_kpp_ab2_match_both", "if (above < 0.0) above = 0.0;", ""),
    ("e3sm_cvmix_kpp_ab2_match_both", "bforce > 0.0)", "true)"),
    ("e3sm_cvmix_kpp_ab2_match_both", "M(copysign(1.0, x), A(", "M(1.0, A("),
    ("e3sm_cvmix_kpp_si_parabolic", "nlshape[5] = {0.0, 1.0,", "nlshape[5] = {0.0, 0.0,"),
    ("e3sm_cvmix_kpp_split", "(int)ceil(indexBoundaryLayerDepth", "(int)(indexBoundaryLayerDepth"),
    ("e3sm_cvmix_kpp_split", "A(M(du, du), M(dv, dv))", "M(du, du)"),
    ("e3sm_cvmix_kpp_deep_ice", "if (bld > fabs(zt[mlc])) bld = fabs(zt[mlc]);", ""),
    ("e3sm_cvmix_kpp_linear", "surfaceThicknessFluxRunoff[c]", "surfaceThicknessFlux[c]")))
def test_a_mutated_cvmix_kernel_is_caught(monkeypatch, reference, name, old, new):
    from woof.hex.mpas_ocean_e3sm import cvmix
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    source = cvmix.module_source()
    assert source.count(old) == 1
    monkeypatch.setattr(cvmix, "module_source", lambda: source.replace(old, new))
    cvmix._module_on.cache_clear()
    try:
        assert _mismatches(split_step.run_case(_case(name)), reference[name])
    finally:
        cvmix._module_on.cache_clear()


LATITUDE_CASES = tuple(row[0] for row in oo.CASES if row[0].startswith("e3sm_latitude_background_"))


@pytest.mark.parametrize("name", LATITUDE_CASES)
def test_the_latitude_dependent_background_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")  # the bulk wind stress's cos and sin
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])


def test_the_latitude_dependent_background_tapers_off(reference):
    case, ref = _case("e3sm_latitude_background_rk4"), reference["e3sm_latitude_background_rk4"]
    nc, config, mesh = case["dims"]["nCells"], case["config"], case["pools"]["mesh"]
    lat = np.degrees(mesh["latCell"][:nc])
    top, limit = config["config_cvmix_background_diffusion"], config["config_cvmix_background_diffusion_max_latitude"]
    diff = np.array([ref["diagnostics/vertDiffTopOfCell"][c, 1] for c in range(nc)])
    deep = mesh["maxLevelCell"][:nc] > 1
    assert (diff[(lat > limit) & deep] == 0).all() and (lat > limit).any()
    np.testing.assert_allclose(diff[(lat < limit - 30) & deep], top, rtol=1e-10)  # 1 - tanh(13) is 1e-11
    taper = (diff > 0.02 * top) & (diff < 0.98 * top)
    assert taper.any() and (np.abs(lat[taper] - (limit - 4)) < 4).all()


@pytest.mark.parametrize("old, new", (("S(maxLatitude, M(2.0, width))", "S(maxLatitude, width)"),
                                      ("lat < maxLatitude", "true"), ("M(latCell[c], 180.0)", "M(latCell[c], 179.0)")))
def test_a_mutated_latitude_background_is_caught(monkeypatch, reference, old, new):
    from woof.hex.mpas_ocean_e3sm import cvmix
    source, name = cvmix.module_source(), "e3sm_latitude_background_rk4"
    assert source.count(old) == 1
    monkeypatch.setattr(cvmix, "module_source", lambda: source.replace(old, new))
    cvmix._module_on.cache_clear()
    try:
        assert _mismatches(split_step.run_case(_case(name)), reference[name])
    finally:
        cvmix._module_on.cache_clear()


THEORY_WAVE_CASES, ACTIVE_WAVE_CASES = (tuple(row[0] for row in oo.CASES if row[0].startswith(f"e3sm_{waves}_wave_"))
                                        for waves in ("theory", "active"))


@pytest.mark.parametrize("name", THEORY_WAVE_CASES + ACTIVE_WAVE_CASES)
def test_langmuir_turbulence_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """The theory wave and a wave model's with each mixing and entrainment option, every field, word for word."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    out, ref = split_step.run_case(_case(name)), dict(reference[name])
    if name == "e3sm_theory_wave_lf17_ab2":  # the calm cells' NaNs: a NaN's payload is the processor's
        ri = "diagnostics/bulkRichardsonNumber"
        got, want = out[ri], ref.pop(ri)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        assert not oo.word_mismatches(np.where(np.isnan(got), 0.0, got), np.where(np.isnan(want), 0.0, want))
    assert not _mismatches(out, ref)


def test_the_wave_cases_exercise_their_options(monkeypatch, reference):
    """Each option moves the step, and the cells cover waves, no wind, ice and land ice."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert len(THEORY_WAVE_CASES) == 4
    knobs = ("config_cvmix_kpp_langmuir_mixing_opt", "config_cvmix_kpp_langmuir_entrainment_opt")
    seen = {knob: set() for knob in knobs}
    for name in THEORY_WAVE_CASES:
        case, ref = _case(name), reference[name]
        for knob in knobs:
            value = case["config"].get(knob, "NONE")
            seen[knob].add(value)
            if value != "NONE":
                off = split_step.run_case({**case, "config": {**case["config"], knob: "NONE"}})
                assert (off["diagnostics/vertDiffTopOfCell"] != ref["diagnostics/vertDiffTopOfCell"]).sum() > 5, knob
        if not case["config"].get("config_use_cvmix_fixed_boundary_layer"):
            number, ice = ref["forcing/langmuirNumber"][:-1], case["pools"]["forcing"]["iceFraction"][:-1]
            assert (number[ice >= 0.05] == 1e10).all() and (ice >= 0.05).any()
            assert ((number > 0.05) & (number < 2)).any() and ((number > 1e5) & (number < 1e9)).any()
    assert seen[knobs[0]] == {"LWF16", "RWHGK16"} and seen[knobs[1]] == {"NONE", "LWF16", "LF17", "RWHGK16"}
    shelf = _case("e3sm_theory_wave_rwhgk16_split")["pools"]["forcing"]
    covered = (shelf["landIceMask"][:-1] == 1) & (shelf["iceFraction"][:-1] < 0.05)
    assert covered.any()
    assert (reference["e3sm_theory_wave_rwhgk16_split"]["forcing/langmuirNumber"][:-1][covered] == 1e10).all()


@pytest.mark.parametrize("old, new, name", (
    ("if (stage == 1) return depth;", "return depth;", "e3sm_theory_wave_lwf16_split"),
    ("M(CV_LA4, M(x, x))", "0.0", "e3sm_theory_wave_lwf16_split"),
    ("0x1.2f684cp-3", "0x1.2f684bda12f68p-3", "e3sm_theory_wave_rwhgk16_split"),
    ("glibc_pow(langmuirNumber[iCell], -2.0)", "0.0", "e3sm_theory_wave_lf17_ab2")))
def test_a_mutated_theory_wave_is_caught(monkeypatch, reference, old, new, name):
    from woof.hex.mpas_ocean_e3sm import cvmix
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    source = cvmix.module_source()
    assert source.count(old) == 1
    monkeypatch.setattr(cvmix, "module_source", lambda: source.replace(old, new))
    cvmix._module_on.cache_clear()
    try:
        assert _mismatches(split_step.run_case(_case(name)), reference[name])
    finally:
        cvmix._module_on.cache_clear()


def test_a_calm_cell_has_no_waves_in_correct_mode(monkeypatch, reference):
    """Correction woof_e3sm_langmuir_calm: E3SM's Richardson numbers are not numbers without friction velocity."""
    from woof.hex.mpas_ocean_e3sm import cvmix
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert cvmix.calm_has_no_waves({"config_physics_mode": "correct"})
    assert not cvmix.calm_has_no_waves({"config_physics_mode": "exact"})
    name, number = "diagnostics/bulkRichardsonNumber", "forcing/langmuirNumber"
    case, ref = _case("e3sm_theory_wave_lf17_ab2"), reference["e3sm_theory_wave_lf17_ab2"]
    calm = ref["diagnostics/surfaceFrictionVelocity"][:-1] == 0
    assert np.isnan(ref[name][:-1][calm]).any(axis=1).all() and calm.sum() == 2
    out = split_step.run_case({**case, "config": {**case["config"], "woof_e3sm_langmuir_calm": "no waves"}})
    assert np.isfinite(out[name][:-1]).all() and (out[number][:-1][calm] == 1e10).all()
    np.testing.assert_array_equal(out[name][:-1][~calm], ref[name][:-1][~calm])
    depth = "diagnostics/boundaryLayerDepth"
    assert (out[depth][:-1][calm] < ref[depth][:-1][calm] - 5).all()


@pytest.mark.parametrize("old, new, name", (
    ("cv_powi(M(5.4, number), -4)", "0.0", "e3sm_active_wave_lwf16_split"),
    ("M(4.0, cv_max(significantWaveHeight[c], 1e-10))", "4e-10", "e3sm_active_wave_4_land_ice"),
    ("g239::g239_cos(S(theta, alpha))", "g239::g239_cos(theta)", "e3sm_active_wave_3_rk4")))
def test_a_mutated_active_wave_is_caught(monkeypatch, reference, old, new, name):
    from woof.hex.mpas_ocean_e3sm import cvmix
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    plain, waves = cvmix.module_source(), cvmix.module_source("glibc239")
    assert waves.count(old) == 1
    monkeypatch.setattr(cvmix, "module_source", lambda trig="": waves.replace(old, new) if trig else plain)
    cvmix._module_on.cache_clear()
    try:
        assert _mismatches(split_step.run_case(_case(name)), reference[name])
    finally:
        cvmix._module_on.cache_clear()


def test_the_active_wave_cases_cover_their_formulas(reference):
    """3, 4 and 6 partitions; waves across and against the wind, higher than the boundary layer allows, and none."""
    partitions = {_case(name)["config"].get("config_n_stokes_drift_wavenumber_partitions", 6) for name in ACTIVE_WAVE_CASES}
    assert partitions == {3, 4, 6}
    case, ref = _case("e3sm_active_wave_lwf16_split"), reference["e3sm_active_wave_lwf16_split"]
    f, nc = case["pools"]["forcing"], case["dims"]["nCells"]
    zonal, meridional = f["stokesDriftZonalWavenumber"][:nc], f["stokesDriftMeridionalWavenumber"][:nc]
    wind = zonal.sum(1) * f["windStressZonal"][:nc] + meridional.sum(1) * f["windStressMeridional"][:nc]
    assert (wind < 0).any() and (wind > 0).any() and (zonal == 0).all(axis=1).any()
    shallow = ref["diagnostics/boundaryLayerDepth"][:nc] < 4 * f["significantWaveHeight"][:nc]
    assert shallow.any() and not shallow.all()
    np.testing.assert_allclose(ref["forcing/stokesDriftSurfaceZonal"][:nc], zonal.sum(1), atol=1e-15)


def test_an_active_wave_over_a_calm_cell(monkeypatch):
    """Without friction velocity E3SM's enhancement is infinite; correction woof_e3sm_langmuir_calm has none.
    The correct-mode functions (no LGPL code) stay within rounding of glibc's."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case, field = _case("e3sm_active_wave_lwf16_split"), "diagnostics/vertDiffTopOfCell"
    forcing = {k: np.array(v) if k in ("windStressZonal", "windStressMeridional", "iceFraction") else v
               for k, v in case["pools"]["forcing"].items()}
    for name in ("windStressZonal", "windStressMeridional", "iceFraction"):
        forcing[name][4] = 0.0
    case = {**case, "pools": {**case["pools"], "forcing": forcing}}
    nc = case["dims"]["nCells"]
    assert np.isinf(split_step.run_case(case)[field][:nc]).any()
    fixed = {**case, "config": {**case["config"], "woof_e3sm_langmuir_calm": "no waves"}}
    out = split_step.run_case(fixed)
    assert np.isfinite(out[field][:nc]).all() and np.isfinite(out["tracers/activeTracers@2"][:nc]).all()
    from woof.hex.mpas_ocean_e3sm import cvmix
    monkeypatch.setattr(cvmix, "trig_kind", lambda configs: "cr")
    near = split_step.run_case(fixed)
    np.testing.assert_allclose(near[field][:nc], out[field][:nc], rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(near["forcing/langmuirNumber"][:nc], out["forcing/langmuirNumber"][:nc], rtol=1e-13)


def test_active_wave_refusals(monkeypatch):
    from woof.hex.mpas_ocean_e3sm import cvmix
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    case = _case("e3sm_active_wave_lwf16_split")
    config = case["config"]
    with pytest.raises(ConfigurationRefusal, match="WOOF_GLIBC239_LIBM64"):
        cvmix.check_config({**config, "config_physics_mode": "exact"})
    correct = {**config, "config_physics_mode": "correct"}
    cvmix.check_config(correct)
    assert cvmix.trig_kind(correct) == "cr" and "LGPL-2.1-or-later" not in cvmix.module_source("cr")
    with pytest.raises(ConfigurationRefusal, match="E3SM stops without config_use_active_wave"):
        cvmix.check_config({**correct, "config_use_active_wave": False})
    with pytest.raises(ConfigurationRefusal, match="not a number of partitions"):
        cvmix.check_config({**correct, "config_n_stokes_drift_wavenumber_partitions": 5})
    with pytest.raises(ConfigurationRefusal, match="one column per partition"):
        cvmix.check_pools(pools=case["pools"], configs={**correct, "config_n_stokes_drift_wavenumber_partitions": 4})
    pools = {**case["pools"], "forcing": {**case["pools"]["forcing"], "significantWaveHeight": None}}
    with pytest.raises(ConfigurationRefusal, match="significantWaveHeight"):
        cvmix.check_pools(pools=pools, configs=correct)
def test_waves_need_a_boundary_layer_to_start_from():
    from woof.hex.mpas_ocean_e3sm import cvmix
    case = _case("e3sm_theory_wave_lwf16_split")
    cvmix.check_pools(pools=case["pools"], configs=case["config"])
    depth = np.array(case["pools"]["diagnostics"]["boundaryLayerDepth"])
    depth[2] = 0.0
    pools = {**case["pools"], "diagnostics": {**case["pools"]["diagnostics"], "boundaryLayerDepth": depth}}
    with pytest.raises(ConfigurationRefusal, match="half the top layer on a cold start"):
        cvmix.check_pools(pools=pools, configs=case["config"])


def test_langmuir_options_need_waves():
    config = {**_case("e3sm_cvmix_kpp_split")["config"], "config_physics_mode": "exact"}
    for knob, value in (("config_cvmix_kpp_langmuir_mixing_opt", "LWF16"),
                        ("config_cvmix_kpp_langmuir_entrainment_opt", "LF17")):
        with pytest.raises(ConfigurationRefusal, match="undefined without waves"):
            split_step.check_config({**config, knob: value})
        with pytest.raises(ConfigurationRefusal, match="not an option"):
            split_step.check_config({**config, "config_cvmix_kpp_use_theory_wave": True, knob: "other"})
    from woof.hex.mpas_ocean_e3sm import cvmix
    case = _case("e3sm_theory_wave_lwf16_split")
    pools = {**case["pools"], "forcing": {**case["pools"]["forcing"], "windSpeed10m": None}}
    with pytest.raises(ConfigurationRefusal, match="windSpeed10m"):
        cvmix.check_pools(pools=pools, configs=case["config"])


def test_pp_shear_leaves_no_negative_diffusivity_in_correct_mode(monkeypatch, reference):
    """Correction woof_e3sm_pp_background: E3SM takes out of PP's shear mixing a background it never had."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = _case("e3sm_latitude_background_split")
    nc, field = case["dims"]["nCells"], "diagnostics/vertDiffTopOfCell"
    assert reference[case["name"]][field][:nc].min() == -case["config"]["config_cvmix_background_diffusion"]
    from woof.hex.mpas_ocean_e3sm import cvmix
    assert cvmix.keeps_pp_background({"config_physics_mode": "correct"})
    assert not cvmix.keeps_pp_background({"config_physics_mode": "exact"})
    kept = split_step.run_case({**case, "config": {**case["config"], "woof_e3sm_pp_background": "keep"}})
    assert kept[field][:nc].min() == 0.0
    # below the boundary layer the step differs from E3SM's by what E3SM took out, and by nothing else
    ref, config = reference[case["name"]], case["config"]
    bottom, index = case["pools"]["mesh"]["maxLevelCell"], np.ceil(ref["diagnostics/indexBoundaryLayerDepth"])
    below = [(c, k) for c in range(nc) for k in range(int(index[c]) + 1, int(bottom[c]))]
    assert len(below) > 40
    at = tuple(np.array(below).T)
    for name, knob in ((field, "config_cvmix_background_diffusion"),
                       ("diagnostics/vertViscTopOfCell", "config_cvmix_background_viscosity")):
        np.testing.assert_allclose((kept[name] - ref[name])[at], config[knob], rtol=1e-10, err_msg=name)


@pytest.mark.parametrize("scheme", ("constant", "BryanLewis", "latitude-dependent"))
def test_no_background_goes_negative_under_weak_pp_shear_in_correct_mode(scheme):
    """A background of 1e-4 m2/s, larger than Bryan and Lewis's least, over next to no shear mixing."""
    case, field = _case("e3sm_cvmix_no_kpp"), "diagnostics/vertDiffTopOfCell"
    config = {**case["config"], "config_cvmix_background_scheme": scheme, "config_cvmix_background_diffusion": 1.0e-4,
              "config_cvmix_shear_PP_nu_zero": 1.0e-9, "config_use_cvmix_convection": False}
    nc, bottom = case["dims"]["nCells"], case["pools"]["mesh"]["maxLevelCell"]
    inside = np.arange(case["dims"]["nVertLevels"] + 1)[None] < bottom[:nc, None]
    inside[:, 0] = False  # no flux through the surface
    e3sm, correct = (split_step.run_case({**case, "config": config}, physics_mode=mode)[field][:nc][inside]
                     for mode in ("exact", "correct"))
    assert correct.min() >= 0.0
    if scheme == "constant":  # gone in E3SM, kept here
        assert np.abs(e3sm).max() < 1.1e-9 and correct.min() >= 1.0e-4
    else:
        assert e3sm.min() < -1.0e-5
    if scheme == "BryanLewis":
        assert correct.min() > 8.0e-5 - 1.05e-4 / 2


def test_the_non_local_flux_keeps_the_column_total():
    """KPP's explicit non-local flux moves heat and salt down the column and adds none."""
    import cupy as cp
    from woof.hex.mpas_ocean_e3sm import cvmix
    case = _case("e3sm_cvmix_kpp_split")
    pools, (nc, nl) = case["pools"], (case["dims"]["nCells"], case["dims"]["nVertLevels"])
    tend = cp.zeros((nc + 1, nl, 2))
    cvmix.nonlocal_tend(
        mesh={**pools["mesh"], "maxLevelCell": cp.asarray(pools["mesh"]["maxLevelCell"])}, tend=tend,
        tracers_surface_flux={"nonLocalSurfaceTracerFlux": cp.asarray(
            pools["tracersSurfaceFlux"]["nonLocalSurfaceTracerFlux"])},
        diagnostics={"vertNonLocalFlux": cp.asarray(pools["diagnostics"]["vertNonLocalFlux"])}, configs=case["config"])
    out = cp.asnumpy(tend)[:nc]
    assert np.abs(out).max() > 1.0e-6
    np.testing.assert_allclose(out.sum(axis=1), 0.0, atol=1.0e-18)


def test_kpp_reads_the_steps_own_tracers_in_correct_mode(reference):
    """woof_kpp_surface_flux_time_level: E3SM's surface fluxes take time level 1's tracers."""
    from woof.hex.mpas_ocean import tend_tracer_v842
    case = _case("e3sm_cvmix_kpp_split")
    correct = {**case["config"], "config_physics_mode": "correct"}
    assert tend_tracer_v842.kpp_surface_flux_current_level(correct)
    key, ref = "tracersSurfaceFlux/nonLocalSurfaceTracerFlux", reference[case["name"]]
    out = split_step.run_case({**case, "config": {**case["config"], "woof_kpp_surface_flux_time_level": "current"}})
    nc = case["dims"]["nCells"]
    assert oo.word_mismatches(out[key], ref[key])
    difference = np.abs(out[key] - ref[key])[:nc]
    assert difference.max() < 0.01 * np.abs(ref[key][:nc]).max()


def test_cvmix_refusals(monkeypatch):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    from woof.hex.mpas_ocean_e3sm import cvmix
    case = _case("e3sm_cvmix_kpp_split")
    config, pools = case["config"], case["pools"]
    split_step.check_config(config)
    for knob, value in (("woof_e3sm_pp_background", "other"), ("config_cvmix_background_scheme", "other"),
                        ("config_cvmix_shear_mixing_scheme", "pp"), ("config_cvmix_convective_basedOnBVF", False),
                        ("woof_e3sm_langmuir_calm", "other"), ("config_cvmix_kpp_use_active_wave", True),
                        ("config_cvmix_kpp_langmuir_mixing_opt", "LWF16"),
                        ("config_cvmix_kpp_langmuir_entrainment_opt", "LF17"),
                        ("config_cvmix_kpp_use_enhanced_diff", False), ("config_cvmix_kpp_matching", "MatchGradient"),
                        ("config_cvmix_kpp_interpolationOMLType", "LMD94"),
                        ("config_cvmix_kpp_surface_layer_extent", 0.0), ("woof_kpp_surface_flux_time_level", "2")):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, knob: value})
    with pytest.raises(ConfigurationRefusal, match="config_use_cvmix_kpp"):
        split_step.check_config({**config, "config_use_cvmix": False})
    with pytest.raises(ConfigurationRefusal, match="needs a background"):
        split_step.check_config({**config, "config_cvmix_shear_mixing_scheme": "PP",
                                 "config_cvmix_background_scheme": "none"})
    # E3SM only initialises these two: exact mode runs on, correct mode says so
    for knob in ("config_use_cvmix_tidal_mixing", "config_use_cvmix_double_diffusion"):
        split_step.check_config({**config, "config_physics_mode": "exact", knob: True})
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, "config_physics_mode": "correct", knob: True})
    cvmix.check_pools(pools=pools, configs=config)
    for pool, names in cvmix.KPP_FIELDS.items():
        with pytest.raises(ConfigurationRefusal, match=names[0]):
            cvmix.check_pools(pools={**pools, pool: {**pools[pool], names[0]: None}}, configs=config)


LAND_ICE_CASES = tuple(row[0] for row in oo.CASES if row[0].startswith(("e3sm_landice_", "e3sm_runoff_")))


@pytest.mark.parametrize("name", LAND_ICE_CASES)
def test_each_land_ice_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """Land-ice fluxes and subglacial runoff, every field, word for word."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])


def test_land_ice_cases_exercise_their_options(reference):
    assert len(LAND_ICE_CASES) == 10
    for name in LAND_ICE_CASES:
        case, ref = _case(name), reference[name]
        nc, config, f = case["dims"]["nCells"], case["config"], case["pools"]["forcing"]
        mode, runoff = config["config_land_ice_flux_mode"], config["config_subglacial_runoff_mode"] == "data"
        if mode != "off":
            covered, floating = f["landIceMask"][:nc] == 1, f["landIceFloatingMask"][:nc] == 1
            assert 0 < np.count_nonzero(covered & ~floating) and 0 < np.count_nonzero(~covered), name
            draft = ref["diagnostics/landIceDraftForSsh"][:nc]
            assert (draft[covered] < 0).all() and not draft[~covered].any(), name
            given = config["config_land_ice_draft_mode"] == "data"
            assert np.array_equal(draft, f["landIceDraft"][:nc]) == given, name
        if mode in ("standalone", "data"):
            flux = ref["forcing/landIceFreshwaterFlux"][:nc][floating]
            if name == "e3sm_landice_isomip_rk4":  # E3SM's freezing point there, at S = T, is near 0 C: all freezes
                assert flux.max() < 0
            else:
                assert flux.max() > 0 > flux.min(), name  # some of it melts, some freezes
        if runoff:
            fraction = ref["forcing/fractionAbsorbedSubglacialRunoff"][:nc]
            at = config["config_sgr_flux_vertical_location"]
            deep = np.flatnonzero(case["pools"]["mesh"]["maxLevelCell"][:nc] > 2)
            last = case["pools"]["mesh"]["maxLevelCell"][deep] - 1
            assert ref["forcing/surfaceThicknessFluxSubglacialRunoff"][:nc].any(), name
            if at == "uniform":
                h = np.asarray(case["pools"]["state"]["layerThickness"])
                np.testing.assert_allclose(fraction[deep, 0] * h[deep, last], fraction[deep, last] * h[deep, 0],
                                           rtol=1.0e-12)
            else:
                assert (fraction[deep, 0 if at == "top" else last] > 0).all(), name


def _land_ice_run(name, **config):
    case = _case(name)
    return case, split_step.run_case(dict(case, config={**case["config"], **config}))


@pytest.mark.parametrize("name, config, moved", (
    ("e3sm_landice_jenkins_split", {"config_land_ice_flux_tidal_Jourdain_A0": 0.0}, "forcing/landIceHeatFlux"),
    ("e3sm_landice_jenkins_split", {"config_land_ice_flux_boundaryLayerNeighborWeight": 0.0}, "forcing/landIceHeatFlux"),
    ("e3sm_landice_advdiff_ab2", {"config_land_ice_flux_useHollandJenkinsAdvDiff": False}, "forcing/landIceHeatFlux"),
    ("e3sm_landice_isomip_rk4", {"config_use_implicit_top_drag": False}, "state/normalVelocity@2"),
    ("e3sm_landice_coupled_si", {"config_land_ice_flux_mode": "off"}, "state/normalVelocity@2"),
    ("e3sm_landice_data_split", {"config_land_ice_flux_mode": "off"}, "tracers/activeTracers@2"),
    ("e3sm_landice_pressure_ab2", {"config_use_implicit_top_drag": False}, "state/normalVelocity@2"),
    ("e3sm_landice_pressure_ab2", {"config_land_ice_flux_mode": "off"}, "diagnostics/dThreshMLD"),
    ("e3sm_runoff_unmixed_kpp_si", {"config_use_sgr_opt_kpp": True},
     "tracersSurfaceFlux/nonLocalSurfaceTracerFlux")))
def test_each_land_ice_option_moves_its_field(monkeypatch, reference, name, config, moved):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    _, out = _land_ice_run(name, **config)
    assert oo.word_mismatches(out[moved], reference[name][moved])


@pytest.mark.parametrize("where", ("top", "uniform", "bottom"))
def test_the_subglacial_runoff_puts_its_whole_flux_in_the_column(where):
    """Thickness and tracers: a column's tendency sums to the flux, whatever the fractions leave."""
    from woof.hex.mpas_ocean_e3sm import land_ice
    from woof.verify import mpas_ocean_stream as stream
    import cupy as cp
    case = _case("e3sm_runoff_top_kpp_rk4")
    dev = stream.on_device(oo.fields(case), case)
    mesh, f, flux = dev["mesh"], dev["forcing"], dev["tracersSurfaceFlux"]
    configs = {**case["config"], "config_sgr_flux_vertical_location": where, "config_physics_mode": "correct"}
    land_ice.attenuation(mesh=mesh, diagnostics=dev["diagnostics"], configs=configs)
    land_ice.pre_step(dt=case["dt"], mesh=mesh, state=dev["state"], diagnostics=dev["diagnostics"], forcing=f,
                      configs=configs)
    land_ice.runoff_thickness_flux(mesh=mesh, forcing=f, configs=configs)
    land_ice.runoff_tracer_flux(mesh=mesh, forcing=f, tracers_surface_flux=flux, configs=configs)
    h, tr = cp.zeros_like(dev["state"]["layerThickness"]), cp.zeros_like(dev["tracers"]["activeTracers"])
    land_ice.runoff_thickness_tend(mesh=mesh, forcing=f, tend=h, configs=configs)
    land_ice.runoff_tracer_tend(mesh=mesh, forcing=f, tracers_surface_flux=flux, tend=tr, configs=configs)
    n = int(mesh["nCellsArray"][0])
    want_h = cp.asnumpy(f["surfaceThicknessFluxSubglacialRunoff"])[:n]
    want_t = cp.asnumpy(flux["activeTracersSurfaceFluxSubglacialRunoff"])[:n]
    assert want_h.any() and want_t.any(axis=0).all()
    np.testing.assert_allclose(cp.asnumpy(h)[:n].sum(axis=1), want_h, rtol=1.0e-13)
    np.testing.assert_allclose(cp.asnumpy(tr)[:n].sum(axis=1), want_t, rtol=1.0e-13)
    below = np.arange(h.shape[1])[None, :] >= cp.asnumpy(mesh["maxLevelCell"])[:n, None]
    assert not cp.asnumpy(h)[:n][below].any()


def test_v842s_land_ice_corrections_apply_to_e3sm(monkeypatch):
    """In correct mode the ISOMIP freezing point takes the boundary layer's
    salinity and the Holland and Jenkins transfer velocity its friction
    velocity: E3SM carries both of v8.4.2's lines."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = _case("e3sm_landice_isomip_rk4")
    f, c = case["pools"]["forcing"], case["config"]
    out = split_step.run_case(case, physics_mode="correct")
    floating = f["landIceFloatingMask"][:-1] == 1
    p, layer = f["landIcePressure"][:-1][floating], out["diagnostics/landIceBoundaryLayerTracers"]
    face = out["forcing/landIceInterfaceTracers"][:-1][floating, 0]
    c0, cs, cp_, cps = (c[f"config_land_ice_cavity_freezing_temperature_coeff_{n}"] for n in ("0", "S", "p", "pS"))
    # the ocean's salinity here is 30 and more, its temperature never: only the first is this cold
    assert (face < c0 + cs * 25.0 + cp_ * p + cps * p * 25.0).all() and np.isfinite(layer).all()
    exact = split_step.run_case(case)["forcing/landIceInterfaceTracers"][:-1][floating, 0]
    assert (exact > face).all()
    case = _case("e3sm_landice_advdiff_ab2")
    out = split_step.run_case(case, physics_mode="correct")
    nc = case["dims"]["nCells"]
    tv, u = out["diagnostics/landIceTracerTransferVelocities"][:nc], out["diagnostics/landIceFrictionVelocity"][:nc]
    # u*/(Gamma_turb + Gamma_mole): below 12.5*Pr**(2/3) - 6 = 65.9 without the turbulent part
    assert ((tv[:, 0] > 0) & (tv[:, 0] < u / 60.0) & (tv[:, 1] < tv[:, 0])).all()


@pytest.mark.parametrize("knob, config", (
    ("config_land_ice_flux_mode", {"config_land_ice_flux_mode": "Standalone"}),
    ("config_land_ice_draft_mode", {"config_land_ice_draft_mode": "measured"}),
    ("config_land_ice_flux_formulation", {"config_land_ice_flux_formulation": "Beckmann"}),
    ("config_scale_dismf_by_removed_ice_runoff", {"config_scale_dismf_by_removed_ice_runoff": True}),
    ("config_subglacial_runoff_mode", {"config_subglacial_runoff_mode": "coupled"}),
    ("config_sgr_flux_vertical_location", {"config_sgr_flux_vertical_location": "middle"}),
    ("config_subglacial_runoff_mode", {"config_use_bulk_thickness_flux": False}),
    ("config_use_sgr_opt_temp_prescribed", {"config_land_ice_flux_mode": "off"}),
    ("config_use_sgr_opt_salt_prescribed", {"config_use_sgr_opt_salt_prescribed": True, "config_sw_absorption_type": "none",
                                            "config_use_activeTracers_surface_bulk_forcing": False})))
def test_land_ice_refusals(monkeypatch, knob, config):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    base = {**_case("e3sm_runoff_uniform_kpp_ab2")["config"], "config_physics_mode": "correct"}
    split_step.check_config(base)
    with pytest.raises(ConfigurationRefusal, match=knob):
        split_step.check_config({**base, **config})


@pytest.mark.parametrize("name", ("e3sm_landice_data_split", "e3sm_landice_jenkins_split", "e3sm_runoff_top_kpp_rk4"))
def test_land_ice_runs_without_thickness_tendencies(monkeypatch, name):
    """config_disable_thick_all_tend: E3SM zeroes the fluxes and returns."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case, out = _land_ice_run(name, config_disable_thick_all_tend=True)
    nc = case["dims"]["nCells"]
    assert not out["forcing/surfaceThicknessFlux"][:nc].any()
    for field in ("state/ssh@2", "tracers/activeTracers@2"):
        assert np.isfinite(out[field][:nc]).all(), field


@pytest.mark.parametrize("name, pool, field", (
    ("e3sm_landice_pressure_ab2", "forcing", "landIcePressure"),
    ("e3sm_landice_isomip_rk4", "forcing", "landIceDraft"),
    ("e3sm_landice_jenkins_split", "diagnostics", "velocityTidalRMS"),
    ("e3sm_landice_advdiff_ab2", "forcing", "landIceSurfaceTemperature"),
    ("e3sm_landice_data_split", "forcing", "dataLandIceHeatFlux"),
    ("e3sm_landice_coupled_si", "state", "effectiveDensityInLandIce@2"),
    ("e3sm_runoff_top_kpp_rk4", "forcing", "subglacialRunoffFlux")))
def test_a_land_ice_option_without_its_fields_is_refused(name, pool, field):
    from woof.hex.mpas_ocean_e3sm import land_ice
    case = _case(name)
    land_ice.check_pools(pools=case["pools"], configs=case["config"])
    pools = {**case["pools"], pool: {k: v for k, v in case["pools"][pool].items() if k != field}}
    with pytest.raises(ConfigurationRefusal, match=f"{pool}/{field}"):
        land_ice.check_pools(pools=pools, configs=case["config"])


FRAZIL_CASES = tuple(row[0] for row in oo.CASES if row[0].startswith("e3sm_frazil_"))


@pytest.mark.parametrize("name", FRAZIL_CASES)
def test_each_frazil_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])


def _frazil_columns(case):
    """Which cells the routine looks at, by E3SM's masks and temperatures."""
    nc, f, c = case["dims"]["nCells"], case["pools"]["forcing"], case["config"]
    looked = np.ones(nc, bool)
    if c["config_land_ice_flux_mode"] != "off":
        ice, floating = f["landIceMask"][:nc] == 1, f["landIceFloatingMask"][:nc] == 1
        looked = ~ice | (floating & c["config_frazil_under_land_ice"])
    tr = case["pools"]["tracers"]
    return looked & (tr["activeTracers"][:nc, 0, int(tr["index_temperature"]) - 1] < 0.0)


def test_frazil_cases_exercise_their_options(reference):
    assert len(FRAZIL_CASES) == 4
    low = returned = 0
    for name in FRAZIL_CASES:
        case, ref = _case(name), reference[name]
        nc, c = case["dims"]["nCells"], case["config"]
        looked = _frazil_columns(case)
        dh, h = ref["forcing/frazilLayerThicknessTendency"][:nc], case["pools"]["state"]["layerThickness"][:nc]
        assert looked.any() and not looked.all() and not dh[~looked].any(), name
        assert (dh[looked] < 0).any() and (dh[looked] > 0).any(), name  # some freezes, some melts again
        limit = c["config_frazil_fractional_thickness_limit"] * c["config_frazil_ice_density"] / case["dt"]
        share = -dh * ref["diagnostics/density"][:nc] / h / limit  # (the density of the step's end: near enough)
        assert (abs(share[dh < 0] - 1.0) < 0.05).any() and (share[dh < 0] < 0.9).any(), name  # cut by the limit, not
        deepest = np.where(dh != 0, np.arange(dh.shape[1]) + 1, 0).max(axis=1)
        assert (deepest[looked] < case["pools"]["mesh"]["maxLevelCell"][:nc][looked]).any(), name
        weight = np.array_equal(ref["forcing/frazilSurfacePressure"], case["pools"]["forcing"]["frazilSurfacePressure"])
        assert weight != c["config_frazil_use_surface_pressure"], name
        under = ref["forcing/frazilIceFreshwaterFlux"][:nc] != case["pools"]["forcing"]["frazilIceFreshwaterFlux"][:nc]
        assert under.any() == bool(c["config_frazil_under_land_ice"]), name
        low += np.count_nonzero(ref["forcing/lowSalinityFrazilIce"][:nc])
        if c["config_use_frazil_ice_porosity"]:
            returned += np.count_nonzero((ref["forcing/frazilSalinityTendency"][:nc, 0] > 0) & (dh[:, 0] < 0))
    assert low and returned


@pytest.mark.parametrize("name, porous", (("e3sm_frazil_open_split", False), ("e3sm_frazil_porous_ab2", True)))
def test_e3sms_frazil_conserves_salt_and_latent_heat(reference, name, porous):
    """The salt and latent heat a column's layers give are its accumulated ice's, in the
    fixture's words (the port has the same: the word-exact tests)."""
    case, ref = _case(name), reference[name]
    nc, c, dt, st = case["dims"]["nCells"], case["config"], case["dt"], case["pools"]["state"]
    f, looked = {k: ref[f"forcing/frazil{k}Tendency"][:nc] for k in ("Salinity", "Temperature")}, _frazil_columns(case)
    mass = (ref["state/accumulatedFrazilIceMass@2"] - st["accumulatedFrazilIceMass"])[:nc]
    salt = (ref["state/accumulatedFrazilIceSalinity@2"] - st["accumulatedFrazilIceSalinity"])[:nc]
    assert mass[looked].max() > 0
    np.testing.assert_allclose((-dt * f["Salinity"].sum(axis=1))[looked], salt[looked], atol=1.0e-13)
    if porous:  # the ice's salt is the reference salinity's, or short of it by lowSalinityFrazilIce
        want = mass / c["config_frazil_ice_density"] * c["config_frazil_sea_ice_reference_salinity"]
        np.testing.assert_allclose((salt + ref["forcing/lowSalinityFrazilIce"][:nc])[looked], want[looked], atol=1.0e-13)
    # latent heat: columns where nothing melted again (melt brings water at its freezing point as well)
    dh = ref["forcing/frazilLayerThicknessTendency"][:nc]
    froze = looked & (dh <= 0).all(axis=1) & (mass > 0)
    assert froze.any()
    heat = dt * f["Temperature"].sum(axis=1) * c["config_specific_heat_sea_water"] * 1026.0
    np.testing.assert_allclose(heat[froze], (mass * c["config_frazil_heat_of_fusion"])[froze], rtol=1.0e-9)


def test_a_column_frazil_skips_keeps_its_accumulated_ice(monkeypatch, reference):
    """Correction woof_e3sm_frazil_skipped_columns: E3SM leaves time level 2."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    name = "e3sm_frazil_land_ice_rk4"
    case, ref = _case(name), reference[name]
    nc, st, looked = case["dims"]["nCells"], case["pools"]["state"], _frazil_columns(case)
    out = split_step.run_case(dict(case, config={**case["config"], "woof_e3sm_frazil_skipped_columns": "carry"}))
    for field in ("accumulatedFrazilIceMass", "accumulatedFrazilIceSalinity"):
        assert np.array_equal(ref[f"state/{field}@2"][:nc][~looked], st[f"{field}@2"][:nc][~looked])
        assert np.array_equal(out[f"state/{field}@2"][:nc][~looked], st[field][:nc][~looked])
        assert not oo.word_mismatches(out[f"state/{field}@2"][:nc][looked], ref[f"state/{field}@2"][:nc][looked])
    # E3SM writes the mass under land ice under floating ice only: carried in the open ocean too
    under = looked & (case["pools"]["forcing"]["landIceFloatingMask"][:nc] == 1)
    field = "accumulatedLandIceFrazilMass"
    assert under.any() and (looked & ~under).any()
    assert np.array_equal(ref[f"state/{field}@2"][:nc][~under], st[f"{field}@2"][:nc][~under])
    assert np.array_equal(out[f"state/{field}@2"][:nc][~under], st[field][:nc][~under])
    assert not oo.word_mismatches(out[f"state/{field}@2"][:nc][under], ref[f"state/{field}@2"][:nc][under])
    assert not out["forcing/frazilIceFreshwaterFlux"][:nc][~looked].any()
    for tendency_ in ("LayerThickness", "Temperature", "Salinity"):
        assert not oo.word_mismatches(out[f"forcing/frazil{tendency_}Tendency"], ref[f"forcing/frazil{tendency_}Tendency"])
    correct = split_step.run_case(case, physics_mode="correct")
    assert np.array_equal(correct["state/accumulatedFrazilIceMass@2"][:nc][~looked],
                          st["accumulatedFrazilIceMass"][:nc][~looked])


def _linked_both_ways(case):
    """The case with every edge one of its cells does not list closed (no flow, no exchange), so that what
    leaves one cell enters another."""
    m, d, pools = dict(case["pools"]["mesh"]), case["dims"], dict(case["pools"])
    nc, on = d["nCells"], np.asarray(m["cellsOnEdge"])
    lists = [set(np.asarray(m["edgesOnCell"])[c, :int(m["nEdgesOnCell"][c])]) for c in range(nc)]
    shut = [e for e in range(d["nEdges"])
            if on[e, 0] == on[e, 1] or any(c <= nc and e + 1 not in lists[c - 1] for c in on[e])]
    assert 0 < len(shut) < d["nEdges"] // 4
    pools["mesh"] = m
    for pool, names in (("mesh", ("maxLevelEdgeTop", "maxLevelEdgeBot", "edgeMask")),
                        ("state", ("normalVelocity", "normalBarotropicVelocity", "normalBaroclinicVelocity")),
                        ("diagnostics", ("normalVelocityTendOld", "CoriolisTermOld"))):
        pools[pool] = dict(pools[pool])
        for name in names:
            if np.ndim(pools[pool].get(name, 0)):
                pools[pool][name] = np.array(pools[pool][name])
                pools[pool][name][shut] = 0
    return {**case, "pools": pools}


@pytest.mark.parametrize("name", ("e3sm_frazil_open_split", "e3sm_frazil_porous_ab2", "e3sm_frazil_land_ice_rk4"))
def test_ocean_and_frazil_keep_their_heat_and_salt_through_a_step(name):
    """Correction woof_e3sm_frazil_melt_heat: over ice that forms, rises and melts and a whole step's transport
    and mixing, the ocean gains the latent heat, and loses the salt, of the ice it hands on. E3SM's melt adds its
    water's freezing point, which cools the ocean by some 0.4 % of that heat."""
    _, v842_name, overrides = next(row for row in oo.CASES if row[0] == name)
    case = _linked_both_ways(oo.make_case(name, v842_name, {**overrides, "_cell_edges": True}))
    m, nc, c, st = case["pools"]["mesh"], case["dims"]["nCells"], case["config"], case["pools"]["state"]
    area, cp_rho = m["areaCell"][:nc], c["config_specific_heat_sea_water"] * 1026.0
    wet = np.arange(case["dims"]["nVertLevels"]) < m["maxLevelCell"][:nc, None]

    def step(**config):
        out = split_step.run_case({**case, "config": {**c, **config}}, physics_mode="correct")
        held = (area[:, None] * out["state/layerThickness@2"][:nc])[..., None] * out["tracers/activeTracers@2"][:nc]
        return out, held[wet].sum(axis=0) * (cp_rho, 1.0)

    _, without = step(config_use_frazil_ice_formation=False)
    for form in ("e3sm", "close"):
        out, held = step(woof_e3sm_frazil_melt_heat=form)
        dh = out["forcing/frazilLayerThicknessTendency"][:nc]
        assert ((dh < 0).any(axis=1) & (dh > 0).any(axis=1)).any()  # forms and melts in one column
        ice = {x: (area * (out[f"state/accumulatedFrazilIce{x}@2"] - st[f"accumulatedFrazilIce{x}"])[:nc]).sum()
               for x in ("Mass", "Salinity")}
        latent = c["config_frazil_heat_of_fusion"] * ice["Mass"]
        heat, salt = held - without
        assert abs(salt + ice["Salinity"]) < 1.0e-9 * ice["Salinity"]
        if form == "close":
            assert abs(heat - latent) < 1.0e-11 * latent
        else:
            assert -6.0e-3 * latent < heat - latent < -2.0e-3 * latent


@pytest.mark.parametrize("name", FRAZIL_CASES)
def test_the_melt_heat_moves_only_layers_where_frazil_melts(monkeypatch, reference, name):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case, ref = _case(name), reference[name]
    nc, key = case["dims"]["nCells"], "forcing/frazilTemperatureTendency"
    out = split_step.run_case(dict(case, config={**case["config"], "woof_e3sm_frazil_melt_heat": "close"}))
    melts = ref["forcing/frazilLayerThicknessTendency"] > 0
    assert melts.any() and np.array_equal(out[key] != ref[key], melts)
    assert (out[key][melts] > ref[key][melts]).all()  # E3SM's extra term cools
    for field in ("LayerThickness", "Salinity"):
        assert not oo.word_mismatches(out[f"forcing/frazil{field}Tendency"], ref[f"forcing/frazil{field}Tendency"])
    # each column's heat is its ice's latent heat
    mass = (ref["state/accumulatedFrazilIceMass@2"] - case["pools"]["state"]["accumulatedFrazilIceMass"])[:nc]
    heat = case["dt"] * out[key][:nc].sum(axis=1) * case["config"]["config_specific_heat_sea_water"] * 1026.0
    looked = _frazil_columns(case)
    latent = mass * case["config"]["config_frazil_heat_of_fusion"]
    np.testing.assert_allclose(heat[looked], latent[looked], rtol=1.0e-9, atol=1.0e-9 * latent[looked].max())


def test_the_melt_heat_does_nothing_without_ice():
    """Water too warm to freeze: the same words with either form."""
    case = _case("e3sm_frazil_open_split")
    pools = {**case["pools"], "tracers": dict(case["pools"]["tracers"])}
    pools["tracers"]["activeTracers"] = np.array(pools["tracers"]["activeTracers"])
    pools["tracers"]["activeTracers"][..., int(pools["tracers"]["index_temperature"]) - 1] += 5.0
    runs = [split_step.run_case({**case, "pools": pools, "config": {**case["config"], "woof_e3sm_frazil_melt_heat": v}},
                                physics_mode="correct") for v in ("e3sm", "close")]
    assert not runs[0]["forcing/frazilLayerThicknessTendency"].any() and not _mismatches(*runs)


@pytest.mark.parametrize("knob, config", (
    ("woof_e3sm_frazil_melt_heat", {"woof_e3sm_frazil_melt_heat": "both"}),
    ("woof_e3sm_frazil_skipped_columns", {"woof_e3sm_frazil_skipped_columns": "both"}),
    ("config_open_ocean_freezing_temperature_coeff_mushy_az1_liq",
     {"config_open_ocean_freezing_temperature_coeff_mushy_az1_liq": 0.0})))
def test_frazil_refusals(knob, config):
    base = _case("e3sm_frazil_open_split")["config"]
    split_step.check_config(base)
    with pytest.raises(ConfigurationRefusal, match=knob):
        split_step.check_config({**base, **config})
    # the liquidus is the open ocean's alone
    split_step.check_config({**base, "config_frazil_in_open_ocean": False,
                             "config_open_ocean_freezing_temperature_coeff_mushy_az1_liq": 0.0})


@pytest.mark.parametrize("pool, field", (("state", "accumulatedFrazilIceMass@2"), ("forcing", "lowSalinityFrazilIce")))
def test_frazil_without_its_fields_is_refused(pool, field):
    from woof.hex.mpas_ocean_e3sm import frazil
    case = _case("e3sm_frazil_open_split")
    frazil.check_pools(pools=case["pools"], configs=case["config"])
    pools = {**case["pools"], pool: {k: v for k, v in case["pools"][pool].items() if k != field}}
    with pytest.raises(ConfigurationRefusal, match=f"{pool}/{field}"):
        frazil.check_pools(pools=pools, configs=case["config"])


TIDE_CASES = tuple(row[0] for row in oo.CASES if row[0].startswith("e3sm_tide_"))


@pytest.mark.parametrize("name", TIDE_CASES)
def test_each_tide_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])


def _tide_run(name, **config):
    case = _case(name)
    return split_step.run_case(dict(case, config={**case["config"], **config}))


def test_tide_cases_exercise_their_options(reference):
    assert len(TIDE_CASES) == 6
    for name in TIDE_CASES:
        case, ref = _case(name), reference[name]
        c, nc, ne = case["config"], case["dims"]["nCells"], case["dims"]["nEdges"]
        if c["config_use_tidal_potential_forcing"]:
            assert abs(ref["forcing/tidalPotentialEta"][:nc]).max() > 0.02, name  # metres
        if c["config_use_topographic_wave_drag"]:
            drag, wet = ref["diagnostics/topographicWaveDrag"][:ne], case["pools"]["mesh"]["maxLevelEdgeTop"][:ne] > 0
            top = ref["diagnostics/layerThicknessEdgeMean"][:ne, 0]
            assert (drag[wet] > 0).any() and not drag[~wet].any() and np.isfinite(drag).all(), name
            assert (top[wet] < 45.0).any() and (top[wet] > 55.0).any(), name  # both sides of the cut-off
        if c["config_use_tidal_forcing"]:
            mask, bc = case["pools"]["forcing"]["tidalInputMask"][:nc], ref["forcing/tidalBCValue"][:nc]
            assert (mask == 1).any() and ((mask > 0) & (mask < 1)).any() and (mask == 0).any(), name
            assert bc.any() and (bc == bc[0]).all(), name
            source = ref["forcing/tidalLayerThicknessTendency"][:nc]
            if c["config_tidal_forcing_type"] == "direct":
                assert not source.any(), name
                np.testing.assert_allclose(ref["state/ssh@2"][:nc][mask == 1], bc[0], atol=1.0e-9)
            else:
                assert source[mask > 0].any() and not source[mask == 0].any(), name


@pytest.mark.parametrize("name, config, moved", (
    *(("e3sm_tide_potential_lgf_split", {f"config_use_tidal_potential_forcing_{x}": False}, "forcing/tidalPotentialEta")
      for x in ("M2", "S2", "N2", "K2", "K1", "O1", "Q1", "P1")),
    ("e3sm_tide_potential_lgf_split", {"config_tidal_potential_ramp": 5.0}, "forcing/tidalPotentialEta"),
    *((name, {"config_self_attraction_and_loading_beta": 0.0}, "state/normalVelocity@2") for name in (
        "e3sm_tide_potential_lgf_split", "e3sm_tide_source_jsl_ab2", "e3sm_tide_source_si",
        "e3sm_tide_direct_potential_lgf_rk4")),
    ("e3sm_tide_potential_lgf_split", {"config_disable_vel_topographic_wave_drag": True}, "state/normalVelocity@2"),
    ("e3sm_tide_direct_potential_zae_split", {"config_topographic_wave_drag_coeff": 0.1}, "state/normalVelocity@2"),
    ("e3sm_tide_source_jsl_ab2", {"config_topographic_wave_drag_cutoff_width": 5.0}, "state/normalVelocity@2"),
    ("e3sm_tide_source_jsl_ab2", {"config_use_tidal_forcing": False}, "state/layerThickness@2"),
    ("e3sm_tide_direct_linear_split", {"config_use_tidal_forcing": False}, "state/normalBarotropicVelocity@2")))
def test_each_tide_option_moves_its_field(monkeypatch, reference, name, config, moved):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert oo.word_mismatches(_tide_run(name, **config)[moved], reference[name][moved])


@pytest.mark.parametrize("day, sun, moon", (  # mean longitudes (Meeus, Astronomical Algorithms, ch. 25 and 47)
    ("2000-01-01_00:00:00", 279.974, 211.728), ("2000-01-01_12:00:00", 280.466, 218.316)))
def test_the_tides_reference_day_is_the_calendars(day, sun, moon):
    """Correction woof_e3sm_tidal_reference_day: E3SM's Moon is a day ahead."""
    from woof.hex.mpas_ocean_e3sm import tides
    config = {**_case(TIDE_CASES[0])["config"], "config_tidal_potential_reference_time": day,
              "config_calendar_type": "gregorian"}
    year, doy, hour = tides.reference_day(config)
    at = tides._orbit(year, doy, hour)
    assert (year, doy) == (2000, 1) and abs(at["h"] - sun) < 0.03 and abs(at["s"] - moon) < 0.03
    exact, right = (tides.constituent_factors({**config, tides.DAY_KEY: v}) for v in ("e3sm", "calendar"))
    m2 = np.degrees(exact["NodalPhase"][0] - right["NodalPhase"][0]) % 360.0
    assert abs(m2 - (360.0 - 24.38)) < 0.05  # 2(h - s)'s change in a day
    # E3SM's calendars are 'gregorian' and 'noleap' (its default); v8.4.2 names the second 'gregorian_noleap'
    for calendar, day_of_year in (("gregorian", 303), ("noleap", 302), ("gregorian_noleap", 302)):
        assert tides.reference_day({**config, "config_calendar_type": calendar,
                                    "config_tidal_potential_reference_time": "2012-10-29_07:00:00"}) == (
            2012, day_of_year, 7)
    assert tides.reference_day({**config, "config_tidal_potential_reference_time": "0000-03-01_00:00:00"})[:2] == (0, 61)
    for knob, value in (("config_calendar_type", "360day"),
                        ("config_tidal_potential_reference_time", "2011-02-29_00:00:00"),
                        ("config_tidal_potential_reference_time", "2011-13-01_00:00:00")):
        with pytest.raises(ConfigurationRefusal, match=knob):
            tides.reference_day({**config, knob: value})


def test_the_split_implicit_step_takes_the_tide_once(monkeypatch):
    """Correction woof_e3sm_tidal_ssh: the barotropic velocity's response to
    the tide's force over a step is split_explicit's; E3SM's is larger."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")

    def response(name, **config):
        case = _case(name)
        c = {"config_use_tidal_forcing": False, "config_tidal_potential_ramp": 0.01, **config}
        on, off = _tide_run(name, **c), _tide_run(name, **c, config_use_tidal_potential_forcing=False)
        m, ne = case["pools"]["mesh"], case["dims"]["nEdges"]
        pull = on["forcing/tidalPotentialEta"] + 0.09 * case["pools"]["state"]["ssh"]
        c1, c2 = m["cellsOnEdge"][:ne].T - 1
        force = 9.80616 * case["dt"] * (pull[c2] - pull[c1]) / m["dcEdge"][:ne] * m["edgeMask"][:ne, 0]
        moved = (on["state/normalBarotropicVelocity@2"] - off["state/normalBarotropicVelocity@2"])[:ne]
        return (moved @ force) / (force @ force)

    si = {"config_n_btr_si_large_iter": 1}
    explicit = response("e3sm_tide_potential_lgf_split")
    assert abs(response("e3sm_tide_source_si", woof_e3sm_tidal_ssh="once", **si) - explicit) < 0.03
    assert response("e3sm_tide_source_si", **si) - explicit > 0.15


def test_a_direct_boundary_beside_the_potential_is_set_once(monkeypatch):
    """Correction woof_e3sm_tidal_ssh in split_explicit: the boundary's level, then the tide out of it."""
    from woof.hex.mpas_ocean_e3sm import tides
    from woof.verify import mpas_ocean_stream as stream
    import cupy as cp
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = _case("e3sm_tide_direct_potential_zae_split")
    dev = stream.on_device(oo.fields(case), case)
    f, nc, given = case["pools"]["forcing"], case["dims"]["nCells"], np.asarray(case["pools"]["state"]["ssh"])
    wet, mask = case["pools"]["mesh"]["maxLevelCell"][:nc] > 0, f["tidalInputMask"][:nc]
    level = given + f["tidalInputMask"] * (f["tidalBCValue"] - given)
    shifted = given - f["tidalPotentialEta"] - 0.09 * given
    for value, want, where in (("once", level - f["tidalPotentialEta"] - 0.09 * level, wet),
                               ("e3sm", f["tidalBCValue"], wet & (mask == 1)), ("e3sm", shifted, wet & (mask == 0))):
        out = cp.asnumpy(tides.subcycle_ssh(dev["state"]["ssh"], "Cur", mesh=dev["mesh"], forcing=dev["forcing"],
                                            configs={**case["config"], "woof_e3sm_tidal_ssh": value}))
        assert where.any()
        np.testing.assert_allclose(out[:nc][where], want[:nc][where], atol=1.0e-12)


def test_the_tidal_sources_water_has_its_layers_tracers(monkeypatch):
    """Correction woof_e3sm_tidal_source_tracers: a uniform ocean's change at
    the boundary is the rest of the ocean's; E3SM's water has no tracers."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    salt = {}
    case = _case("e3sm_tide_source_jsl_ab2")
    tr, nc = case["pools"]["tracers"], case["dims"]["nCells"]
    given = np.zeros_like(tr["activeTracers"])
    given[..., 0], given[..., 1] = 10.0, 35.0
    pools = {**case["pools"], "tracers": {**tr, "activeTracers": given}}
    for value in ("e3sm", "carry", None):
        config = {**case["config"], "woof_e3sm_tidal_source_tracers": value or "e3sm",
                  "config_use_tidal_forcing": value is not None, "config_use_tidal_forcing_tau": 600.0}
        out = split_step.run_case(dict(case, config=config, pools=pools))
        salt[value] = (out["tracers/activeTracers@2"][:nc, 0, 1], out["state/layerThickness@2"][:nc, 0])
    rises = case["pools"]["forcing"]["tidalInputMask"][:nc] == 1
    without, h0 = salt[None]
    moved = {v: abs(salt[v][0] - without)[rises].max() for v in ("e3sm", "carry")}
    assert abs(salt["carry"][1] - h0)[rises].max() > 0.01  # metres of water came or went
    assert moved["e3sm"] > 20.0 * moved["carry"], moved


@pytest.mark.parametrize("scheme", ("JSL", "ZAE", "LGF"))
def test_the_wave_drag_takes_the_columns_depth(monkeypatch, scheme):
    """Correction woof_e3sm_wave_drag_depth: a cut-off between the top level's thickness and the column's."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    name, config = "e3sm_tide_potential_lgf_split", {"config_topographic_wave_drag_scheme": scheme}
    case = _case(name)
    m, d, ne = case["pools"]["mesh"], case["pools"]["diagnostics"], case["dims"]["nEdges"]
    out = {v: _tide_run(name, **config, config_topographic_wave_drag_cutoff_width=1.0e-3, woof_e3sm_wave_drag_depth=v,
                        config_topographic_wave_drag_cutoff_depth=100.0) for v in ("e3sm", "column")}
    top = m["maxLevelEdgeTop"][:ne]
    drag = {v: x["diagnostics/topographicWaveDrag"][:ne] for v, x in out.items()}
    # the thickness the step starts from: the two cells' mean, as layerThickEdgeMean is
    h = case["pools"]["state"]["layerThickness"][m["cellsOnEdge"][:ne] - 1].mean(axis=1)
    depth = np.where(np.arange(h.shape[1])[None, :] < top[:, None], h, 0.0).sum(axis=1)
    deep = (top > 0) & (depth > 100.0)
    assert deep.any() and ((top > 0) & ~deep).any() and h[top > 0, 0].max() < 100.0
    assert not drag["e3sm"].any() and (drag["column"][deep] > 0).all() and not drag["column"][~deep].any()
    if scheme == "ZAE":
        decay = np.exp(-depth[deep] / 1300.0)
        nbar = 5.24e-3 * 1300.0 * (1.0 - decay) / depth[deep]
        want = (case["config"]["config_topographic_wave_drag_coeff"] * 50.0 * d["bed_slope_edges"][:ne][deep]**2 * nbar
                * 5.24e-3 * decay / (8 * 1.405189e-4 * np.pi**2))
        np.testing.assert_allclose(drag["column"][deep], want, rtol=1.0e-9)


@pytest.mark.parametrize("knob, name, config", (
    ("woof_e3sm_tidal_ssh", "e3sm_tide_source_si", {"woof_e3sm_tidal_ssh": "twice"}),
    ("config_tidal_forcing_type", "e3sm_tide_source_si", {"config_tidal_forcing_type": "direct"}),
    ("config_tidal_forcing_type", "e3sm_tide_source_jsl_ab2", {"config_tidal_forcing_type": "direct"}),
    ("config_tidal_forcing_type", "e3sm_tide_direct_linear_split", {"config_tidal_forcing_type": "off"}),
    ("config_tidal_forcing_model", "e3sm_tide_direct_linear_split", {"config_tidal_forcing_model": "cubic"}),
    ("config_use_tidal_forcing_tau", "e3sm_tide_source_si", {"config_use_tidal_forcing_tau": 0.0}),
    ("config_topographic_wave_drag_scheme", "e3sm_tide_source_jsl_ab2", {"config_topographic_wave_drag_scheme": "X"}),
    ("config_use_self_attraction_loading", "e3sm_tide_source_si", {"config_use_self_attraction_loading": True})))
def test_tide_refusals(monkeypatch, knob, name, config):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    base = _case(name)["config"]
    split_step.check_config(base)
    with pytest.raises(ConfigurationRefusal, match=knob):
        split_step.check_config({**base, **config})


def test_tides_without_their_libm_fields_or_init_are_refused(monkeypatch):
    from woof.hex.mpas_ocean_e3sm import tides
    case = _case("e3sm_tide_source_si")
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    with pytest.raises(ConfigurationRefusal, match="config_use_tidal_potential_forcing"):
        split_step.check_config({**case["config"], "config_physics_mode": "exact"})
    split_step.check_config({**case["config"], "config_physics_mode": "correct"})
    # no cos or sin in these
    split_step.check_config({**_case("e3sm_tide_direct_linear_split")["config"], "config_physics_mode": "exact"})
    for name in ("tidalInputMask", "tidalPotentialEta"):
        pools = {**case["pools"], "forcing": {k: v for k, v in case["pools"]["forcing"].items() if k != name}}
        with pytest.raises(ConfigurationRefusal, match=f"forcing/{name}"):
            tides.check_pools(pools=pools, configs=case["config"])
    with pytest.raises(TypeError, match="split_init"):
        tides.check_ready(pools=case["pools"], configs=case["config"])
    lgf = _case("e3sm_tide_potential_lgf_split")
    with pytest.raises(TypeError, match="wave_drag_init"):
        tides.check_ready(pools={**lgf["pools"], "_tides": {"constituents": 8}}, configs=lgf["config"])


@pytest.mark.parametrize("name", TIDE_CASES)
def test_the_tides_run_in_correct_mode_without_the_opt_in(monkeypatch, name):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    case = _case(name)
    out = split_step.run_case(case, physics_mode="correct")
    for field in ("state/normalVelocity@2", "state/layerThickness@2", "tracers/activeTracers@2"):
        assert np.isfinite(out[field]).all(), field
    still = {knob: False for knob in ("config_use_tidal_potential_forcing", "config_use_tidal_forcing",
                                      "config_use_topographic_wave_drag") if case["config"].get(knob)}
    assert still
    for knob in still:  # each of the case's options moves the water
        off = split_step.run_case({**case, "config": {**case["config"], knob: False}}, physics_mode="correct")
        assert max(np.abs(out[f] - off[f]).max() for f in ("state/normalVelocity@2", "state/layerThickness@2")) \
            > 1.0e-9, knob


RK4_CASES = tuple(row[0] for row in oo.CASES if row[0].startswith("e3sm_rk4_"))


@pytest.mark.parametrize("name", RK4_CASES)
def test_each_rk4_case_is_word_exact_in_exact_mode(monkeypatch, reference, name):
    """``ocn_time_integrator_rk4``, every field, word for word (GM with the
    opt-in glibc 2.39 cos)."""
    if name == "e3sm_rk4_gm_redi":
        monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_rk4_cases_exercise_their_options(reference):
    base = reference["e3sm_rk4_defaults"]
    assert len(RK4_CASES) == 8
    for name in RK4_CASES[1:]:
        for key in ("state/normalVelocity@2", "state/layerThickness@2"):
            assert oo.word_mismatches(reference[name][key], base[key]), (name, key)
    for key in ("state/normalVelocity@2", "tracers/activeTracers@2"):
        assert oo.word_mismatches(base[key], reference["e3sm_split_defaults"][key]), key
    held = reference["e3sm_rk4_prescribed"]
    n = _case("e3sm_rk4_prescribed")["dims"]["nCells"]
    assert not oo.word_mismatches(held["tracers/activeTracers@2"][:n], held["tracers/activeTracers"][:n])


def test_rk4s_filtered_tendency_has_no_mean_in_correct_mode(reference):
    """woof_e3sm_filter_btr_tend = 'column': after the filter the tendency's
    thickness-weighted sum over every edge's column is rounding, which E3SM's
    ('e3sm') is not; without the filter the key moves nothing."""
    import cupy as cp
    case = _case("e3sm_rk4_filter_btr")
    m, rs = case["pools"]["mesh"], np.random.RandomState(5)
    ne, nl = case["dims"]["nEdges"], case["dims"]["nVertLevels"]
    h, tend = rs.uniform(5.0, 50.0, (ne + 1, nl)), rs.uniform(-1.0e-5, 1.0e-5, (ne + 1, nl))
    level = [cp.asarray(m[n]) for n in ("minLevelEdgeBot", "maxLevelEdgeTop", "maxLevelEdgeBot")]
    wet = np.arange(nl)[None, :] < m["maxLevelEdgeTop"][:ne, None]
    left = []
    for from_top in (1, 0):
        t = cp.asarray(tend)
        split_step._launch("ocn_rk4_filter_btr_tend_e3sm", ne, (
            t, cp.asarray(h), *level, np.int32(ne), np.int32(nl), np.int32(from_top)))
        out = cp.asnumpy(t)
        assert (out[:ne][~wet] == tend[:ne][~wet]).all()
        left.append(np.abs((np.where(wet, h[:ne] * out[:ne], 0.0)).sum(axis=1)).max())
    assert left[0] < 1.0e-18 and left[1] > 1.0e-7
    # and the step hands the key to the filter
    out = split_step.run_case({**case, "config": {**case["config"], "woof_e3sm_filter_btr_tend": "column"}})
    assert _mismatches(out, reference["e3sm_rk4_filter_btr"])
    plain = _case("e3sm_rk4_defaults")
    out = split_step.run_case({**plain, "config": {**plain["config"], "woof_e3sm_filter_btr_tend": "column"}})
    assert not _mismatches(out, reference["e3sm_rk4_defaults"])


def test_disabling_coriolis_leaves_the_momentum_advection(reference):
    """config_disable_vel_coriolis takes the planetary vorticity out of RK4's
    tendency and nothing out of the split step's, which has none in it
    (v8.4.2 drops the relative vorticity and the kinetic energy too)."""
    name = "e3sm_split_no_coriolis"
    assert not _mismatches(split_step.run_case(_case(name)), reference[name])
    held = reference["e3sm_split_defaults"]
    assert not _mismatches(reference[name], held)
    assert _mismatches(reference["e3sm_rk4_no_coriolis"], reference["e3sm_rk4_defaults"])


ZTILDE_CASES = ("e3sm_ztilde_split", "e3sm_ztilde_split_restore_iter3", "e3sm_ztilde_ab2",
                "e3sm_ztilde_ab2_cold", "e3sm_ztilde_si")


@pytest.mark.parametrize("name", ZTILDE_CASES)
def test_each_filtered_thickness_case_is_word_exact_in_exact_mode(reference, name):
    """The frequency-filtered thickness in every integrator, every field, word for word."""
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_filtered_thickness_cases_exercise_the_filter(reference):
    unfiltered = {"e3sm_ztilde_ab2": "e3sm_ab2_defaults", "e3sm_ztilde_ab2_cold": "e3sm_ab2_cold_start",
                  "e3sm_ztilde_si": "e3sm_si_jacobi_sbicg"}  # the same integrator without the filter
    for name in ZTILDE_CASES:
        case, ref = _case(name), reference[name]
        for field in ("highFreqThickness", "lowFreqDivergence"):
            assert oo.word_mismatches(np.asarray(ref[f"state/{field}@2"]),
                                      case["pools"]["state"][field]), (name, field)
        if name == "e3sm_ztilde_split_restore_iter3":  # no case differs from it by the filter alone
            continue
        plain = reference[unfiltered.get(name, "e3sm_split_defaults")]
        assert oo.word_mismatches(ref["state/layerThickness@2"], plain["state/layerThickness@2"]), name


def test_ab2s_recomputed_thickness_keeps_the_filter_in_correct_mode(reference):
    """woof_e3sm_ab2_filtered_thickness: exact mode's 'e3sm' leaves the
    high-frequency thickness out of AB2's recomputed thickness, 'filtered'
    puts it in. The other integrators have no such recomputation."""
    key = "woof_e3sm_ab2_filtered_thickness"

    def drift(name: str, value: str) -> float:
        """How far one step moves a uniform salinity with no surface flux,
        below the top layer (AB2 alone moves the top one, by 0.003)."""
        case = _case(name)
        pools = case["pools"]
        salt = int(pools["tracers"]["index_salinity"]) - 1
        tracers = np.array(pools["tracers"]["activeTracers"])
        tracers[..., salt] = 35.0
        pools["tracers"]["activeTracers"] = tracers
        for field, x in pools["tracersSurfaceFlux"].items():
            if isinstance(x, np.ndarray) and x.dtype.kind == "f":
                pools["tracersSurfaceFlux"][field] = np.zeros_like(x)
        out = split_step.run_case({**case, "config": {**case["config"], key: value}})
        wet = [out["tracers/activeTracers@2"][i, top:bottom, salt]
               for i, (top, bottom) in enumerate(zip(np.asarray(pools["mesh"]["minLevelCell"]),
                                                     np.asarray(pools["mesh"]["maxLevelCell"])))
               if i < int(pools["mesh"]["nCells"])]
        return float(np.abs(np.concatenate(wet) - 35.0).max())

    assert drift("e3sm_ab2_defaults", "e3sm") < 1.0e-11  # no filter
    assert drift("e3sm_ztilde_ab2", "filtered") < 1.0e-11  # 1 % off in the field gives 0.008
    assert drift("e3sm_ztilde_ab2", "e3sm") > 0.1
    # a cold start's step does not recompute the thickness
    cold = _case("e3sm_ztilde_ab2_cold")
    out = split_step.run_case({**cold, "config": {**cold["config"], key: "filtered"}})
    assert not _mismatches(out, reference["e3sm_ztilde_ab2_cold"])
    split = _case("e3sm_ztilde_split")
    out = split_step.run_case({**split, "config": {**split["config"], key: "filtered"}})
    assert not _mismatches(out, reference["e3sm_ztilde_split"])
    assert split_step.ab2_filter({"config_physics_mode": "correct"})
    assert not split_step.ab2_filter({"config_physics_mode": "exact"})


def test_a_filter_run_without_its_fields_is_refused():
    case = _case("e3sm_ztilde_split")
    del case["pools"]["tend"]["lowFreqDivergence"]
    case["pools"]["tend"]["lowFreqDivergence"] = None
    with pytest.raises(ConfigurationRefusal, match="config_use_freq_filtered_thickness"):
        split_step.run_case(case)


def test_ssh2_refusals():
    config = oo.cases("r8")[0]["config"]
    # the split-implicit step has no SSH corrector (E3SM ignores the option)
    with pytest.raises(ConfigurationRefusal, match="config_btr_solve_SSH2"):
        split_step.check_config({**config, "config_time_integrator": "split_implicit",
                                 "config_btr_solve_SSH2": True})
    # AB2's corrector on a mesh with halo cells reads sshTemp past what it wrote
    empty = {name: {} for name in ("state", "tracers", "diagnostics", "forcing", "tend", "tracersTend",
                                   "tracersSurfaceFlux", "verticalMesh")}
    with pytest.raises(ConfigurationRefusal, match="config_btr_solve_SSH2"):
        split_step.split_step(dt=1.0, n_btr_subcycles=1, first_step=True,
                              pools={"mesh": {"nCells": 5, "nCellsArray": np.array([4, 5, 5, 5])}, **empty},
                              configs={**config, "config_time_integrator": "split_explicit_ab2",
                                       "config_btr_solve_SSH2": True})


@pytest.mark.parametrize("n_cor, want", [
    # config_n_btr_cor_iter = 0, subcycle by subcycle: predictor velocity, SSH, corrected SSH, flux.
    # The edge counter restarts at config_num_halos + 1 after each corrector; the cells' runs down.
    (0, [(14, 8, 6, 11), (14, 6, 4, 11), (14, 4, 4, 11)]),
    # two corrector iterations use the three halos up in one subcycle
    (2, [(14, 8, 11, 8, 4, 5)] * 3),
])
def test_ssh2_loop_extents_on_a_mesh_with_halos(monkeypatch, n_cor, want):
    """The oracle cases have no halo cells, so every extent is the same there.
    The wanted ones follow mpas_ocn_time_integration_split.F:977-1144,
    1236-1403 and 1429-1534 by hand, with 4, 6, 8, 10 cells and 5, 8, 11, 14,
    17 edges out to each halo."""
    import cupy as cp
    seen = []
    monkeypatch.setattr(split_step, "_launch", lambda name, n, args: seen.append((name, n)))
    monkeypatch.setattr(split_step, "_transport_velocity", lambda **kw: None)
    nc, ne = 10, 17
    mesh = {"nCells": nc, "nEdges": ne, "nVertLevels": 3, "nCellsArray": np.array([4, 6, 8, 10]),
            "nEdgesArray": np.array([5, 8, 11, 14, 17]), "edgesOnCell": cp.zeros((nc + 1, 6), dtype=np.int32),
            "edgesOnEdge": cp.zeros((ne + 1, 10), dtype=np.int32)}
    for name in ("edgeMask", "cellsOnEdge", "nEdgesOnEdge", "weightsOnEdge", "fEdge", "dcEdge", "maxLevelEdgeTop",
                 "nEdgesOnCell", "edgeSignOnCell", "dvEdge", "areaCell"):
        mesh[name] = None
    state = {name + level: cp.zeros((nc if "ssh" in name else ne) + 1)
             for name in ("ssh", "sshSubcycle", "normalBarotropicVelocity", "normalBarotropicVelocitySubcycle")
             for level in ("", "@2")}
    split_step._barotropic_stage(
        dt=60.0, n_btr_subcycles=3, mesh=mesh, state=state,
        diagnostics={"barotropicForcing": cp.zeros(ne + 1), "barotropicThicknessFlux": cp.zeros(ne + 1)},
        tend={"ssh": cp.zeros(nc + 1)}, bcl_thickness=cp.zeros(ne + 1), gravity=9.8, tide_forcing={},
        configs={**oo.cases("r8")[0]["config"], "config_num_halos": 3, "config_n_btr_cor_iter": n_cor,
                 "config_btr_subcycle_loop_factor": 1, "config_btr_solve_SSH2": True})
    halo = [n for name, n in seen
            if name in ("ocn_btr_velocity_e3sm", "ocn_btr_ssh_e3sm", "ocn_btr_flux_sum_e3sm")]
    assert halo == [n for subcycle in want for n in subcycle]
    # the work arrays the corrector's water column reads are whole, halos included
    assert {n for name, n in seen if name in ("ocn_btr_wct_edge_e3sm", "ocn_btr_vel_temp_e3sm")} == {ne, nc}


def test_split_init_refuses_ab2_ssh2_on_a_mesh_with_halos_before_it_writes():
    pools = {"mesh": {"nCells": 5, "nEdges": 9, "nVertLevels": 3, "nCellsArray": np.array([4, 5, 5, 5])}, "state": {}}
    with pytest.raises(ConfigurationRefusal, match="config_btr_solve_SSH2"):
        split_step.split_init(pools=pools, configs={
            **oo.cases("r8")[0]["config"], "config_time_integrator": "split_explicit_ab2",
            "config_do_restart": False, "config_btr_solve_SSH2": True})


def test_ab2_later_steps_are_not_the_cold_start(reference):
    # a cold start's second step is AB2: first_step=False takes the restart branch
    import cupy as cp

    from woof.hex.mpas_ocean_e3sm import diagnostics as e3diag
    from woof.hex.mpas_ocean_e3sm import eddy
    from woof.verify import mpas_ocean_stream as stream
    case = _case("e3sm_ab2_cold_start")
    configs = {**case["config"], "config_physics_mode": "exact"}
    runs = []
    for first in (True, False):
        dev = stream.on_device(oo.FIELDS, case)
        split_step.split_init(pools=dev, configs=configs)
        st, tr = dev["state"], dev["tracers"]
        e3diag.diagnostic_solve(dt=case["dt"], mesh=dev["mesh"],
                                state={n: st[n] for n in ("layerThickness", "normalVelocity", "ssh")},
                                tracers={n: tr[n] for n in ("activeTracers", "index_temperature", "index_salinity")},
                                diagnostics=dev["diagnostics"], forcing=dev["forcing"],
                                vertical_mesh=dev["verticalMesh"], configs=configs)
        eddy.init(mesh=dev["mesh"], diagnostics=dev["diagnostics"], configs=configs)
        split_step.split_step(dt=case["dt"], n_btr_subcycles=int(configs["nBtrSubcycles"]), pools=dev,
                              configs=configs, first_step=first)
        runs.append(cp.asnumpy(st["normalVelocity@2"]))
    assert oo.word_mismatches(runs[0], reference["e3sm_ab2_cold_start"]["state/normalVelocity@2"]) == 0
    assert oo.word_mismatches(runs[0], runs[1])


@pytest.mark.parametrize("name", E4B_CASES)
def test_each_e4b_case_is_word_exact_in_exact_mode(reference, name):
    """Plan E4b: split_implicit, every field the oracle writes back, word for word."""
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_e4b_cases_exercise_their_options(reference):
    base = reference["e3sm_split_defaults"]
    assert len(E4B_CASES) == 6
    for name in (n for n in E4B_CASES if n != "e3sm_si_fallback_1210"):  # the 40-cell mesh
        for key in ("state/normalVelocity@2", "state/ssh@2", "state/layerThickness@2"):
            assert oo.word_mismatches(reference[name][key], base[key]), (name, key)
    # 'sbicg' writes its own vectors and not s-step CG's, partition match (scg) the reverse
    given = _case("e3sm_si_jacobi_sbicg")["pools"]["diagnostics"]
    sbicg, scg = reference["e3sm_si_jacobi_sbicg"], reference["e3sm_si_partition_match"]
    for key, in_sbicg in (("SIvec_q0", True), ("SIvec_y0", True), ("SIvec_r1", False), ("SIvec_rh1", False)):
        written = oo.word_mismatches(sbicg[f"diagnostics/{key}"], np.asarray(given[key])) > 0
        assert written == in_sbicg, key
        given_scg = np.asarray(_case("e3sm_si_partition_match")["pools"]["diagnostics"][key])
        assert (oo.word_mismatches(scg[f"diagnostics/{key}"], given_scg) > 0) == (not in_sbicg), key


def _si_state(name: str) -> dict:
    """The case's split-implicit solver state after its init."""
    from woof.verify import mpas_ocean_stream as stream
    case = _case(name)
    configs = {**case["config"], "config_physics_mode": "exact"}
    dev = stream.on_device(oo.FIELDS, case)
    split_step.split_init(pools=dev, configs=configs, dt=case["dt"])
    return dev["_si"]


def test_e4b_leftover_cases_exercise_their_options(reference):
    # above SI_RAS_CELL_LIMIT cells 'ras' becomes Jacobi and s-step CG (serial
    # sums, no partition match); the s-step CG vectors are written, not sbicg's
    fallback = _si_state("e3sm_si_fallback_1210")
    assert fallback["n_owned"] > split_step.SI_RAS_CELL_LIMIT
    assert (fallback["algorithm"], fallback["prec"] is not None, fallback["packed"], fallback["knuth"]) == \
        ("scg", True, None, False)
    given = _case("e3sm_si_fallback_1210")["pools"]["diagnostics"]
    ref = reference["e3sm_si_fallback_1210"]
    assert oo.word_mismatches(ref["diagnostics/SIvec_r1"], np.asarray(given["SIvec_r1"]))
    assert not oo.word_mismatches(ref["diagnostics/SIvec_q0"], np.asarray(given["SIvec_q0"]))
    # the sunk cell: ismf = 0, one large iteration over two iterations
    sunk = _si_state("e3sm_si_two_iter_large1_sunk")
    assert (sunk["ismf"], sunk["n_large"], sunk["algorithm"]) == (0.0, 1, "sbicg")
    assert _si_state("e3sm_si_jacobi_sbicg")["ismf"] == 1.0
    base = reference["e3sm_si_jacobi_sbicg"]
    assert oo.word_mismatches(reference["e3sm_si_two_iter_large1_sunk"]["state/ssh@2"], base["state/ssh@2"])


def test_e4b_refusals(reference):
    config = {**oo.cases("r8")[0]["config"], "config_time_integrator": "split_implicit"}
    with pytest.raises(ConfigurationRefusal, match="config_btr_si_preconditioner"):
        split_step.check_config({**config, "config_btr_si_preconditioner": "ilu"})
    for pre in ("ras", "block_jacobi", "jacobi", "none"):
        split_step.check_config({**config, "config_btr_si_preconditioner": pre})
    # partition match overwrites any preconditioner name with Jacobi (E3SM does not stop)
    split_step.check_config({**config, "config_btr_si_partition_match_mode": True,
                             "config_btr_si_preconditioner": "ilu"})
    with pytest.raises(ConfigurationRefusal, match="config_n_btr_si_large_iter"):
        split_step.check_config({**config, "config_n_ts_iter": 2, "config_n_btr_si_large_iter": 0})
    # partition match takes Jacobi whatever the preconditioner asked for
    match = _case("e3sm_si_partition_match")
    out = split_step.run_case(dict(match, config={**match["config"], "config_btr_si_preconditioner": "ras"}))
    assert not _mismatches(out, reference["e3sm_si_partition_match"])
    # the step needs the init's solver
    with pytest.raises(TypeError, match="split_init"):
        split_step.split_step(dt=1.0, n_btr_subcycles=1, pools={"mesh": {}, "state": {}, "tracers": {},
                              "diagnostics": {}, "forcing": {}, "tend": {}, "tracersTend": {},
                              "tracersSurfaceFlux": {}, "verticalMesh": {}}, configs=config)
    with pytest.raises(TypeError, match="dt"):
        split_step.split_init(pools={"mesh": {"nCells": 1, "nEdges": 1, "nVertLevels": 1}, "state": {}},
                              configs=config)


@pytest.mark.parametrize("name", E4C_CASES)
def test_each_e4c_case_is_word_exact_in_exact_mode(reference, name):
    """Plan E4c: split_implicit with 'ras' or 'block_jacobi' (Reference LAPACK's
    DPPTRF, DPPTRI and DSPMV), every field the oracle writes back, word for word."""
    out = split_step.run_case(_case(name))
    assert not _mismatches(out, reference[name])


def test_e4c_cases_exercise_their_options(reference):
    assert len(E4C_CASES) == 2
    # the packed inverse is not the Jacobi diagonal: the same restart under sbicg moves
    ras, jacobi = reference["e3sm_si_ras_sbicg"], reference["e3sm_si_jacobi_sbicg"]
    for key in ("state/normalVelocity@2", "state/ssh@2", "diagnostics/SIvec_rh0"):
        assert oo.word_mismatches(ras[key], jacobi[key]), key
    # the block-Jacobi case is not the RAS restart (a cold start of one outer iteration)
    block = reference["e3sm_si_block_jacobi_cold"]
    assert oo.word_mismatches(block["state/ssh@2"], ras["state/ssh@2"])
    # on one rank nCellsHalo(2) is the owned cells: RAS and block Jacobi are one matrix
    case = _case("e3sm_si_ras_sbicg")
    as_block = split_step.run_case(dict(case, config={**case["config"], "config_btr_si_preconditioner": "block_jacobi"}))
    assert not _mismatches(as_block, ras)


#: the parallel route's stated tolerance against the serial sums (both in
#: correct mode): the largest change relative to the field's largest magnitude
SI_PARALLEL_TOLERANCE = 1e-12


def test_si_parallel_route_is_correct_mode_only():
    assert split_step.si_parallel({"config_physics_mode": "correct"})
    assert not split_step.si_parallel({"config_physics_mode": "exact"})


@pytest.mark.parametrize("name", E4B_CASES + E4C_CASES)
def test_si_parallel_route_is_within_tolerance_of_the_serial_sums(monkeypatch, name):
    """User decision 2026-12-17: in correct mode the split-implicit
    reductions are parallel block sums with the loop test on the device (and
    'ras'/'block_jacobi' take the parallel packed inverse); the serial route
    in the same mode is the reference."""
    case = _case(name)
    parallel = split_step.run_case(case, physics_mode="correct")
    monkeypatch.setattr(split_step, "si_parallel", lambda configs: False)
    serial = split_step.run_case(case, physics_mode="correct")
    moved = 0
    for key in ("state/ssh@2", "state/sshSubcycle@2", "state/normalVelocity@2", "state/layerThickness@2",
                "state/normalBarotropicVelocity@2", "diagnostics/barotropicThicknessFlux"):
        a, b = parallel[key][:-1], serial[key][:-1]
        assert np.isfinite(a).all(), key
        assert np.abs(a - b).max() <= SI_PARALLEL_TOLERANCE * np.abs(b).max(), key
        moved += int((a != b).sum())
    assert moved  # the parallel route ran (its sums are not the serial ones)


def test_si_parallel_inverse_is_the_packed_inverse():
    import cupy as cp
    for n in (1, 2, 7, 64):
        rs = np.random.RandomState(n)
        b = rs.random_sample((n, n)) - 0.5
        a = b @ b.T + n * np.eye(n)
        packed = np.concatenate([a[:j + 1, j] for j in range(n)])
        par, ser, info = cp.asarray(packed), cp.asarray(packed), cp.zeros(2, np.int32)
        assert split_step._parallel_inverse(par, n)
        split_step._launch("ocn_si_dpptrf_e3sm", 1, (ser, np.int32(n), info[:1]))
        split_step._launch("ocn_si_dpptri_e3sm", 1, (ser, np.int32(n), info[1:]))
        assert not cp.asnumpy(info).any()
        par, ser = cp.asnumpy(par), cp.asnumpy(ser)
        assert np.abs(par - ser).max() <= 1e-13 * np.abs(ser).max(), n
    # a pivot that is not positive: the matrix back as it came (the init then takes LAPACK's routines)
    a = np.diag([1.0, -1.0, 2.0])
    packed = np.concatenate([a[:j + 1, j] for j in range(3)])
    dev = cp.asarray(packed)
    assert not split_step._parallel_inverse(dev, 3)
    assert (cp.asnumpy(dev) == packed).all()


def test_redi_options_refused_by_name():
    config = _case("e3sm_redi_constant_ramp")["config"]
    for knob, value in (("config_Redi_closure", "lat_depth"), ("config_Redi_horizontal_taper", "cosine")):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, knob: value})


def test_redi_refuses_an_inconsistent_mesh(monkeypatch):
    # the random mesh's edgesOnCell are drawn apart from cellsOnEdge: E3SM's
    # per-cell Redi loops would read edges the cell is not on
    from woof.hex.mpas_ocean_e3sm import redi
    case = oo.cases("r8")[0]
    config = {**case["config"], "config_use_Redi": True}
    with pytest.raises(ConfigurationRefusal, match="config_use_Redi"):
        redi.check_mesh(case["pools"]["mesh"], config)
    good = _case("e3sm_redi_constant_ramp")
    redi.check_mesh(good["pools"]["mesh"], good["config"])
    # an edge listed twice
    mesh = {k: np.array(v, copy=True) for k, v in good["pools"]["mesh"].items()}
    mesh["edgesOnCell"][0, 1] = mesh["edgesOnCell"][0, 0]
    with pytest.raises(ConfigurationRefusal, match="config_use_Redi"):
        redi.check_mesh(mesh, good["config"])


def _short_edge_case():
    """The Redi case's mesh with one-level columns beside deep ones and one
    ocean edge without a level, and the fields ocn_tracer_hmix_Redi_tend reads."""
    case = _case("e3sm_redi_constant_ramp")
    rs = np.random.RandomState(4101)
    m = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in case["pools"]["mesh"].items()}
    nc, ne, nl = case["dims"]["nCells"], case["dims"]["nEdges"], case["dims"]["nVertLevels"]
    ml = np.where(np.arange(nc + 1) % 4 == 0, 1, nl - np.arange(nc + 1) % 3).astype(np.int32)
    ml[nc] = 0
    m["maxLevelCell"] = ml
    c1, c2 = (m["cellsOnEdge"][:, s] - 1 for s in (0, 1))
    m["maxLevelEdgeTop"] = np.minimum(ml[c1], ml[c2]).astype(np.int32)
    m["minLevelEdgeBot"] = np.ones(ne + 1, np.int32)
    ocean = np.flatnonzero((c1[:ne] < nc) & (c2[:ne] < nc) & (m["maxLevelEdgeTop"][:ne] > 1))
    m["maxLevelEdgeTop"][ocean[0]] = 0
    k = np.arange(nl)
    h = rs.uniform(5.0, 15.0, (nc + 1, nl))
    fields = {"layerThickness": h, "zMid": -np.cumsum(h, axis=1) + 0.5 * h,
              "group": rs.uniform(10.0, 20.0, (nc + 1, nl, 2))}
    for v in fields.values():
        v[k[None, :] >= ml[:, None]] = np.nan  # nothing outside a column may be read
    dry = k[None, :] >= m["maxLevelEdgeTop"][:, None]
    fields["layerThicknessEdgeMean"] = np.where(dry, np.nan, rs.uniform(5.0, 15.0, (ne + 1, nl)))
    fields["RediKappa"] = rs.uniform(100.0, 400.0, ne + 1)
    for name in ("slopeTriadUp", "slopeTriadDown", "limiterUp", "limiterDown"):
        lo, hi = (-1.0e-3, 1.0e-3) if "slope" in name else (0.0, 1.0)
        fields[name] = np.where(dry[:, None, :], np.nan, rs.uniform(lo, hi, (ne + 1, 2, nl)))
    return case, m, fields


def _redi_host(m, f, min_layers, dims, one_level=1.0):
    """ocn_tracer_hmix_Redi_tend with only the triads inside both columns
    (no quasi-monotone limiter, nothing below its floor), plain numpy;
    ``one_level`` times term 1 on the edges with one level (2: E3SM's)."""
    nc, ne, nl = dims["nCells"], dims["nEdges"], dims["nVertLevels"]
    q, z, h = f["group"], f["zMid"], f["layerThicknessEdgeMean"]
    ml, top = m["maxLevelCell"], m["maxLevelEdgeTop"]
    nt = q.shape[2]
    edge2 = np.zeros((ne + 1, nl, nt))
    for e in range(ne):
        cells = m["cellsOnEdge"][e] - 1
        for k in range(top[e]):
            for s, c in enumerate(cells):
                if k > 0:
                    edge2[e, k] += f["slopeTriadUp"][e, s, k] * (q[c, k - 1] - q[c, k]) / (z[c, k - 1] - z[c, k])
                if k + 1 < ml[c]:
                    edge2[e, k] += (f["slopeTriadDown"][e, s, k] * (q[c, k] - q[c, k + 1])
                                    / (z[c, k] - z[c, k + 1]))
            edge2[e, k] *= -0.25 * m["dvEdge"][e] * f["RediKappa"][e] * h[e, k]
        if top[e] == 1 and min(ml[cells]) < min_layers:
            edge2[e, 0] = 0.0  # one cell would apply it, the other not
    out = np.zeros((nc, nl, nt))
    for c in range(nc):
        area, flux3, kappa = m["areaCell"][c], np.zeros((nl + 1, nt)), 0.0
        diag = ml[c] >= min_layers
        for i in range(m["nEdgesOnCell"][c]):
            e = m["edgesOnCell"][c, i] - 1
            kappa += 0.25 * f["RediKappa"][e] * m["dvEdge"][e] * m["dcEdge"][e] / area
            if m["cellsOnCell"][c, i] == nc + 1:
                continue
            c1, c2 = m["cellsOnEdge"][e] - 1
            self_ = 0 if c1 == c else 1
            for k in range(top[e]):
                lim = 0.25 * sum(f[n][e, s, k] for n in ("limiterUp", "limiterDown") for s in (0, 1))
                grad = q[c2, k] - q[c1, k]
                term1 = lim * m["edgeSignOnCell"][c, i] * h[e, k] * grad * m["dvEdge"][e] / m["dcEdge"][e] \
                    * f["RediKappa"][e] / area
                out[c, k] -= term1 * (one_level if top[e] == 1 else 1.0)
                if diag:
                    out[c, k] += m["edgeSignOnCell"][c, i] * edge2[e, k] / area
                    if k > 0:
                        flux3[k] += 0.125 * m["dvEdge"][e] * (
                            f["slopeTriadDown"][e, self_, k - 1] * (q[c2, k - 1] - q[c1, k - 1])
                            + f["slopeTriadUp"][e, self_, k] * grad)
        if diag:
            out[c, :ml[c]] += kappa * (flux3[:ml[c]] - np.where(np.arange(1, ml[c] + 1)[:, None] < ml[c],
                                                                flux3[1:ml[c] + 1], 0.0)) / area
    return out


def _redi_tend(case, m, f, configs, dt=1.0):
    import cupy as cp
    nc, nl = case["dims"]["nCells"], case["dims"]["nVertLevels"]
    mesh = {k: cp.asarray(v) if isinstance(v, np.ndarray) and v.ndim and not k.endswith("Array") else v
            for k, v in m.items()}
    tend = cp.zeros((nc + 1, nl, f["group"].shape[2]))
    d = {k: cp.asarray(v) for k, v in f.items()}
    redi.tracer_tend(dt=dt, mesh=mesh, layer_thickness=d["layerThickness"], group=d["group"], tend=tend,
                     diagnostics=d, configs=configs, is_active=False, launch=split_step._launch)
    return cp.asnumpy(tend)


def test_redis_short_edges_keep_to_their_columns():
    """woof_e3sm_redi_short_edges = 'column': with NaN in every word outside
    the columns, one-level edges and an edge without a level give the
    definition's tendency; exact mode refuses the mesh."""
    case, m, f = _short_edge_case()
    base = {**case["config"], "config_Redi_min_layers_diag_terms": 3,
            "config_Redi_use_quasi_monotone_limiter": False, "config_Redi_limit_term1": True}
    exact = {**base, "config_physics_mode": "exact"}
    correct = {**base, "config_physics_mode": "correct"}
    with pytest.raises(ConfigurationRefusal, match="woof_e3sm_redi_short_edges"):
        redi.check_mesh(m, exact)
    redi.check_mesh(m, correct)
    out, ref = _redi_tend(case, m, f, correct), _redi_host(m, f, 3, case["dims"])
    nc = case["dims"]["nCells"]
    wet = np.arange(out.shape[1])[None, :] < m["maxLevelCell"][:nc, None]
    assert np.isfinite(out[:nc][wet]).all()
    np.testing.assert_allclose(out[:nc][wet], ref[wet], rtol=1e-11, atol=1e-13 * np.abs(ref[wet]).max())
    assert not out[:nc][~wet].any()
    # the quasi-monotone limiter reads no word outside a column either: the
    # words there move nothing (its min and max would drop a NaN)
    limited = [_redi_tend(case, m, {k: np.where(np.isnan(v), fill, v) for k, v in f.items()},
                          {**correct, "config_Redi_use_quasi_monotone_limiter": True}, dt=1.0e6)
               for fill in (1.0e30, -1.0e30)]
    assert not oo.word_mismatches(limited[0][:nc][wet], limited[1][:nc][wet])
    assert np.abs(limited[0][:nc][wet]).max() < 1.0
    assert oo.word_mismatches(limited[0][:nc][wet], out[:nc][wet])


def test_redis_short_edges_conserve_the_tracer():
    """What one cell gains another loses, one-level edges at deep columns
    included, on a mesh whose neighbours and signs follow its edges (the
    drawn ones do not)."""
    case, m, f = _short_edge_case()
    nc = case["dims"]["nCells"]
    lists = [set(m["edgesOnCell"][c, :m["nEdgesOnCell"][c]].tolist()) for c in range(nc)]
    mixed = 0
    for c in range(nc):
        for i in range(m["nEdgesOnCell"][c]):
            edge = m["edgesOnCell"][c, i]
            c1, c2 = m["cellsOnEdge"][edge - 1] - 1
            other = c2 if c1 == c else c1
            both = other < nc and other != c and edge in lists[other]
            m["cellsOnCell"][c, i] = other + 1 if both else nc + 1
            m["edgeSignOnCell"][c, i] = -1 if c1 == c else 1
            mixed += both and m["maxLevelEdgeTop"][edge - 1] == 1 and m["maxLevelCell"][c] >= 3
    assert mixed > 10
    config = {**case["config"], "config_physics_mode": "correct", "config_Redi_min_layers_diag_terms": 3,
              "config_Redi_use_quasi_monotone_limiter": False}
    amount = _redi_tend(case, m, f, config)[:nc] * m["areaCell"][:nc, None, None]
    assert (np.abs(amount.sum(axis=(0, 1))) < 1.0e-12 * np.abs(amount).sum(axis=(0, 1))).all()


def _one_level_edges(case, m):
    """The ocean edges with one level, and the cells beside them."""
    nc, ne = case["dims"]["nCells"], case["dims"]["nEdges"]
    cells = m["cellsOnEdge"][:ne] - 1
    one = (m["maxLevelEdgeTop"][:ne] == 1) & (cells < nc).all(axis=1)
    assert one.sum() > 10
    return np.flatnonzero(one), np.unique(cells[one])


def _both_counts(case, m, f, config):
    return [_redi_tend(case, m, f, {**config, redi.ONE_LEVEL_KEY: v}) for v in ("twice", "once")]


def _redi_config(case, **over):
    return {**case["config"], "config_physics_mode": "correct", "config_Redi_min_layers_diag_terms": 3,
            "config_Redi_use_quasi_monotone_limiter": False, "config_Redi_limit_term1": True, **over}


def test_a_one_level_edge_gets_redis_along_layer_flux_once():
    """woof_e3sm_redi_one_level_edges: 'twice' is E3SM's double term 1,
    'once' (correct mode) the definition's; only the top level of the cells
    beside a one-level edge moves."""
    case, m, f = _short_edge_case()
    config, nc = _redi_config(case), case["dims"]["nCells"]
    wet = np.arange(case["dims"]["nVertLevels"])[None, :] < m["maxLevelCell"][:nc, None]
    twice, once = _both_counts(case, m, f, config)
    assert not oo.word_mismatches(_redi_tend(case, m, f, config), once)  # correct mode's value
    for out, count in ((twice, 2.0), (once, 1.0)):
        ref = _redi_host(m, f, 3, case["dims"], count)
        np.testing.assert_allclose(out[:nc][wet], ref[wet], rtol=1e-11, atol=1e-13 * np.abs(ref[wet]).max())
    _, beside = _one_level_edges(case, m)
    moved = np.argwhere((twice != once).any(axis=2))
    assert set(moved[:, 1]) == {0} and set(moved[:, 0]) <= set(beside) and len(moved) > 10


def test_the_one_level_correction_leaves_every_other_edge():
    """With no diffusivity on the one-level edges every other edge gives the
    same words in both values, limiter on or off, and so does a mesh
    without a one-level edge."""
    case, m, f = _short_edge_case()
    one, _ = _one_level_edges(case, m)
    kappa = f["RediKappa"].copy()
    kappa[one] = 0.0
    filled = {k: np.nan_to_num(v, nan=0.0) for k, v in f.items()}
    deep = {**m, "maxLevelEdgeTop": np.where(m["maxLevelEdgeTop"] == 1, 0, m["maxLevelEdgeTop"]).astype(np.int32)}
    for limiter in (False, True):
        config = _redi_config(case, config_Redi_use_quasi_monotone_limiter=limiter)
        for mesh, kappas in ((m, kappa), (deep, f["RediKappa"])):
            twice, once = _both_counts(case, mesh, {**filled, "RediKappa": kappas}, config)
            assert np.abs(once).max() > 0.0
            assert not oo.word_mismatches(twice, once)


def test_a_one_level_edge_moves_tracer_from_one_cell_to_the_other():
    """One edge alone with a diffusivity: what its first cell loses the
    second gains, and down the gradient."""
    case, m, f = _short_edge_case()
    nc, seen = case["dims"]["nCells"], 0
    for e in _one_level_edges(case, m)[0]:
        c1, c2 = m["cellsOnEdge"][e] - 1
        slots = [np.flatnonzero(m["edgesOnCell"][c, :m["nEdgesOnCell"][c]] == e + 1) for c in (c1, c2)]
        if c1 == c2 or any(len(s) != 1 for s in slots):
            continue
        mesh = {**m, "edgeSignOnCell": m["edgeSignOnCell"].copy()}
        mesh["edgeSignOnCell"][c1, slots[0]], mesh["edgeSignOnCell"][c2, slots[1]] = -1, 1
        kappa = np.zeros_like(f["RediKappa"])
        kappa[e] = 300.0
        out = _redi_tend(case, mesh, {**f, "RediKappa": kappa}, _redi_config(
            case, config_Redi_min_layers_diag_terms=100, config_Redi_limit_term1=False))[:nc, 0]
        flux = 300.0 * f["layerThicknessEdgeMean"][e, 0] * m["dvEdge"][e] / m["dcEdge"][e] \
            * (f["group"][c2, 0] - f["group"][c1, 0])
        np.testing.assert_allclose(out[c1] * m["areaCell"][c1], flux, rtol=1e-12)
        np.testing.assert_allclose(out[c2] * m["areaCell"][c2], -flux, rtol=1e-12)
        assert not np.delete(out, (c1, c2), axis=0).any()
        seen += 1
        if seen == 4:
            break
    assert seen == 4


def test_a_one_level_edge_agrees_with_the_same_level_of_a_deeper_one():
    """The columns' top level alone, and with the same level again below it:
    the top level's tendency has the same words (E3SM's is twice it)."""
    case, m, f = _short_edge_case()
    nl = case["dims"]["nVertLevels"]
    config = _redi_config(case, config_Redi_min_layers_diag_terms=100)
    out = {}
    for levels in (1, 2, 3):
        mesh = {**m, "maxLevelCell": np.minimum(m["maxLevelCell"], 1) * levels,
                "maxLevelEdgeTop": np.minimum(m["maxLevelEdgeTop"], 1) * levels}
        # every level the top one's words (the level axis is the last, before the group's tracers)
        fields = {k: v if v.ndim == 1 else np.repeat(np.take(v, [0], axis=axis), nl, axis=axis)
                  for k, v in f.items() for axis in (1 if k == "group" else v.ndim - 1,)}
        fields["zMid"] = -np.cumsum(fields["layerThickness"], axis=1)
        out[levels] = [x[:, 0] for x in _both_counts(case, mesh, fields, config)]
    assert np.abs(out[1][1]).max() > 0.0
    for deeper in (2, 3):
        assert not oo.word_mismatches(out[1][1], out[deeper][1])
        assert not oo.word_mismatches(out[deeper][0], out[deeper][1])
    np.testing.assert_allclose(out[1][0], 2.0 * out[1][1], rtol=1e-12)


def test_exact_mode_keeps_e3sms_double_term_on_one_level_edges(reference):
    """The oracle's own case has one-level edges: exact mode gives E3SM's
    words, which 'once' does not."""
    case = _case("e3sm_one_level_edges_redi")
    _one_level_edges(case, case["pools"]["mesh"])
    want, name = reference[case["name"]], "tracers/activeTracers@2"
    assert not oo.word_mismatches(split_step.run_case(case)[name], want[name])
    once = split_step.run_case({**case, "config": {**case["config"], redi.ONE_LEVEL_KEY: "once"}})
    assert oo.word_mismatches(once[name], want[name])
    with pytest.raises(ConfigurationRefusal, match=redi.ONE_LEVEL_KEY):
        split_step.check_config({**case["config"], redi.ONE_LEVEL_KEY: "half"})


def test_exact_mode_refuses_a_one_level_edge_at_a_deep_column():
    case, m, _ = _short_edge_case()
    config = {**case["config"], "config_physics_mode": "exact"}
    c1, c2 = (m["cellsOnEdge"][:, s] - 1 for s in (0, 1))
    m["maxLevelEdgeTop"] = np.minimum(m["maxLevelCell"][c1], m["maxLevelCell"][c2]).astype(np.int32)  # no empty edge
    with pytest.raises(ConfigurationRefusal, match="woof_e3sm_redi_short_edges"):
        redi.check_mesh(m, {**config, "config_Redi_min_layers_diag_terms": 3})
    redi.check_mesh(m, {**config, "config_Redi_min_layers_diag_terms": 100})  # no diagonal terms, no such read


def test_redi_on_a_one_level_mesh():
    """One level: no triad at all, whatever the diagonal terms' minimum."""
    case, m, f = _short_edge_case()
    nc, ne = case["dims"]["nCells"], case["dims"]["nEdges"]
    one = {**case, "dims": {**case["dims"], "nVertLevels": 1}}
    m = {**m, "nVertLevels": 1, "maxLevelCell": np.minimum(m["maxLevelCell"], 1),
         "maxLevelEdgeTop": np.minimum(m["maxLevelEdgeTop"], 1)}
    f = {k: v[..., :1].copy() if v.shape[0] == ne + 1 and v.ndim > 1 else v[:, :1].copy() if v.ndim > 1 else v
         for k, v in f.items()}
    configs = {**case["config"], "config_Redi_min_layers_diag_terms": 1, "config_physics_mode": "correct",
               "config_Redi_use_quasi_monotone_limiter": False, "config_Redi_limit_term1": True}
    with pytest.raises(ConfigurationRefusal, match="config_use_Redi"):
        redi.check_mesh(m, {**configs, "config_physics_mode": "exact"})
    redi.check_mesh(m, configs)
    ref = _redi_host(m, f, 1, one["dims"])
    np.testing.assert_allclose(_redi_tend(one, m, f, configs)[:nc], ref, rtol=1e-11,
                               atol=1e-13 * np.abs(ref).max())


def test_redi_in_exact_mode_needs_the_glibc_opt_in(monkeypatch):
    from woof.hex.mpas_ice import rkind
    config = _case("e3sm_redi_limiter")["config"]
    monkeypatch.setattr(rkind, "trig64", lambda: False)
    with pytest.raises(ConfigurationRefusal, match="config_use_Redi"):
        split_step.check_config({**config, "config_physics_mode": "exact"})
    split_step.check_config({**config, "config_physics_mode": "correct"})


def test_redi_in_correct_mode_runs(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    out = split_step.run_case(_case("e3sm_gm_redi_rossby"), physics_mode="correct")
    assert np.isfinite(out["tracers/activeTracers@2"][:-1]).all()


def test_the_mld_reference_correction(monkeypatch):
    # every column shallower than the reference depth: E3SM's first column reads
    # an uninitialised reference ('carry' refuses), 'column' takes the whole column
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = _case("e3sm_gm_eden_greatbatch_submeso")
    deep = {**case["config"], "config_eddyMLD_reference_depth": 1.0e6}
    with pytest.raises(ConfigurationRefusal, match="woof_e3sm_eddy_mld_reference"):
        split_step.run_case(dict(case, config=deep))
    out = split_step.run_case(dict(case, config={**deep, "woof_e3sm_eddy_mld_reference": "column"}))
    max_level = case["pools"]["mesh"]["maxLevelCell"]
    n = len(max_level) - 1
    assert (out["diagnostics/indMLD"][:n] == max_level[:n]).all()
    assert np.isfinite(out["diagnostics/dThreshMLD"][:n]).all()


def test_constant_forced_in_exact_mode_needs_the_glibc_opt_in(monkeypatch):
    from woof.hex.mpas_ice import rkind
    config = _case("e3sm_linear_forced_loglaw")["config"]
    monkeypatch.setattr(rkind, "trig64", lambda: False)
    with pytest.raises(ConfigurationRefusal, match="WOOF_GLIBC239_LIBM64=1"):
        split_step.check_config({**config, "config_physics_mode": "exact"})
    split_step.check_config({**config, "config_physics_mode": "correct"})


def test_constant_forced_in_correct_mode_takes_the_correctly_rounded_trig(monkeypatch, reference):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    case = _case("e3sm_linear_forced_loglaw")
    out = split_step.run_case(case, physics_mode="correct")
    assert np.isfinite(out["state/normalVelocity@2"]).all()


def test_the_implicit_top_drag_without_land_ice_is_the_defaults(reference):
    # E3SM's top drag acts through landIceEdgeFraction, 0 without land-ice pressure
    case = _case("e3sm_split_defaults")
    case["config"] = {**case["config"], "config_use_implicit_top_drag": True,
                      "config_implicit_top_drag_coeff": 4.0e-3}
    assert not _mismatches(split_step.run_case(case), reference["e3sm_split_defaults"])


def test_e1_options_refused_by_name():
    config = oo.cases("r8")[0]["config"]
    for knob, value in (("config_eos_type", "teos10"), ("config_pressure_gradient_type", "MontgomeryPotential"),
                        ("config_pressure_gradient_type", "Jacobian_from_TS"),
                        ("config_implicit_bottom_drag_type", "quadratic"), ("config_bottom_drag_mode", "both")):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**config, knob: value})
    # the top drag needs the constant implicit bottom drag; bottomDrag needs its package
    for extra in ({"config_implicit_bottom_drag_type": "loglaw"}, {"config_bottom_drag_mode": "explicit"}):
        with pytest.raises(ConfigurationRefusal, match="config_use_implicit_top_drag"):
            split_step.check_config({**config, "config_use_implicit_top_drag": True, **extra})
    for kind in ("spatially-variable", "mannings"):
        with pytest.raises(ConfigurationRefusal, match="config_use_variable_drag"):
            split_step.check_config({**config, "config_implicit_bottom_drag_type": kind,
                                     "config_use_variable_drag": False})


def test_a_drag_without_its_fields_is_refused():
    from woof.hex.mpas_ocean_e3sm import vmix
    case = _case("e3sm_mannings_vegetation")
    forcing, config = dict(case["pools"]["forcing"]), case["config"]
    vmix.check_forcing(forcing, config)
    del forcing["vegetationHeight"]
    with pytest.raises(ConfigurationRefusal, match="vegetationHeight"):
        vmix.check_forcing(forcing, config)
    forcing = dict(case["pools"]["forcing"], vegetationMask=forcing["vegetationMask"].astype(np.int64))
    with pytest.raises(ConfigurationRefusal, match="int32"):
        vmix.check_forcing(forcing, config)


def test_the_gate_sees_a_changed_word(reference):
    # one input word moved one ulp changes the step's words: the gate is not vacuous
    case = oo.cases("r8")[0]
    h = case["pools"]["state"]["layerThickness"]
    h[3, 2] = np.nextafter(h[3, 2], np.inf)
    out = split_step.run_case(case)
    ref = reference[case["name"]]
    assert oo.word_mismatches(out["state/layerThickness@2"], ref["state/layerThickness@2"])


@pytest.mark.parametrize("module, original, mutated, field, name", [
    # E3SM's horizontal limiter bound (the upwind value plus dt*flux/hProv) in v8.4.2's grouping
    ("woof.hex.mpas_ocean_e3sm.tracer_advection", "const rk minNew = A(upwindNew, M(M(dt, fout), hProvInv[t]));",
     "const rk minNew = M(A(M(tracerCur[t], layerThickness[t]), M(dt, A(work, fout))), hProvInv[t]);",
     "tracersTend/activeTracersTend", "e3sm_split_defaults"),
    # E3SM's density-only equation of state (a quotient) as the routine with the coefficients forms it
    ("woof.hex.mpas_ocean.eos_v842", "quotient ? D(M(A(unt0, RHO_S), BULK_MOD), S(BULK_MOD, p)) : rho",
     "rho", "diagnostics/potentialDensity", "e3sm_split_defaults"),
    # E1: Wright's pressure from the level below the displaced one; the ssh gradient's
    # reciprocal spacing; the vegetation's von Karman constant; the explicit drag's grouping
    ("woof.hex.mpas_ocean_e3sm.diagnostics", "int kp = k + 1 + kDisplaced;", "int kp = k + 1;",
     "diagnostics/displacedDensity", "e3sm_wright_sshgrad_rayleigh"),
    ("woof.hex.mpas_ocean_e3sm.split_step", "const rk inv = D(1.0, dcEdge[e]);", "const rk inv = D(1.0, A(dcEdge[e], 1e-9));",
     "state/normalVelocity@2", "e3sm_wright_sshgrad_rayleigh"),
    ("woof.hex.mpas_ocean_e3sm.split_step", "const rk vk = 0.4;", "const rk vk = 0.41;",
     "forcing/vegetationManning", "e3sm_mannings_vegetation"),
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "D(M(M(dragCoeff, ke), normalVelocity[i]), layerThickEdgeDrag[i])",
     "M(dragCoeff, D(M(ke, normalVelocity[i]), layerThickEdgeDrag[i]))",
     "tend/normalVelocity", "e3sm_explicit_drag"),
    # E4a: AB2 without the old Coriolis term; the recomputed edge thickness's weight a hair off
    ("woof.hex.mpas_ocean_e3sm.split_step", "M(dt05, A(tendOld[b + k], corOld[b + k]))",
     "M(dt05, tendOld[b + k])", "state/normalVelocity@2", "e3sm_ab2_defaults"),
    ("woof.hex.mpas_ocean_e3sm.split_step", "layerThickEdgeFlux[b + k] = A(M(0.25, A(hNew[c1 * nl + k], hNew[c2 * nl + k])),",
     "layerThickEdgeFlux[b + k] = A(M(0.2500001, A(hNew[c1 * nl + k], hNew[c2 * nl + k])),",
     "state/layerThickness@2", "e3sm_ab2_defaults"),
    # W04: RK4's masked update regrouped
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "out[j] = M(M((rk)edgeMask[j], A(u[j], M(w, tend[j]))), S(1.0, wettingVelocityFactor[j]));",
     "const rk v = M((rk)edgeMask[j], A(u[j], M(w, tend[j]))); out[j] = S(v, M(v, wettingVelocityFactor[j]));",
     "state/normalVelocity@2", "e3sm_rk4_wetting_factor"),
    # W04: the subcycle's weighted velocity regrouped (the predictor's and the SSH corrector's kernel); the
    # cold start's mean by a reciprocal
    ("woof.hex.mpas_ocean_e3sm.split_step", "velTemp[e] = A(M(S(1.0, gam1), btrSubCur[e]), M(gam1, btrSubNew[e]));",
     "velTemp[e] = A(btrSubCur[e], M(gam1, S(btrSubNew[e], btrSubCur[e])));",
     "state/normalVelocity@2", "e3sm_split_ssh2_upwind_gam3"),
    ("woof.hex.mpas_ocean_e3sm.split_step", "const rk v = D(sum, thick);", "const rk v = M(sum, D(1.0, thick));",
     "state/normalBarotropicVelocity", "e3sm_split_cold_start"),
    # E4b: partition match's sums without Knuth's low word; the Jacobi diagonal's area term regrouped;
    # the inner solve's lagged area term regrouped
    ("woof.hex.mpas_ocean_e3sm.split_step", "const rk t2 = A(A(S(hi, e), S(prod, S(t1, e))), lo);",
     "const rk t2 = A(S(hi, e), S(prod, S(t1, e)));", "state/sshSubcycle@2", "e3sm_si_partition_match"),
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "const rk temp = S(p, M(D(4.0, M(gravity, glibc_pow(dt, 2.0))), areaCell[c]));",
     "const rk temp = S(p, D(M(4.0, areaCell[c]), M(gravity, glibc_pow(dt, 2.0))));",
     "state/sshSubcycle@2", "e3sm_si_jacobi_sbicg"),
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "const rk lagArea = lagged ? M(M(r1dts, sshLag[c]), areaCell[c]) : curArea;",
     "const rk lagArea = lagged ? M(r1dts, M(sshLag[c], areaCell[c])) : curArea;",
     "state/normalVelocity@2", "e3sm_si_none_cold_filter"),
    # E4b leftovers: sbicg's scalar algebra regrouped (gamma1's last term, beta1 as one quotient),
    # caught on the unpreconditioned case, whose inner solves take ten iterations (the
    # Jacobi cases converge in one, before beta1 or gamma1 is read). resid's omega0**2 is not
    # listed: glibc's pow(x, 2) is x*x correctly rounded, so a regrouping there moves only the
    # loop test's last bits, and the iteration count does not change
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "const rk gamma1 = A(S(g[5], M(omega0, g[6])), M(M(omega0, alpha0), g[7]));",
     "const rk gamma1 = A(S(g[5], M(omega0, g[6])), M(omega0, M(alpha0, g[7])));",
     "state/sshSubcycle@2", "e3sm_si_none_cold_filter"),
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "const rk beta1 = M(D(alpha0, omega0), D(rho1, cst[SI_RHO0]));",
     "const rk beta1 = D(M(alpha0, rho1), M(omega0, cst[SI_RHO0]));",
     "state/sshSubcycle@2", "e3sm_si_none_cold_filter"),
    # E4c: DPPTRF's substitution multiplying by the pivot's reciprocal; DSPMV's TEMP2 summed
    # from the far end
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "temp = D(temp, ap[kk + j - 2]);",
     "temp = M(temp, D(1.0, ap[kk + j - 2]));",
     "state/sshSubcycle@2", "e3sm_si_ras_sbicg"),
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "for (int k = 1; k <= I - 1; ++k) temp2 = A(temp2, M(ap[kk + k - 1], in[k - 1]));",
     "for (int k = I - 1; k >= 1; --k) temp2 = A(temp2, M(ap[kk + k - 1], in[k - 1]));",
     "state/sshSubcycle@2", "e3sm_si_ras_sbicg"),
    # W03: the fresh water's sum with the icebergs last; the kites' mean by a reciprocal
    ("woof.hex.mpas_ocean_e3sm.split_step", "icebergFreshWaterFlux[c]), iceRunoffFlux[c]);",
     "iceRunoffFlux[c]), icebergFreshWaterFlux[c]);", "forcing/surfaceThicknessFlux", "e3sm_bulk_jerlov"),
    ("woof.hex.mpas_ocean_e3sm.split_step", "zonal = D(zonal, areaSum);", "zonal = M(zonal, D(1.0, areaSum));",
     "forcing/surfaceStress", "e3sm_bulk_ab2_eke_ohlmann"),
    # W03: the ideal age's mask on every level, as v8.4.2's
    ("woof.hex.mpas_ocean_e3sm.split_step", "k == minLevelCell[c] - 1 ? M(idealAgeMask", "true ? M(idealAgeMask",
     "tracersTend/activeTracersTend", "e3sm_ideal_age_split"),
    # E2b: Redi's term-2 gradient as slope*(dT/dZ) rather than Fortran's (slope*dT)/dZ
    ("woof.hex.mpas_ocean_e3sm.split_step",
     "D(M(sl, S(E3_T(k1, cell, t), E3_T(k2, cell, t))), S(E3_Z(k1, cell), E3_Z(k2, cell)))",
     "M(sl, D(S(E3_T(k1, cell, t), E3_T(k2, cell, t)), S(E3_Z(k1, cell), E3_Z(k2, cell))))",
     "tracersTend/activeTracersTend", "e3sm_redi_constant_ramp"),
])
def test_a_mutated_lane_is_caught(monkeypatch, reference, module, original, mutated, field, name):
    import importlib
    mod = importlib.import_module(module)
    real = mod.module_source
    source = real("r8") if module.endswith("eos_v842") else real()
    assert source.count(original) == 1
    monkeypatch.setattr(mod, "module_source", lambda *a: real(*a).replace(original, mutated))
    if name in E2B_CASES + list(BULK_CASES):
        monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    mod._module_on.cache_clear()
    try:
        case = _case(name)
        out = split_step.run_case(case)
        assert oo.word_mismatches(out[field], reference[case["name"]][field]) > 0
    finally:
        mod._module_on.cache_clear()


def test_correct_mode_and_each_correction(reference):
    case = oo.cases("r8")[0]
    ref = reference[case["name"]]
    nl = ref["diagnostics/zMid"].shape[1]
    correct = split_step.run_case(case, physics_mode="correct")
    assert oo.word_mismatches(correct["state/ssh@2"], ref["state/ssh@2"])   # the r8 gravity
    # each E3SM correction alone in exact mode moves only its own fields
    for key, value, fields in (
            ("woof_e3sm_ri_unset_levels", "fill", {"diagnostics/RiTopOfCell"}),
            ("woof_e3sm_vmix_bottom_interface", "zero", {"diagnostics/vertDiffTopOfCell",
                                                         "diagnostics/vertViscTopOfEdge"})):
        one = dict(case, config={**case["config"], key: value})
        out = split_step.run_case(one)
        moved = {k for k in ref if k in out and oo.word_mismatches(out[k], ref[k])}
        assert moved == fields, (key, moved)
    ri = split_step.run_case(dict(case, config={**case["config"], "woof_e3sm_ri_unset_levels": "fill"}))
    # the cells (the last row is the missing element)
    assert (ri["diagnostics/RiTopOfCell"][:-1, 0] == 100.0).all()
    assert (ref["diagnostics/RiTopOfCell"][:-1, 0] == 1e14).all()
    vm = split_step.run_case(dict(case, config={**case["config"], "woof_e3sm_vmix_bottom_interface": "zero"}))
    assert (vm["diagnostics/vertDiffTopOfCell"][:-1, nl] == 0).all()
    for key in ("woof_e3sm_ri_unset_levels", "woof_e3sm_vmix_bottom_interface"):
        with pytest.raises(ConfigurationRefusal, match=key):
            split_step.check_config({**case["config"], key: "both"})


def test_unported_options_are_refused_by_name():
    from woof.hex.mpas_ocean_e3sm import tendency, tracer_advection, vmix
    case = oo.cases("r8")[0]
    flips = [(k, not v) for k, v in split_step.NOT_COMPILED.items()]
    for table in (tendency.NOT_CARRIED, tendency.TRACER_NOT_CARRIED, vmix.NOT_CARRIED,
                  split_step.AVERAGE_NOT_CARRIED):
        flips += [(k, "other" if isinstance(v, str) else not v) for k, v in table.items()]
    flips += [("config_time_integrator", "LTS"), ("woof_e3sm_filter_btr_tend", "other"), ("config_vert_advection_method", "remap"),
              ("config_flux_limiter", "none"), ("config_horiz_tracer_adv_order", 2),
              ("woof_e3sm_ab2_filtered_thickness", "other"), ("config_use_highFreqThick_del2", True)]
    for knob, value in flips:
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**case["config"], "config_use_freq_filtered_thickness": True, knob: value})
    assert tracer_advection.orders({"config_horiz_tracer_adv_order": 4, "config_vert_tracer_adv_flux_order": 4}) \
        == (0.0, 4)


def test_an_exact_mode_sphere_without_glibc_trig_is_refused(monkeypatch):
    from woof.hex.mpas_ice import rkind
    case = oo.cases("r8")[0]
    monkeypatch.setattr(rkind, "trig64", lambda: False)
    with pytest.raises(ConfigurationRefusal, match="WOOF_GLIBC239_LIBM64=1"):
        split_step.check_config({**case["config"], "mesh:on_a_sphere": True, "config_physics_mode": "exact"})
    # corrected mode runs it on the correctly rounded cos and sin
    split_step.check_config({**case["config"], "mesh:on_a_sphere": True, "config_physics_mode": "correct"})


def test_columns_below_the_top_are_refused():
    import cupy as cp

    from woof.hex.mpas_ocean_e3sm import tendency
    case = oo.cases("r8")[0]
    mesh = {k: cp.asarray(np.asarray(v)) if isinstance(v, np.ndarray) else v
            for k, v in case["pools"]["mesh"].items()}
    tendency.check_mesh(mesh)
    mesh["minLevelCell"] = mesh["minLevelCell"].copy()
    mesh["minLevelCell"][0] = 2
    with pytest.raises(ConfigurationRefusal, match="minLevelCell"):
        tendency.check_mesh(mesh)


def test_registry_defaults_table():
    table = json.loads((ROOT / "woof" / "hex" / "mpas_ocean_e3sm" / "data" / "registry-defaults.json")
                       .read_text(encoding="utf-8"))
    assert len(table) == 482
    assert not [name for name in table if name.startswith("config_AM_")]
    assert {row["type"] for row in table.values()} == {"logical", "real", "character", "integer"}
    assert table["config_time_integrator"]["default"] == "split_explicit_ab2"
    # every case sends every option at its type
    case = oo.cases("r8")[0]
    py = {"real": float, "integer": int, "logical": bool, "character": str}
    for name, row in table.items():
        assert type(case["config"][name]) is py[row["type"]], name


def test_build_lists_only_pinned_sources():
    pinned = {line.split()[1] for line in (TOOLS / "SOURCES.sha256").read_text(encoding="utf-8").splitlines()
              if line and not line.startswith("#")}
    build = (TOOLS / "build.sh").read_text(encoding="utf-8")
    units = re.search(r"units=\(\n(.*?)\n\)", build, re.S).group(1).split()
    for unit in units:
        if unit != "STANDINS":
            assert f"components/mpas-ocean/src/{unit}.F" in pinned, unit
    assert "components/mpas-ocean/src/Registry.xml" in pinned
    assert "components/mpas-framework/src/framework/mpas_constants.F" in pinned
    # the vendored Reference LAPACK (plan E4c): every routine build.sh compiles, as pinned
    lapack = TOOLS / "lapack"
    sums = dict(reversed(line.split()) for line in (lapack / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    routines = re.search(r"for unit in (lsame[^;]*); do", build).group(1).split()
    for unit in routines:
        digest = hashlib.sha256((lapack / f"{unit}.f").read_bytes()).hexdigest()
        assert sums[f"{unit}.f"] == digest, unit


@pytest.mark.skipif(not os.environ.get("E3SM_SOURCE_ROOT"), reason="E3SM_SOURCE_ROOT (E3SM v3.2.0) not set")
def test_registry_defaults_regenerate(tmp_path):
    ocean = Path(os.environ["E3SM_SOURCE_ROOT"]) / "components" / "mpas-ocean" / "src"
    processed = tmp_path / "Registry_processed.xml"
    with open(processed, "w") as fh:
        subprocess.run([os.environ.get("CPP", "cpp"), "-P", "-traditional", "-DEXCLUDE_INIT_MODE", "Registry.xml"],
                       cwd=ocean, stdout=fh, check=True)
    out = tmp_path / "defaults.json"
    subprocess.run([sys.executable, str(TOOLS / "registry_defaults.py"), str(processed), str(out)], check=True)
    assert out.read_bytes() == (ROOT / "woof" / "hex" / "mpas_ocean_e3sm" / "data"
                                / "registry-defaults.json").read_bytes()


# --- the values no column owns (outside_columns) --------------------------------

OUTSIDE = ("e3sm_outside_zero_split", "e3sm_outside_zero_rk4")


def _filled(name: str) -> dict:
    """The zero case with E3SM's velocity fill and drawn values put back outside the water."""
    case = _case(name)
    m, state, forcing = (case["pools"][p] for p in ("mesh", "state", "forcing"))
    level, rs = np.arange(1, case["dims"]["nVertLevels"] + 1)[None, :], np.random.RandomState(11)
    h, u = np.array(state["layerThickness"]), np.array(state["normalVelocity"])
    h[level > np.asarray(m["maxLevelCell"])[:, None]] = 57.0
    u[level > np.asarray(m["maxLevelEdgeBot"])[:, None]] = -1.0e34
    state.update(layerThickness=h, normalVelocity=u)
    for pool, field in ((state, "layerThickness"), (state, "layerThickness@2"), (forcing, "windStressZonal"),
                        (forcing, "windStressMeridional")):
        pool[field] = np.array(pool[field])
        pool[field][-1] = 1.0 + rs.random_sample(np.shape(pool[field][-1]))
    return case


@pytest.mark.parametrize("name", OUTSIDE)
def test_zero_outside_the_columns_takes_the_fill_out_of_the_step(monkeypatch, reference, name):
    """'zero' on inputs that hold E3SM's fill gives E3SM's own words for zeros there; 'given', as E3SM, does not."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = _filled(name)
    assert np.isnan(split_step.run_case(case)["state/normalVelocity@2"][:-1]).any()
    config = {**case["config"], "woof_e3sm_outside_columns": "zero"}
    assert not _mismatches(split_step.run_case({**case, "config": config}), reference[name])


def _with_velocity(case: dict, where, value) -> dict:
    """``case`` with ``value`` for the velocity where ``where(level, top, bottom)`` holds (real edges)."""
    m, state = case["pools"]["mesh"], case["pools"]["state"]
    level = np.arange(1, case["dims"]["nVertLevels"] + 1)[None, :]
    top, bottom = (np.asarray(m[n])[:, None] for n in ("maxLevelEdgeTop", "maxLevelEdgeBot"))
    mask = np.broadcast_to(where(level, top, bottom), np.shape(state["normalVelocity"])).copy()
    mask[-1] = False
    out = {**case, "pools": {**case["pools"], "state": {
        **state, "normalVelocity": np.where(mask, value, state["normalVelocity"])}}}
    return out


def _below_both(level, top, bottom):
    return level > bottom


def _keyed(case: dict, value) -> dict:
    return {**case, "config": {**case["config"], "woof_e3sm_outside_columns": value}}


FILL_FATE = ("e3sm_split_defaults", "e3sm_rk4_defaults", "e3sm_si_jacobi_sbicg")


@pytest.mark.parametrize("name", FILL_FATE)
def test_the_velocity_fill_spoils_e3sms_step_and_correct_mode_clears_it(monkeypatch, name):
    """Exact mode gives E3SM's NaN (the split-implicit solver stops); correct
    mode gives the words of the same start with zeros there, warns and
    records the count; 'given' in correct mode refuses."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    zeros, filled = (_with_velocity(_case(name), _below_both, v) for v in (0.0, -1.0e34))
    owned = np.arange(1, zeros["dims"]["nVertLevels"] + 1)[None] <= np.asarray(
        zeros["pools"]["mesh"]["maxLevelEdgeTop"])[:, None]
    try:
        assert np.isnan(split_step.run_case(filled)["state/normalVelocity@2"][:-1][owned[:-1]]).any()
    except RuntimeError as error:
        assert "exceed E3SM's maximum" in str(error)
    with pytest.warns(UserWarning, match="fill value"):
        out = split_step.run_case(filled, physics_mode="correct")
    assert np.isfinite(out["state/normalVelocity@2"][:-1][owned[:-1]]).all()
    assert not _mismatches(out, split_step.run_case(zeros, physics_mode="correct"))
    with pytest.raises(ConfigurationRefusal, match="fill value"):
        split_step.run_case(_keyed(filled, "given"), physics_mode="correct")
    with pytest.warns(UserWarning, match="fill value"):  # the key alone, in exact mode
        assert not _mismatches(split_step.run_case(_keyed(filled, "fill")), split_step.run_case(zeros))


@pytest.mark.parametrize("name", [row[0] for row in oo.CASES])
def test_the_fill_correction_changes_no_accepted_start(monkeypatch, name):
    """Every case in correct mode: 'given' and the default give the same words
    as drawn, and again with the fill wherever 'given' accepts it; the starts
    'given' refuses run as if zeros were there."""
    import warnings
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = _case(name)
    if case["config"].get("config_use_cvmix_tidal_mixing"):
        pytest.skip("refused in correct mode")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert not _mismatches(split_step.run_case(case, physics_mode="correct"),
                               split_step.run_case(_keyed(case, "given"), physics_mode="correct"))
        filled = _with_velocity(case, _below_both, -1.0e34)
        try:
            given = split_step.run_case(_keyed(filled, "given"), physics_mode="correct")
        except ConfigurationRefusal as refusal:
            assert "fill value" in str(refusal)
            assert case["config"]["config_do_restart"] or case["config"]["config_time_integrator"] == "RK4"
            assert "ab2" not in case["config"]["config_time_integrator"]
            warnings.simplefilter("ignore", UserWarning)  # a refused start: now the words of zeros there
            assert not _mismatches(split_step.run_case(filled, physics_mode="correct"), split_step.run_case(
                _with_velocity(case, _below_both, 0.0), physics_mode="correct"))
            return
        assert not _mismatches(split_step.run_case(filled, physics_mode="correct"), given)


def test_a_cold_start_reads_the_first_level_of_an_edge_without_shared_water():
    """At minLevelEdgeBot, whatever that is (3 on the first edge)."""
    import cupy as cp
    from woof.hex.mpas_ocean_e3sm import outside_columns
    configs = {"config_physics_mode": "correct", "config_do_restart": False}
    beside = outside_columns.beside_reads(configs, "split_explicit")
    for level, refused in ((1, False), (3, True), (4, False)):
        u = cp.zeros((3, 5))
        u[0, level - 1] = np.nan
        pools = {"state": {"normalVelocity": u}, "mesh": {
            "nEdges": 2, "minLevelEdgeBot": cp.asarray([3, 1, 0]), "maxLevelEdgeTop": cp.asarray([0, 3, 0]),
            "maxLevelEdgeBot": cp.asarray([4, 3, 0])}}
        if refused:
            with pytest.raises(ConfigurationRefusal, match="beside the water"):
                outside_columns.check_water(pools=pools, configs=configs, beside=beside)
        else:
            outside_columns.check_water(pools=pools, configs=configs, beside=beside)


def _start(value, *, vertex_bottom=(4, 3, 0), configs=None):
    """clear_fill on two edges of three levels, ``value`` on both below the bed (levels 4 and 5)."""
    import cupy as cp
    from woof.hex.mpas_ocean_e3sm import outside_columns
    u = cp.full((3, 5), 0.25)
    u[:2, 3:] = value
    pools = {"state": {"normalVelocity": u}, "mesh": {
        "nEdges": 2, "maxLevelEdgeTop": cp.asarray([2, 3, 0]), "maxLevelEdgeBot": cp.asarray([3, 3, 0]),
        "nVertices": 2,
        "maxLevelVertexBot": cp.asarray(vertex_bottom), "edgesOnVertex": cp.asarray([[1, 2, 3], [1, 2, 3], [3, 3, 3]]),
        "nCells": 1, "nEdgesOnCell": cp.asarray([2, 0]), "edgesOnCell": cp.asarray([[1, 2], [3, 3]]),
        "maxLevelCell": cp.asarray([3, 0]), "nEdgesOnEdge": cp.asarray([1, 1, 0]),
        "edgesOnEdge": cp.asarray([[2, 0], [1, 0], [3, 3]])}}
    configs = {"config_physics_mode": "correct", **(configs or {})}
    for beside in (None, "all"):
        outside_columns.check_water(pools=pools, configs=configs, beside=beside)
    outside_columns.clear_fill(pools=pools, configs=configs)
    return pools


@pytest.mark.parametrize("value", (-1.0e34, 1.0e30, -np.inf))
def test_only_the_fill_is_cleared_and_counted(value):
    import cupy as cp
    with pytest.warns(UserWarning, match="4 velocity fill value"):
        pools = _start(value)
    u = cp.asnumpy(pools["state"]["normalVelocity"])
    assert (u[:2, 3:] == 0.0).all() and (u[:2, :3] == 0.25).all() and (u[2] == 0.25).all()
    assert pools["_outside_columns"] == {"cleared_values": 4, "cleared_edges": 2}


def test_what_is_not_the_fill_stays():
    import cupy as cp
    pools = _start(9.9e29)  # below the threshold: as given
    assert (cp.asnumpy(pools["state"]["normalVelocity"])[:2, 3:] == 9.9e29).all()
    assert pools["_outside_columns"]["cleared_values"] == 0
    # a NaN below the bed is no fill: refused where a vertex reads it, left where none does
    with pytest.raises(ConfigurationRefusal, match="NaN below both"):
        _start(np.nan)
    pools = _start(np.nan, vertex_bottom=(3, 3, 0))
    assert np.isnan(cp.asnumpy(pools["state"]["normalVelocity"])[:2, 3:]).all()
    # 'given' refuses the fill where it is read, and accepts it where it is not
    given = {"woof_e3sm_outside_columns": "given"}
    with pytest.raises(ConfigurationRefusal, match="fill value"):
        _start(-1.0e34, configs=given)
    _start(-1.0e34, vertex_bottom=(3, 3, 0), configs=given)
    with pytest.raises(ConfigurationRefusal, match="woof_e3sm_outside_columns"):
        split_step.check_config({**_case("e3sm_split_defaults")["config"], "woof_e3sm_outside_columns": "nan"})


@pytest.mark.parametrize("value", (-1.0e34, 1.0e30, np.inf, np.nan))
@pytest.mark.parametrize("name", ("e3sm_split_defaults", "e3sm_ab2_defaults", "e3sm_rk4_defaults",
                                  "e3sm_split_cold_start"))
def test_a_velocity_in_the_water_that_is_none_is_refused(name, value):
    """Under every value of the key: it is never cleared."""
    case = _with_velocity(_case(name), lambda level, top, bottom: level == top, value)
    for key in ("fill", "zero", "given"):
        with pytest.raises(ConfigurationRefusal, match="in the water"):
            split_step.run_case(_keyed(case, key), physics_mode="correct")


def _beside(level, top, bottom):
    return (level > top) & (level <= bottom)


def _beside_read(level, top, bottom):
    return (level == 1) & (top < 1) & (bottom >= 1)


COLD_FILTERED = ("e3sm_ab2_cold_filter_upwind", "e3sm_si_none_cold_filter", "e3sm_split_cold_filter_upwind")
COLD = ("e3sm_split_cold_start", "e3sm_ab2_cold_start", "e3sm_si_partition_match")


@pytest.mark.parametrize("name, where", [(n, _beside) for n in FILL_FATE] + [(n, _beside_read) for n in COLD])
def test_a_velocity_beside_the_water_is_refused_where_the_start_reads_it(name, where):
    """The step was spoilt by it (exact mode still is); 'zero' runs with the words of zeros."""
    bad, zeros = (_with_velocity(_case(name), where, v) for v in (np.nan, 0.0))
    with pytest.raises(ConfigurationRefusal, match="beside the water"):
        split_step.run_case(bad, physics_mode="correct")
    try:
        assert np.isnan(split_step.run_case(_keyed(bad, "fill"))["state/ssh@2"][:-1]).any()  # it is no fill either
    except RuntimeError as error:
        assert "exceed E3SM's maximum" in str(error)
    assert not _mismatches(*(split_step.run_case(_keyed(c, "zero"), physics_mode="correct") for c in (bad, zeros)))


@pytest.mark.parametrize("name, where", [("e3sm_ab2_defaults", _beside)] + [(n, _beside) for n in COLD_FILTERED] + [
    (n, lambda level, top, bottom: _beside(level, top, bottom) & ~_beside_read(level, top, bottom)) for n in COLD])
def test_a_velocity_beside_the_water_that_the_init_clears_unread_runs(name, where):
    """Accepted as before, with the words of zeros there."""
    runs = [split_step.run_case(_with_velocity(_case(name), where, v), physics_mode="correct") for v in (np.nan, 0.0)]
    assert not _mismatches(*runs)


@pytest.mark.parametrize("value", (-1.0e34, np.inf, np.nan))
@pytest.mark.parametrize("name, edge, kept", (
    ("e3sm_si_partition_match", 100, True), ("e3sm_si_block_jacobi_cold", 100, True),
    ("e3sm_si_partition_match", 99, False), ("e3sm_si_none_cold_filter", 100, False),
    ("e3sm_split_cold_start", 100, False)))
def test_the_outermost_halo_edges_of_a_split_implicit_cold_start(name, edge, kept, value):
    """ocn_time_integration_si_init clears nEdgesHalo(config_num_halos) edges
    (100 of the 120 here): a value beside the water past them is refused, not
    carried on; one the start clears runs."""
    from woof.verify import mpas_ocean_stream as stream
    case = _case(name)
    pools = stream.on_device(oo.fields(case), case)
    mesh = pools["mesh"]
    mesh["nEdgesArray"], mesh["nCellsArray"] = np.array([60, 80, 90, 100, 120]), np.array([40, 40, 40, 40])
    top, bottom = (int(mesh[f"maxLevelEdge{end}"][edge]) for end in ("Top", "Bot"))
    assert 1 <= top < bottom
    pools["state"]["normalVelocity"][edge, top] = value  # the first level beside the water, not the top one
    configs = {**case["config"], "config_physics_mode": "correct"}
    if kept:
        with pytest.raises(ConfigurationRefusal, match="beside the water"):
            split_step.split_init(pools=pools, configs=configs, dt=case["dt"])
        assert not float(pools["state"]["normalVelocity"][edge, top]) == 0.0  # as given: not cleared in passing
        return
    split_step.split_init(pools=pools, configs=configs, dt=case["dt"])
    assert float(pools["state"]["normalVelocity"][edge, top]) == 0.0


@pytest.mark.parametrize("edge, refused", ((100, True), (99, False)))
@pytest.mark.parametrize("beside", (False, True))
def test_a_filtered_split_implicit_cold_start_checks_the_baroclinic_velocity_it_takes(edge, refused, beside):
    """config_filter_btr_mode puts the given normalBaroclinicVelocity into the
    velocity past nEdgesHalo(config_num_halos), and the split's own before it."""
    from woof.verify import mpas_ocean_stream as stream
    case = _case("e3sm_si_none_cold_filter")
    pools = stream.on_device(oo.fields(case), case)
    mesh = pools["mesh"]
    mesh["nEdgesArray"], mesh["nCellsArray"] = np.array([60, 80, 90, 100, 120]), np.array([40, 40, 40, 40])
    level = int(mesh["maxLevelEdgeTop"][edge]) - (not beside)
    assert 0 <= level < int(mesh["maxLevelEdgeBot"][edge])
    pools["state"]["normalBaroclinicVelocity"][edge, level] = np.nan
    configs = {**case["config"], "config_physics_mode": "correct"}
    if refused:
        with pytest.raises(ConfigurationRefusal, match="normalBaroclinicVelocity") as error:
            split_step.split_init(pools=pools, configs=configs, dt=case["dt"])
        assert error.value.knob == "normalBaroclinicVelocity"
        return
    split_step.split_init(pools=pools, configs=configs, dt=case["dt"])
    assert np.isfinite(float(pools["state"]["normalVelocity"][edge, level]))


@pytest.mark.parametrize("name", ("e3sm_split_defaults", "e3sm_rk4_defaults"))
def test_an_unread_fill_ran_before_and_keeps_its_words(name):
    case = _case(name)
    m = case["pools"]["mesh"]
    read_to = np.zeros((np.shape(m["maxLevelEdgeBot"])[0] + 1, 1), int)
    for table, last in (("edgesOnVertex", "maxLevelVertexBot"), ("edgesOnCell", "maxLevelCell"),
                        ("edgesOnEdge", "maxLevelEdgeTop")):
        for row, edges in enumerate(np.asarray(m[table])[:-1]):
            read_to[edges, 0] = np.maximum(read_to[edges, 0], m[last][row])
    read_to = read_to[1:]
    filled = _with_velocity(case, lambda level, top, last: level > np.maximum(last, read_to), -1.0e34)
    changed = np.asarray(filled["pools"]["state"]["normalVelocity"]) == -1.0e34
    assert changed.any()
    given = split_step.run_case(_keyed(filled, "given"), physics_mode="correct")
    with pytest.warns(UserWarning, match="fill value"):
        cleared = split_step.run_case(filled, physics_mode="correct")
    for key, value in given.items():
        if value.shape == changed.shape:  # the levels no vertex reads aside
            value, cleared[key] = np.where(changed, 0.0, value), np.where(changed, 0.0, cleared[key])
        assert not oo.word_mismatches(cleared[key], value), key


#: what frazil and the tides write, but for sshSubcycleCurWithTides and
#: sshSubcycleNewWithTides, which follow the barotropic SSH's halo
HALO_OWN = ("forcing/frazil", "forcing/lowSalinityFrazilIce", "forcing/tidal", "state/accumulatedFrazil",
            "state/accumulatedLandIceFrazil")


@pytest.mark.parametrize("name", oo.HALO_CASES)
def test_the_options_on_a_block_with_halo_cells(monkeypatch, name):
    """In the fields the fixture keeps: every row the block owns has E3SM's
    words, and so has every halo row of what frazil and the tides write. In the
    others' halo rows, which E3SM's exchanges (absent on both sides) would
    refill, a word E3SM changes is changed here too, not compared."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = oo.halo_case(name)
    with np.load(oo.FIXTURE_DIR / oo.HALO_FILE) as npz:
        ref = {k.split("/", 1)[1]: npz[k] for k in npz.files if k.startswith(f"{case['name']}/")}
    m = case["pools"]["mesh"]
    assert int(m["nCellsArray"][0]) < case["dims"]["nCells"]
    for table, to in (("cellsOnEdge", "Cells"), ("edgesOnCell", "Edges"), ("verticesOnCell", "Vertices"),
                      ("cellsOnVertex", "Cells"), ("edgesOnEdge", "Edges")):  # an owned row reads no halo row
        links = oo.owned_rows(case, np.asarray(m[table]))
        assert not ((links > int(m[f"n{to}Array"][0])) & (links <= case["dims"][f"n{to}"])).any(), table
    out = split_step.run_case(case)
    assert set(ref) == set(case["keep"]) & set(out)
    for key, want in ref.items():
        got = out[key]
        assert not oo.word_mismatches(oo.owned_rows(case, got), oo.owned_rows(case, want)), key
        if key.startswith(HALO_OWN):
            assert not oo.word_mismatches(got, want), key
        pool, field = key.split("/", 1)
        given = np.asarray(case["pools"].get(pool, {}).get(field, np.nan))
        if given.shape == want.shape:
            assert not ((got == given) & (want != given)).any(), key


@pytest.mark.parametrize("name", [n for n in oo.HALO_CASES if not n.endswith("_si")])
def test_halo_cells_move_no_owned_word_in_correct_mode(monkeypatch, name):
    """(The split-implicit solver's sums are over the owned cells, so its iterates are those of another problem.)"""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    case = oo.halo_case(name)
    mesh = dict(case["pools"]["mesh"])
    for kind in ("Cells", "Edges", "Vertices"):
        mesh[f"n{kind}Array"] = np.full_like(mesh[f"n{kind}Array"], case["dims"][f"n{kind}"])
        mesh[f"n{kind}Solve"] = case["dims"][f"n{kind}"]
    whole = {**case, "pools": {**case["pools"], "mesh": mesh}}
    halo, one = (split_step.run_case(c, physics_mode="correct") for c in (case, whole))
    kept = [key for key in case["keep"] if key in halo]
    assert "state/layerThickness@2" in kept
    for key in kept:
        assert not oo.word_mismatches(oo.owned_rows(case, halo[key]), oo.owned_rows(case, one[key])), key


def test_uninitialised_scratch_reaches_no_result(monkeypatch):
    """The step's work arrays drawn as zeros or as a large number: the same words."""
    import cupy as cp
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")

    def filled(value):
        def empty(shape, dtype=float, **_):
            return cp.full(shape, value if np.dtype(dtype).kind == "f" else 0, dtype=dtype)
        return empty
    for name in ("e3sm_split_defaults", "e3sm_ab2_defaults", "e3sm_rk4_gm_redi", "e3sm_hmix_refwidth_del4",
                 "e3sm_cvmix_kpp_split"):
        words = []
        for value in (0.0, 1.7e3):
            monkeypatch.setattr(cp, "empty", filled(value))
            words.append(split_step.run_case(_case(name)))
        monkeypatch.undo()
        monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
        assert not _mismatches(words[0], words[1]), name


def test_gotm_is_refused_by_name_without_its_add_on(monkeypatch):
    """config_use_gotm needs optional/gotm (GNU GPL) and its switch; nothing loads it otherwise."""
    import subprocess
    monkeypatch.delenv("WOOF_ENABLE_GOTM", raising=False)
    config = oo.cases("r8")[0]["config"]
    split_step.check_config(config)
    with pytest.raises(ConfigurationRefusal, match="config_use_gotm.*WOOF_ENABLE_GOTM"):
        split_step.check_config({**config, "config_use_gotm": True})
    with pytest.raises(ConfigurationRefusal, match="woof_e3sm_gotm_redi"):
        split_step.check_config({**config, "woof_e3sm_gotm_redi": "other"})
    probe = ("import sys; import woof.hex.mpas_ocean_e3sm.split_step; "
             "sys.exit(any('gotm' in name for name in sys.modules))")
    assert subprocess.run([sys.executable, "-c", probe], check=False).returncode == 0
