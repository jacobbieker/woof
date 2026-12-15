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
* the oracle's build lists and pins (SOURCES.sha256, registry defaults).
"""
from __future__ import annotations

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
from woof.hex.mpas_ocean_e3sm import constants, split_step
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
    cases = oo.cases("r8") + mesh_cases
    assert sorted(digests) == sorted(f"{case['name']}/r8" for case in cases)
    for case in cases:
        assert oo.input_digest(case) == digests[f"{case['name']}/r8"], case["name"]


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
    for knob, value in (("config_vert_coord_movement", "tapered"), ("config_hmix_scaleWithMesh", True)):
        case["config"] = {**mesh_cases[0]["config"], knob: value}
        with pytest.raises(ConfigurationRefusal, match=knob):
            oo.mesh_create_host(case)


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
    report = oo.measure("r8", reference)
    case = oo.cases("r8")[0]["name"]
    assert len(report[case]) == len(reference[case])
    assert not any(report[case].values()), {k: v for k, v in report[case].items() if v}


def test_the_gate_sees_a_changed_word(reference):
    # one input word moved one ulp changes the step's words: the gate is not vacuous
    case = oo.cases("r8")[0]
    h = case["pools"]["state"]["layerThickness"]
    h[3, 2] = np.nextafter(h[3, 2], np.inf)
    out = split_step.run_case(case)
    ref = reference[case["name"]]
    assert oo.word_mismatches(out["state/layerThickness@2"], ref["state/layerThickness@2"])


@pytest.mark.parametrize("module, original, mutated, field", [
    # E3SM's horizontal limiter bound (the upwind value plus dt*flux/hProv) in v8.4.2's grouping
    ("woof.hex.mpas_ocean_e3sm.tracer_advection", "const rk minNew = A(upwindNew, M(M(dt, fout), hProvInv[t]));",
     "const rk minNew = M(A(M(tracerCur[t], layerThickness[t]), M(dt, A(work, fout))), hProvInv[t]);",
     "tracersTend/activeTracersTend"),
    # E3SM's density-only equation of state (a quotient) as the routine with the coefficients forms it
    ("woof.hex.mpas_ocean.eos_v842", "quotient ? D(M(A(unt0, RHO_S), BULK_MOD), S(BULK_MOD, p)) : rho",
     "rho", "diagnostics/potentialDensity"),
])
def test_a_mutated_lane_is_caught(monkeypatch, reference, module, original, mutated, field):
    import importlib
    mod = importlib.import_module(module)
    real = mod.module_source
    source = real() if module.endswith("tracer_advection") else real("r8")
    assert source.count(original) == 1
    monkeypatch.setattr(mod, "module_source", lambda *a: real(*a).replace(original, mutated))
    mod._module_on.cache_clear()
    try:
        case = oo.cases("r8")[0]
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
    flips += [("config_time_integrator", "split_explicit_ab2"), ("config_vert_advection_method", "remap"),
              ("config_flux_limiter", "none"), ("config_horiz_tracer_adv_order", 2),
              ("config_btr_solve_SSH2", True), ("config_use_freq_filtered_thickness", True)]
    for knob, value in flips:
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config({**case["config"], knob: value})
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
