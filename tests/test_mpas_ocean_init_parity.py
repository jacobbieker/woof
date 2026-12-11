"""MPAS-Ocean's init mode, word for word against v8.4.2, at RKIND 4 and 8.

The reference is MPAS-Model v8.4.2's own init mode (``src/core_ocean/mode_init``:
the vertical grids, the cell markers, the baroclinic_channel, lock_exchange
and overflow setups, compiled verbatim, and ``ocn_init_routines_compute_mesh_scaling``
cut verbatim) with gfortran -O0 -ffp-contract=off at MPAS's default single
precision and at its double precision, driven by
``tools/mpas_ocean_oracle/run_init.F90``. The outputs are committed
(tests/data/oracles/mpas_ocean_init, PROVENANCE.md). When ``GFORTRAN`` (or
gfortran on PATH) and ``WOOF_MPAS_V842_SOURCE`` are set, the fixture itself is
rebuilt and compared.

At RKIND 8 baroclinic_channel calls glibc's binary64 ``sin``: its word-exact
gate runs in exact mode with the opt-in (``WOOF_GLIBC239_LIBM64=1``); in
correct mode (the default) its words are held to the correctly rounded sine.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance, in either precision, or
   only under strict numerics: the word-exact gate also runs in fast and
   strict child processes.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: every vertical grid; partial and full
   bottom cells, a level dropped and a depth raised; single-level and dry
   columns; thicknesses with and without restingThickness and ssh; every
   marker culling; the mesh scaling on and off, with the maximum density
   computed and given; each case's layer types and directions; halo columns
   left alone.
4. A gate that cannot fail: mutated kernels must produce mismatches.
5. A configuration the port does not carry run anyway: refused by name.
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
from woof.verify import mpas_ocean_init_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
T = "tracers/activeTracers"


def _cases(precision):
    return {case["name"]: case for case in oo.cases(precision)}


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_branches(precision):
    fixture = oo.load_fixture(precision)
    cases = _cases(precision)
    assert set(fixture) == set(cases)
    dropped = raised = full = scaled = unscaled = 0
    culled = set()
    for name, case in cases.items():
        out, given = fixture[name], case["pools"]
        cfg = case["config"]
        if cfg["oracle_init_piece"] == "shared":
            mesh = given["mesh"]
            mlc0, mlc1 = mesh["pbcMaxLevelCell"], out["mesh/pbcMaxLevelCell"]
            bd0, bd1 = mesh["pbcBottomDepth"], out["mesh/pbcBottomDepth"]
            if cfg["config_alter_ICs_for_pbcs"]:
                if cfg["config_pbc_alteration_type"] == "partial_cell":
                    dropped += int((mlc1 < mlc0).sum())
                    raised += int(((mlc1 == mlc0) & (bd1 > bd0)).sum())
                else:
                    full += int((bd1 != bd0).sum())
            else:
                assert (mlc1 == mlc0).all() and (bd1 == bd0).all()
            assert (out["mesh/pbcErr"][:-1] == 0).all() and (out["mesh/zErr"][:-1] == 0).all()
            for grid in ("uniform", "1dCVTgenerator", *oo.FIXED_GRIDS):
                il = out[f"verticalMesh/interfaceLocations_{grid}"]
                assert il[0] == 0 and np.all(np.diff(il) > 0), (name, grid)
            new = (out["mesh/cullCell"] == 1) & (mesh["cullCell"] == 0)
            x, y = mesh["xCell"], mesh["yCell"]
            for side, hit in (("north", y == y[:-1].max()), ("south", y == y[:-1].min()),
                              ("east", x == x[:-1].max()), ("west", x == x[:-1].min()),
                              ("dry", mesh["maxLevelCell"] <= 0)):
                if (new & hit).any():
                    culled.add(side)
            if cfg["config_hmix_scaleWithMesh"]:
                scaled += int((out["mesh/meshScaling"] != 1).sum())
            else:
                unscaled += int((out["mesh/meshScaling"] == 1).all())
        else:
            mesh = case["pools"]["mesh"]
            solved = int(case["pools"]["mesh"]["nCellsSolve"])
            nc = mesh["xCell"].size - 1
            # the halo columns are not set by the cell loops (overflow's isopycnal
            # temperature is set over the whole block)
            assert (out["state/layerThickness"][solved:] == given["state"]["layerThickness"][solved:]).all()
            assert (out["mesh/bottomDepth"][solved:nc] == mesh["bottomDepth"][solved:nc]).all()
            assert np.isfinite(out["state/layerThickness"][:solved]).all()
            if (out["mesh/cullCell"][:nc] != mesh["cullCell"][:nc]).any():
                culled.add("case")
    assert dropped and raised and full and scaled and unscaled
    assert culled >= {"north", "south", "east", "west", "dry", "case"}


def test_the_cases_set_their_fronts():
    """Each case's temperature takes both its values (r4, evaluated here)."""
    fixture = oo.load_fixture("r4")
    for name, case in _cases("r4").items():
        if case["config"]["oracle_init_piece"] != "case":
            continue
        solved = int(case["pools"]["mesh"]["nCellsSolve"])
        temperature = fixture[name][T][:solved, :, 0]
        assert len(np.unique(temperature)) >= 2, name
    mlc = fixture["overflow_z_level"]["mesh/maxLevelCell"]
    assert (mlc[:int(_cases("r4")["overflow_z_level"]["pools"]["mesh"]["nCellsSolve"])] >= 1).all()


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_gpu_matches_the_v842_oracle_word_for_word(precision):
    report = oo.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_v842_oracle_word_for_word"], numerics, exact)


@requires_gpu
def test_correct_mode_double_sine_is_the_correctly_rounded_one():
    """Correct mode at RKIND 8 (the default): baroclinic_channel calls the
    correctly rounded sine, whose words differ from glibc's by at most one
    unit in the last place on a small share of arguments. Every field the sine
    does not reach is word for word; the temperatures are within a few units
    in the last place of the oracle's (the front's position, a comparison
    against the sine, is the same)."""
    want = oo.load_fixture("r8")
    for case in oo.cases("r8"):
        if not oo.calls_double_trig(case):
            continue
        got = oo.run_gpu(case, configs={"config_physics_mode": "correct"})
        ref = want[case["name"]]
        for key, value in ref.items():
            if key == T:
                ulps = np.abs(got[key].view(np.int64) - value.view(np.int64))
                assert ulps.max() <= 8, (case["name"], int(ulps.max()))
            else:
                assert oo.word_mismatches(got[key], value) == 0, (case["name"], key)


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("original, mutated, field, names", [
    # the uniform grid spaced over one interface too many
    ("D(C(1.0), (rk)(nInterfaces - 1))", "D(C(1.0), (rk)(nInterfaces))",
     "verticalMesh/interfaceLocations_uniform", ("shared",)),
    # a partial bottom cell's minimum depth without the fraction
    ("M(S(C(1.0), minPbcFraction),", "M(minPbcFraction,", "mesh/pbcBottomDepth", ("shared",)),
    # the thickness stretched to the bottom depth, not ssh + bottom depth
    ("D(A(ssh[iCell], bd), bd)", "D(bd, bd)", "diagnostics/ltSsh", ("shared",)),
    # the north marker without its margin
    ("cull = coord[iCell] > S(bound, M(C(0.8), edgeMin));\n    else if (side == 1)",
     "cull = coord[iCell] > bound;\n    else if (side == 1)", "mesh/cullCell", ("shared", "case")),
    # del4 scaled as del2
    ("POW(ratio, D(C(3.0), C(4.0)))", "POW(ratio, D(C(1.0), C(4.0)))", "mesh/meshScalingDel4", ("shared",)),
    # the channel's perturbation without its amplitude
    ("M(C(0.3), S(C(1.0)", "M(C(0.2), S(C(1.0)", T, ("baroclinic_channel",)),
    # the lock's z direction split one layer lower
    ("k < nl / 2 ? warm : cold", "k <= nl / 2 ? warm : cold", T, ("lock_exchange_z_odd",)),
    # overflow's slope without its half
    ("M(M(C(0.5), S(depth, ridge))", "M(S(depth, ridge)", "mesh/bottomDepth", ("overflow",)),
])
def test_a_mutated_kernel_is_caught(monkeypatch, precision, original, mutated, field, names):
    from woof.hex.mpas_ocean import init_v842
    real = init_v842.module_source
    assert real(precision).count(original) == 1
    monkeypatch.setattr(init_v842, "module_source",
                        lambda p="r4", trig="cr": real(p, trig).replace(original, mutated))
    init_v842._module_on.cache_clear()
    try:
        want = oo.load_fixture(precision)
        chosen = [case for case in oo.cases(precision) if oo.runs(case)
                  and any(case["name"].startswith(n) for n in names)]
        if not chosen:
            pytest.skip("RKIND 8 double sine: exact mode needs WOOF_GLIBC239_LIBM64=1")
        assert sum(oo.word_mismatches(oo.run_gpu(case)[field], want[case["name"]][field]) for case in chosen) > 0
    finally:
        init_v842._module_on.cache_clear()


def _case(name, precision="r4"):
    return _cases(precision)[name]


@requires_gpu
@pytest.mark.parametrize("override, knob", [
    ({"config_init_configuration": "global_ocean"}, "config_init_configuration"),
    ({"config_vertical_grid": "tanh_dz"}, "config_vertical_grid"),
    ({"config_vertical_grid": "60layerPHC"}, "config_vertical_grid"),  # 20 layers
    ({"config_lock_exchange_layer_type": "sigma"}, "config_lock_exchange_layer_type"),
    ({"config_lock_exchange_direction": "w"}, "config_lock_exchange_direction"),
    ({"mesh:on_a_sphere": True}, "on_a_sphere"),
])
def test_unported_configurations_are_refused(override, knob):
    with pytest.raises(ConfigurationRefusal) as refusal:
        oo.run_gpu(_case("lock_exchange_y"), configs=override)
    assert refusal.value.knob == knob


@requires_gpu
def test_exact_double_sine_without_the_opt_in_is_refused(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    with pytest.raises(ConfigurationRefusal) as refusal:
        oo.run_gpu(_case("baroclinic_channel", "r8"), configs={"config_physics_mode": "exact"})
    assert refusal.value.knob == "config_physics_mode"
    oo.run_gpu(_case("baroclinic_channel", "r4"), configs={"config_physics_mode": "exact"})  # glibc's sinf


@requires_gpu
def test_the_mesh_scaling_off_sets_ones():
    """config_hmix_scaleWithMesh off (the Registry default): the three scalings are one."""
    case = _case("shared_unaltered_cvt", "r8")
    assert not case["config"]["config_hmix_scaleWithMesh"]
    got = oo.run_gpu(case)
    for key in ("mesh/meshScalingDel2", "mesh/meshScalingDel4", "mesh/meshScaling"):
        assert (got[key] == 1).all()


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
                    str(tmp_path / "build"), "--piece", "init", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in BOTH:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.word_mismatches(fresh[key], pinned[key]) == 0, (precision, key)
