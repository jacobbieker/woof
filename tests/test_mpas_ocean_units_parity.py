"""Three MPAS-Ocean units, word for word against v8.4.2, at RKIND 4 and 8.

The reference is MPAS-Model v8.4.2's own ``mpas_ocn_forcing.F``,
``mpas_ocn_time_average_coupled.F``, ``mpas_ocn_tendency.F`` and
``mpas_ocn_high_freq_thickness_hmix_del2.F`` (verbatim) with gfortran -O0
-ffp-contract=off at MPAS's default single precision and at its double
precision, driven one unit a case by ``tools/mpas_ocean_oracle/run_units.F90``:
``ocn_forcing_build_fraction_absorbed_array``, ``ocn_time_average_coupled_init``
and ``_accumulate`` (the land-ice means in 'coupled') and
``ocn_tend_freq_filtered_thickness`` (restore and del2 on and off). The forward
oracles reach these only through whole steps. The outputs are committed
(tests/data/oracles/mpas_ocean_units, PROVENANCE.md). When ``GFORTRAN`` (or
gfortran on PATH) and ``WOOF_MPAS_V842_SOURCE`` are set, the fixture itself is
rebuilt and compared.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance, in either precision, or
   only under strict numerics: the word-exact gate also runs in fast and
   strict child processes.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: the transmission clamp, halo cells beyond
   ``nCellsArray(2)``, time level 2, the reset, a running count, the land-ice
   means on and off, the restore and del2 terms on and off.
4. A gate that cannot fail: a mutated transmission, running mean, land-ice
   mean or filter term must produce mismatches.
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
from woof.verify import mpas_ocean_units_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


def _moved(case, out, key):
    pool, name = key.split("/", 1)
    return out[key] != case["pools"][pool][name]


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_branches(precision):
    fixture = oo.load_fixture(precision)
    cases = {case["name"]: case for case in oo.cases(precision)}
    assert set(fixture) == set(cases)
    seen = set()
    for name, out in fixture.items():
        case = cases[name]
        config, mesh = case["config"], case["pools"]["mesh"]
        unit = config["oracle_unit"]
        nc, solved = case["dims"]["nCells"], int(mesh["nCellsArray"][1])
        mlc = mesh["maxLevelCell"]
        written = {k for k in out if _moved(case, out, k).any()}
        assert all(np.isfinite(v).all() for v in out.values()), name
        if unit == "fraction_absorbed":
            assert written == {"forcing/fractionAbsorbed", "forcing/fractionAbsorbedRunoff"}, name
            for key in sorted(written):
                fa = out[key]
                reach = (np.arange(nc + 1)[:, None] < solved) & (np.arange(fa.shape[1])[None, :] < mlc[:, None])
                assert not (_moved(case, out, key) & ~reach).any(), name
                assert (fa[reach] >= 0).all()
                # the -100 clamp: deep layers of a short attenuation length absorb nothing
                seen.add("clamp") if (fa[reach] == 0).any() else None
            seen.add("halo") if solved < nc else None
            seen.add("level2") if config["oracle_time_level"] == 2 else None
        elif unit == "time_average_coupled":
            land = {"forcing/avgLandIceBoundaryLayerTracers", "forcing/avgLandIceTracerTransferVelocities",
                    "forcing/avgEffectiveDensityInLandIce"}
            means = {"forcing/avgTracersSurfaceValue", "forcing/avgSurfaceVelocity", "forcing/avgSSHGradient"}
            coupled = config["config_land_ice_flux_mode"] == "coupled"
            assert written == (means | land if coupled else means), name
            for key in written:
                assert not _moved(case, out, key)[nc:].any(), name  # the missing cell is left alone
            seen.add("coupled" if coupled else "standalone")
            seen.add("reset") if config["oracle_reset"] else seen.add("running")
        else:
            assert written == {"tend/lowFreqDivergence", "tend/highFreqThickness"}, name
            for key in written:
                assert not _moved(case, out, key)[nc:].any(), name
            # the tendencies are zeroed below maxLevelCell
            below = np.arange(case["dims"]["nVertLevels"])[None, :] >= mlc[:nc, None]
            assert (out["tend/lowFreqDivergence"][:nc][below] == 0).all()
            seen.add("restore_del2" if config["config_use_highFreqThick_del2"] else "filter")
    assert seen >= {"clamp", "halo", "level2", "coupled", "standalone", "reset", "running", "restore_del2",
                    "filter"}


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


def _mutation_count(monkeypatch, module, precision, original, mutated, field, unit):
    real = module.module_source
    assert real(precision).count(original) == 1, original
    monkeypatch.setattr(module, "module_source", lambda p="r4": real(p).replace(original, mutated))
    module._module_on.cache_clear()
    try:
        want = oo.load_fixture(precision)
        return sum(oo.word_mismatches(oo.run_gpu(case)[field], want[case["name"]][field])
                   for case in oo.cases(precision) if case["config"]["oracle_unit"] == unit)
    finally:
        module._module_on.cache_clear()


def _mutations():
    from woof.hex.mpas_ocean import forcing_v842, freq_filtered_thickness_v842, land_ice_v842, split_step_v842
    return {"forcing": forcing_v842, "fft": freq_filtered_thickness_v842, "land_ice": land_ice_v842,
            "split_step": split_step_v842}


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("module, original, mutated, field, unit", [
    # the transmission clamp at -10 in place of -100
    ("forcing", "return EXP(x > (rk)-100.0 ? x : (rk)-100.0);", "return EXP(x > (rk)-10.0 ? x : (rk)-10.0);",
     "forcing/fractionAbsorbed", "fraction_absorbed"),
    # the temperature mean without the Kelvin offset
    ("split_step", "A(avgTracers[c * nt + iAvgT - 1], t0Kelvin)", "avgTracers[c * nt + iAvgT - 1]",
     "forcing/avgTracersSurfaceValue", "time_average_coupled"),
    # the land-ice density mean over the old count
    ("land_ice", "effectiveDensityInLandIce[iCell]), n1)", "effectiveDensityInLandIce[iCell]), n)",
     "forcing/avgEffectiveDensityInLandIce", "time_average_coupled"),
    # the restore term on the filter's timescale
    ("fft", "M(restore, -M(D(twoPi, restoreSec), hhf[k]))", "M(restore, -M(D(twoPi, filterSec), hhf[k]))",
     "tend/highFreqThickness", "freq_filtered_thickness"),
])
def test_a_mutated_kernel_is_caught(monkeypatch, precision, module, original, mutated, field, unit):
    assert _mutation_count(monkeypatch, _mutations()[module], precision, original, mutated, field, unit) > 0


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
                    str(tmp_path / "build"), "--piece", "units", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in BOTH:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.word_mismatches(fresh[key], pinned[key]) == 0, (precision, key)
