"""MPAS-Seaice's conservation-check analysis member, word for word against v8.4.2 (RKIND 8).

The reference is ``mpas_seaice_conservation_check.F`` compiled verbatim with
gfortran -O0 -ffp-contract=off, driven over runs of steps by
``tools/mpas_seaice_oracle/run_conservation_check.F90``; the fixture is
tests/data/oracles/mpas_seaice_conservation (see its PROVENANCE.md).

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with the member only to a tolerance: the serial sums
   (the exact mode's) are word for word, in fast and strict children too.
2. A case generator whose bytes drift: the input digests are pinned.
3. A fixture that misses a branch: the surface temperature computed and not,
   the frazil rows on and off, the topographic ponds, the log file on (each
   ring re-arms the precompute) and off (the accumulators run on), a negative
   freezing potential, halo cells, one category with one layer each.
4. A gate that cannot fail: a mutated term (longwaveDown by the current ice
   area, the frazil salt without the 0.001, the snow layers by the ice layers'
   inverse) or the energy's net flux signed wrong produces mismatches.
5. A fixed-order sum that is not: the double-double summation gives the same
   words twice, and agrees with an exact sum of the Fortran's terms.
6. WOOF's energy words (the corrected mode's double-double books only): the
   energy change taken from two rounded contents (its low words dropped), or
   the vertical thermodynamics' unclosed energy left out of the closed error or
   counted with the wrong sign or area; and the exact mode's books carrying
   any WOOF word.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
import _oracle_toolchains
from woof.verify import mpas_seaice_conservation_oracle as oo

ROOT = Path(__file__).resolve().parents[1]


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/r8": oo.input_digest(case) for case in oo.cases()}


def test_fixture_covers_the_branches():
    fixture = oo.load_fixture()
    cases = {case["name"]: case for case in oo.cases()}
    assert set(fixture) == set(cases)
    w = {name: k for k, name in enumerate(oo.WORDS)}
    seen = dict.fromkeys(("calc", "no_calc", "frazil", "no_frazil", "topo", "logfile", "no_logfile", "halo",
                          "negative_potential", "one_category", "two_periods"), 0)
    for name, out in fixture.items():
        case = cases[name]
        cfg = case["config"]
        assert out.shape == (len(case["rings"]), len(oo.WORDS)) and np.isfinite(out).all(), name
        frazil = cfg["config_update_ocean_fluxes"] and cfg["config_thermodynamics_type"] == "mushy"
        seen["calc" if cfg["config_calc_surface_temperature"] else "no_calc"] += 1
        seen["frazil" if frazil else "no_frazil"] += 1
        # the frazil words move exactly when the frazil rows are added
        assert (out[:, w["accumulatedFrazilSaltFlux"]] != 0).any() == frazil, name
        seen["topo"] += int(cfg["config_use_topo_meltponds"])
        seen["logfile" if cfg["config_AM_conservationCheck_write_to_logfile"] else "no_logfile"] += 1
        rings = [r == "1" for r in case["rings"]]
        # the precompute is re-armed after a ring exactly with the log file on
        armed = [bool(r and cfg["config_AM_conservationCheck_write_to_logfile"]) for r in rings]
        assert list(out[:, w["performConservationPrecompute"]] == 1.0) == armed, name
        seen["two_periods"] += int(sum(armed) >= 2)
        for step in case["steps"]:
            pools = step["pools"]
            solved = int(pools["mesh"]["nCellsSolve"])
            seen["halo"] += int(solved < step["dims"]["nCells"])
            seen["negative_potential"] += int(
                (pools["diagnostics"]["freezingMeltingPotentialInitial"][:solved] < 0).any())
        seen["one_category"] += int(case["steps"][0]["dims"]["nCategories"] == 1)
    assert all(seen.values()), seen


@requires_gpu
def test_gpu_matches_the_v842_oracle_word_for_word():
    want = oo.load_fixture()
    bad = {}
    for case in oo.cases():
        got = oo.run_gpu(case, "serial")
        differ = {oo.WORDS[k]: oo.word_mismatches(got[:, k], want[case["name"]][:, k])
                  for k in range(len(oo.WORDS))}
        bad[case["name"]] = {k: v for k, v in differ.items() if v}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_v842_oracle_word_for_word"], numerics, exact)


@requires_gpu
@pytest.mark.parametrize("original, mutated", [
    # longwaveDown by the ice area after the step instead of the initial one
    ("*t0b = M(M(FV(F_LW_DOWN), iaci), area);", "*t0b = M(M(FV(F_LW_DOWN), iac), area);"),
    # the frazil salt without the 0.001
    ("t[11] = frazil ? D(M(M(M(M(FV(F_FRAZIL), area), rhoi), salinity), 0.001), dt) : 0.0;",
     "t[11] = frazil ? D(M(M(M(FV(F_FRAZIL), area), rhoi), salinity), dt) : 0.0;"),
    # the snow layers by the ice layers' inverse
    ("energy = A(energy, M(M(M(qs[((size_t)i * ncat + c) * nsl + k], vs), inv_s), area[i]));",
     "energy = A(energy, M(M(M(qs[((size_t)i * ncat + c) * nsl + k], vs), inv_i), area[i]));"),
])
def test_a_mutated_kernel_is_caught(monkeypatch, original, mutated):
    from woof.hex.mpas_seaice import conservation_check_v842 as cc
    real = cc.module_source
    assert real().count(original) == 1
    monkeypatch.setattr(cc, "module_source", lambda: real().replace(original, mutated))
    cc._module_on.cache_clear()
    try:
        want = oo.load_fixture()
        assert sum(oo.word_mismatches(oo.run_gpu(case), want[case["name"]]) for case in oo.cases()) > 0
    finally:
        cc._module_on.cache_clear()


@requires_gpu
def test_a_wrong_net_flux_sign_is_caught(monkeypatch):
    from woof.hex.mpas_seaice import conservation_check_v842 as cc
    real = cc.flux_sums
    monkeypatch.setattr(cc, "flux_sums", lambda *a: -real(*a))
    want = oo.load_fixture()
    assert sum(oo.word_mismatches(oo.run_gpu(case), want[case["name"]]) for case in oo.cases()) > 0


@requires_gpu
def test_the_double_double_sum_is_fixed_and_close_to_exact():
    from woof.hex.mpas_seaice import conservation_check_v842 as cc
    for case in oo.cases():
        a, b = oo.run_gpu(case, "dd"), oo.run_gpu(case, "dd")
        assert oo.word_mismatches(a, b) == 0, case["name"]
        serial = oo.run_gpu(case, "serial")
        k = oo.WORDS.index("finalEnergy")
        rings = np.array([r == "1" for r in case["rings"]])
        assert np.allclose(a[rings, k], serial[rings, k], rtol=1e-13, atol=0.0), case["name"]
        # the totals against an exact sum of the Fortran's own terms
        step = case["steps"][-1]
        p, cfg = step["pools"], step["config"]
        n = int(p["mesh"]["nCellsSolve"])
        area = p["mesh"]["areaCell"][:n]
        t = p["tracers"]
        nil, nsl = t["iceEnthalpy"].shape[2], t["snowEnthalpy"].shape[2]
        terms = [((t["iceEnthalpy"][:n] * t["iceVolumeCategory"][:n]) * (1.0 / nil)) * area[:, None, None],
                 ((t["snowEnthalpy"][:n] * t["snowVolumeCategory"][:n]) * (1.0 / nsl)) * area[:, None, None]]
        exact = math.fsum(np.concatenate([x.ravel() for x in terms]))
        pools = oo._stream.on_device(oo.FIELDS, step)
        energy, mass, _ = cc.totals(pools, cfg, "dd")
        assert abs(energy - exact) <= 2 * np.spacing(abs(exact)), case["name"]
        agg = p["tracers_aggregate"]
        mass_terms = list(((agg["iceVolumeCell"][:n] * cc.RHOI) + (agg["snowVolumeCell"][:n] * cc.RHOS)) * area)
        if cfg["config_use_topo_meltponds"]:
            mass_terms += list((((t["iceAreaCategory"][:n] * t["levelIceArea"][:n]) * t["levelIceVolume"][:n])
                                * area[:, None, None]).ravel())
        exact_mass = math.fsum(mass_terms)
        assert abs(mass - exact_mass) <= 2 * np.spacing(abs(exact_mass)), case["name"]


@requires_gpu
def test_the_double_double_energy_keeps_its_low_word():
    from fractions import Fraction
    from woof.hex.mpas_seaice import conservation_check_v842 as cc
    for case in oo.cases():
        step = case["steps"][-1]
        p, cfg = step["pools"], step["config"]
        n = int(p["mesh"]["nCellsSolve"])
        area = p["mesh"]["areaCell"][:n]
        t = p["tracers"]
        nil, nsl = t["iceEnthalpy"].shape[2], t["snowEnthalpy"].shape[2]
        terms = [((t["iceEnthalpy"][:n] * t["iceVolumeCategory"][:n]) * (1.0 / nil)) * area[:, None, None],
                 ((t["snowEnthalpy"][:n] * t["snowVolumeCategory"][:n]) * (1.0 / nsl)) * area[:, None, None]]
        exact = sum((Fraction(float(x)) for x in np.concatenate([x.ravel() for x in terms])), Fraction(0))
        low = []
        energy, _, _ = cc.totals(oo._stream.on_device(oo.FIELDS, step), cfg, "dd", energy_low=low)
        assert len(low) == 1 and abs(low[0]) <= np.spacing(abs(energy)), case["name"]
        # the word and its low word are the double-double sum, far inside the word's own rounding
        assert abs(Fraction(energy) + Fraction(low[0]) - exact) <= Fraction(np.spacing(abs(energy))) / 1000, \
            case["name"]


@requires_gpu
def test_the_unclosed_energy_is_counted_in_the_corrected_books_only():
    import cupy as cp
    from woof.hex.mpas_seaice import column_therm_v842 as ct
    from woof.hex.mpas_seaice import conservation_check_v842 as cc
    case = next(c for c in oo.cases() if "1" in c["rings"])
    serial = cc.ConservationCheck(case["config"], summation="serial")
    assert not set(cc.WOOF_ENERGY) & set(serial.values)
    check = cc.ConservationCheck(case["config"], summation="dd")
    plain = cc.ConservationCheck(case["config"], summation="dd")
    want = 0.0
    for k, (ring, step) in enumerate(zip(case["rings"], case["steps"])):
        if int(check.values["performConservationPrecompute"]) == 1:
            want = 0.0
        pools = oo._stream.on_device(oo.FIELDS, step)
        n = int(step["pools"]["mesh"]["nCellsSolve"])
        cells = int(step["pools"]["mesh"]["areaCell"].shape[0])
        unclosed = np.zeros(cells)
        unclosed[:n] = np.linspace(-3.0, 5.0, n) * (k + 1)  # J/m2; a halo cell's word is not read
        if cells > n:
            unclosed[n:] = 1.0e30
        want += float(np.sum(step["pools"]["mesh"]["areaCell"][:n] * unclosed[:n]))
        for c in (check, plain):
            c.precompute(pools, step["config"])
        plain.compute(pools, step["config"], ringing=ring == "1")  # no WOOF pool: nothing unclosed
        ct.unclosed_energy_array(pools, cells - 1)[...] = cp.asarray(unclosed)
        report = check.compute(pools, step["config"], ringing=ring == "1")
        assert check.values["woofUnclosedEnergy"] == pytest.approx(want, rel=1e-14, abs=1e-300)
        if report is None:
            continue
        e = report["energy"]
        assert set(cc.WOOF_ENERGY) <= set(e)
        # the member's own words are the same with or without the unclosed energy
        assert {k: v for k, v in e.items() if not k.startswith("woof")} == \
            {k: v for k, v in plain.report["energy"].items() if not k.startswith("woof")}
        closed = e["netEnergyFlux"] * float(step["config"]["config_dt"]) + e["woofUnclosedEnergy"] - e["energyChange"]
        assert e["woofAbsoluteEnergyError"] == closed
        assert e["woofAbsoluteEnergyError"] == pytest.approx(e["absoluteEnergyError"] + want, rel=1e-12,
                                                             abs=4 * float(np.spacing(abs(e["finalEnergy"]))))
        # read once: the array is zeroed, so a step without the vertical thermodynamics adds nothing
        assert not cp.asnumpy(pools[ct.WOOF_POOL][ct.UNCLOSED_ENERGY]).any()


def test_an_unknown_summation_is_refused():
    from woof.hex.errors import ConfigurationRefusal
    from woof.hex.mpas_seaice import conservation_check_v842 as cc
    with pytest.raises(ConfigurationRefusal, match="summation"):
        cc.ConservationCheck({"config_dt": 1.0}, summation="pairwise")


def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_seaice")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the MPAS-Seaice oracle build needs gfortran (pixi -e mpas-oracle) and "
                           "WOOF_MPAS_V842_SOURCE naming an MPAS-Model v8.4.2 tree")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_seaice_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_seaice_oracle" / "make_conservation_fixture.py"),
                    str(tmp_path / "build"), "--out", str(tmp_path / "fixture")], check=True)
    want, got = oo.load_fixture(), dict(np.load(tmp_path / "fixture" / "oracle-r8.npz"))
    assert set(got) == set(want)
    assert all(oo.word_mismatches(got[k], want[k]) == 0 for k in want)
