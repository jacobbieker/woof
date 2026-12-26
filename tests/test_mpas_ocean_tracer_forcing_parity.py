"""MPAS-Ocean's tracer packages, ohlmann00 short wave and debug tracers in ocn_tend_tracer,
word for word against v8.4.2, at RKIND 4 and 8.

The reference is MPAS-Model v8.4.2's own ``ocn_tend_tracer``
(``tools/mpas_ocean_oracle/run_tend_tracer.F90``), with ``mpas_ocn_tendency.F``
compiled verbatim against the real surface restoring, interior restoring,
exponential decay, ideal-age and TTD modules and ohlmann00's
``ocn_tracer_short_wave_absorption_variable_tend`` (its routines cut verbatim),
with gfortran -O0 -ffp-contract=off at MPAS's default single precision and
at its double precision; ``exp`` is the oracle host's glibc. The outputs are
committed (tests/data/oracles/mpas_ocean_tend_tracer_forcing, PROVENANCE.md).
When ``GFORTRAN`` and ``WOOF_MPAS_V842_SOURCE`` are set, the fixture itself is
rebuilt and compared.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance, in either precision.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: ohlmann00's clear and cloudy skies (the
   cloud ratio either side of 0.1, clamped below 0), its buoyancy-depth
   search, nCellsArray's extents apart; the surface restoring at the piston
   velocity and the monthly salinity restoring; the interior restoring; the
   exponential decay at rates whose exp(-rate) is far from 1; the ideal-age
   and TTD forcing on the active and debug tracers; the debug tracers'
   non-local flux on their own surface flux; the debug group off and skipped
   (activeTracersOnly).
4. A gate that cannot fail: a mutated evaluation order or branch must produce
   mismatches.
5. v8.4.2's quirks (the decay's exp(-rate), the ideal-age mask at every level)
   kept in exact mode and corrected in correct mode.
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
from woof.verify import mpas_ocean_tend_tracer_forcing_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
TEND = "tracersTend/activeTracersTend"
DEBUG_TEND = "tracersTend/debugTracersTend"


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


def _changed(out, case, field):
    pool, name = field.split("/")
    return oo.word_mismatches(out[field], case["pools"][pool][name])


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_branches(precision):
    fixture = oo.load_fixture(precision)
    cases = {case["name"]: case for case in oo.cases(precision)}
    assert set(fixture) == set(cases)
    seen = set()
    for name, case in cases.items():
        out, c = fixture[name], case["config"]
        nc = case["dims"]["nCells"]
        assert all(np.isfinite(v).all() for v in out.values()), name
        debug_on = c["config_use_debugTracers"] and not c["oracle_active_tracers_only"]
        if not debug_on:
            # the debug group off or skipped: v8.4.2 leaves every one of its fields alone
            for field in oo.DEBUG_FIELDS:
                assert _changed(out, case, f"{field[0]}/{field[1]}") == 0, (name, field)
            seen.add("debug skipped" if c["config_use_debugTracers"] else "debug off")
        else:
            assert _changed(out, case, DEBUG_TEND) > 0, name
            seen.add("debug")
        if c["config_sw_absorption_type"] == "ohlmann00":
            flux = out["forcing/penetrativeTemperatureFlux"][:nc].astype(np.float64)
            clear = case["pools"]["swForcing"]["clearSkyRadiation"][:nc].astype(np.float64)
            hflux = 1.0 / (c["config_density0"] * 3.996e3)
            ratio = 1.0 - flux / (hflux * (1.0e-15 + clear))
            seen |= {"cloudy"} if (ratio > 0.12).any() else set()
            # the clear-sky coefficients take the zenith angle only: a ratio at or under 0.1
            seen |= {"clear"} if (ratio <= 0.1).any() else set()
            seen |= {"clamped"} if (ratio < 0.0).any() else set()
            if len(set(case["pools"]["mesh"]["nCellsArray"].tolist())) == 4:
                seen.add("ohlmann halos")
        for group, dim in oo.GROUPS:
            for switch in ("surface_restoring", "interior_restoring", "exponential_decay", "idealAge_forcing",
                           "ttd_forcing"):
                if c[f"config_use_{group}_{switch}"] and (group == "activeTracers" or debug_on):
                    seen.add(f"{group} {switch}")
        if c["config_use_surface_salinity_monthly_restoring"] and c["config_use_activeTracers_surface_restoring"]:
            seen.add("monthly salinity")
        if debug_on and c["config_use_cvmix_kpp"]:
            seen.add("debug nonlocal")
        age = [g for g, _ in oo.GROUPS if c[f"config_use_{g}_idealAge_forcing"] and (g == "activeTracers" or debug_on)]
        for group in age:
            # the masked tracers reset in place, below the top level too (v8.4.2's every level)
            before = case["pools"]["tracers"][group]
            assert oo.word_mismatches(out[f"tracers/{group}"][:nc, 1:], before[:nc, 1:]) > 0, (name, group)
    packages = {f"{g} {s}" for g, _ in oo.GROUPS for s in ("surface_restoring", "interior_restoring",
                                                             "exponential_decay", "idealAge_forcing", "ttd_forcing")}
    assert packages | {"debug", "debug off", "debug skipped", "cloudy", "clear", "clamped", "ohlmann halos",
                       "monthly salinity", "debug nonlocal"} <= seen, seen
    # rates whose exp(-rate) is far from 1 and one whose exp(-rate) rounds to 1
    rates = cases["debug_all_packages"]["pools"]["tracersExponentialDecayFields"]["debugTracersExponentialDecayRate"]
    assert np.exp(-rates.astype(np.float64)).min() < 0.5 and rates.min() < 1.0e-8


def test_the_options_are_read_and_unported_groups_refused():
    from woof.hex.mpas_ocean import rk4_v842, split_step_v842, tend_tracer_v842 as tt
    base = dict(oo.CONFIG, **{k: v for k, v in oo.CASES[5][4].items() if not k.startswith("_")})
    full = {**oo._base.BASE_CONFIG, **oo._base.KPP_CONFIG, **base}
    tt.check_config(full, groups=("activeTracers", "debugTracers"))
    for group in ("ecosysTracers", "DMSTracers", "MacroMoleculesTracers"):
        with pytest.raises(ConfigurationRefusal, match=f"config_use_{group}"):
            tt.check_config(dict(full, **{f"config_use_{group}": True}))
    with pytest.raises(ConfigurationRefusal, match="tracer group"):
        tt.check_config(full, groups=("activeTracers", "DMSTracers"))
    for key, bad in (("woof_exponential_decay", "linear"), ("woof_ideal_age_mask", "top")):
        with pytest.raises(ConfigurationRefusal, match=key):
            tt.check_config(dict(full, **{key: bad}))
    # the time steps carry the active tracers only: the debug tracers are refused there by name
    step = {"config_time_integrator": "split_explicit", "config_use_debugTracers": True}
    with pytest.raises(ConfigurationRefusal, match="config_use_debugTracers"):
        split_step_v842.check_config(step, "r8", {})
    with pytest.raises(ConfigurationRefusal, match="config_use_debugTracers"):
        rk4_v842.check_config(dict(step, config_time_integrator="RK4"), "r8", {})


@requires_gpu
def test_a_package_without_its_forcing_field_is_refused_by_name():
    from woof.hex.mpas_ocean import tend_tracer_v842 as tt
    case = next(c for c in oo.cases("r8") if c["name"] == "debug_all_packages")
    dev = oo._stream.on_device(oo.FIELDS, case)
    forcing = dict(dev["forcing"])
    for pool in oo.SUBPOOLS:
        forcing.update(dev[pool])
    del forcing["debugTracersInteriorRestoringRate"]
    with pytest.raises(ConfigurationRefusal, match="config_use_debugTracers_interior_restoring"):
        tt.tend_tracer(dt=case["dt"], mesh=dev["mesh"], state=dev["state"], tracers=dev["tracers"],
                       tracers_tend=dev["tracersTend"], tracers_surface_flux=dev["tracersSurfaceFlux"],
                       diagnostics=dev["diagnostics"], forcing=forcing, configs=case["config"],
                       tracers_level1=dev["tracers"], sw_forcing=dev["swForcing"])
    with pytest.raises(ConfigurationRefusal, match="ohlmann00"):
        tt.tend_tracer(dt=case["dt"], mesh=dev["mesh"], state=dev["state"], tracers=dev["tracers"],
                       tracers_tend=dev["tracersTend"], tracers_surface_flux=dev["tracersSurfaceFlux"],
                       diagnostics=dev["diagnostics"], forcing=dict(forcing, debugTracersInteriorRestoringRate=0),
                       configs=case["config"], tracers_level1=dev["tracers"], sw_forcing={})


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_gpu_matches_the_v842_oracle_word_for_word(precision):
    report = oo.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("original, mutated, case_name, field, precisions", [
    # ohlmann00's cloud ratio: the clear-sky floor added after the product (at r4 the floor
    # vanishes into a clear sky of tens of W m-2 either way, and a zero one clamps alike)
    ("M(hfluxFactor, A(C(1.0E-15), clearSkyRadiation[iCell]))",
     "A(M(hfluxFactor, clearSkyRadiation[iCell]), C(1.0E-15))", "ohlmann00_budgets", TEND, ("r8",)),
    # the cloudy coefficients taken everywhere
    ("if (cloud > C(0.1)) {", "if (cloud >= C(0.0)) {", "ohlmann00_budgets", TEND, BOTH),
    # each band's coefficient against another band's attenuation
    ("weight = A(weight, M(a[k], EXP(-M(depth, kv[k]))));", "weight = A(weight, M(a[k], EXP(-M(depth, kv[3 - k]))));",
     "ohlmann00_kpp_halos", TEND, BOTH),
    # the variable fraction carried below 200 m
    ("if (-depth < C(-200.0)) return C(0.0);\n    rk weight = C(0.0);", "rk weight = C(0.0);",
     "ohlmann00_kpp_halos", TEND, BOTH),
    # the buoyancy-depth level taken where the search ends, without v8.4.2's special cases
    ("const int depLev = (kf == 1 || kf == top) ? 2 : kf;", "const int depLev = kf > top ? top : kf;",
     "ohlmann00_budgets", "diagnostics/penetrativeTemperatureFluxOBL", BOTH),
    # the piston velocity distributed over the difference
    ("M(pistonVelocity[f], S(t1, restoringValue[f]))",
     "S(M(pistonVelocity[f], t1), M(pistonVelocity[f], restoringValue[f]))", "active_restoring_piston",
     "tracersSurfaceFlux/activeTracersSurfaceFlux", BOTH),
    # the monthly salinity restored toward the value instead of adding it
    ("A(surfaceFlux[f], M(constantPistonVelocity, restoringValue[f]))",
     "S(surfaceFlux[f], M(constantPistonVelocity, S(t1, restoringValue[f])))",
     "active_restoring_monthly_salinity", "tracersSurfaceFlux/activeTracersSurfaceFlux", BOTH),
    # the interior restoring's product associated the other way (where no v8.4.2 decay term,
    # of order h, swamps it)
    ("M(M(layerThickness[iCell * nl + k], S(tracers[at], value[at])), rate[at])",
     "M(layerThickness[iCell * nl + k], M(S(tracers[at], value[at]), rate[at]))",
     "active_restoring_monthly_salinity", TEND, BOTH),
    # the decay's product associated the other way
    ("M(M(layerThickness[iCell * nl + k], tracers[at]), factor)",
     "M(layerThickness[iCell * nl + k], M(tracers[at], factor))", "active_decay_age_ttd", TEND, BOTH),
    # the ideal-age mask at the top level only
    ("if (!surfaceOnly || k == 0)", "if (k == 0)", "debug_age_ttd", "tracers/debugTracers", BOTH),
    # the TTD mask's tracers reversed
    ("= ttdMask[iCell * nTracers + i];", "= ttdMask[iCell * nTracers + nTracers - 1 - i];", "debug_age_ttd",
     "tracers/debugTracers", BOTH),
])
def test_a_mutated_port_is_caught(monkeypatch, precision, original, mutated, case_name, field, precisions):
    if precision not in precisions:
        pytest.skip(f"the mutation is invisible at {precision}")
    from woof.hex.mpas_ocean import tend_tracer_v842
    real = tend_tracer_v842.module_source
    assert real(precision).count(original) == 1
    monkeypatch.setattr(tend_tracer_v842, "module_source", lambda p="r4": real(p).replace(original, mutated))
    tend_tracer_v842._module_on.cache_clear()
    try:
        case = next(c for c in oo.cases(precision) if c["name"] == case_name)
        got = oo.run_gpu(case)
        assert oo.word_mismatches(got[field], oo.load_fixture(precision)[case_name][field]) > 0
    finally:
        tend_tracer_v842._module_on.cache_clear()


def _run(case_name, **config):
    case = next(c for c in oo.cases("r8") if c["name"] == case_name)
    case = dict(case, config=dict(case["config"], **config))
    return case, oo.run_gpu(case)


@requires_gpu
def test_exponential_decay_correction():
    """v8.4.2's decay tendency is -h * tracer * exp(-rate); correct mode takes -h * tracer * rate."""
    name = "debug_kpp_nonlocal"
    case, exact = _run(name)
    ref = oo.load_fixture("r8")[name]
    assert oo.word_mismatches(exact[DEBUG_TEND], ref[DEBUG_TEND]) == 0
    _, by_rate = _run(name, config_physics_mode="correct")
    _, by_key = _run(name, woof_exponential_decay="rate")
    assert by_rate[DEBUG_TEND].tobytes() == by_key[DEBUG_TEND].tobytes()
    nc = case["dims"]["nCells"]
    mlc = case["pools"]["mesh"]["maxLevelCell"][:nc]
    h = case["pools"]["state"]["layerThickness"][:nc]
    t = case["pools"]["tracers"]["debugTracers"][:nc]
    rate = case["pools"]["tracersExponentialDecayFields"]["debugTracersExponentialDecayRate"]
    expected = -h[:, :, None] * t * (rate - np.exp(-rate))[None, None, :]
    level = np.arange(h.shape[1])[None, :] < mlc[:, None]
    got = (by_rate[DEBUG_TEND] - exact[DEBUG_TEND])[:nc]
    assert np.allclose(got[level], expected[level], rtol=1.0e-8, atol=1.0e-10)
    with pytest.raises(ConfigurationRefusal, match="woof_exponential_decay"):
        _run(name, woof_exponential_decay="exp")


@requires_gpu
def test_ideal_age_mask_correction():
    """v8.4.2 multiplies the ideal-age mask into every level; correct mode, the top level only."""
    name = "debug_age_ttd"
    case, exact = _run(name)
    assert oo.word_mismatches(exact["tracers/debugTracers"], oo.load_fixture("r8")[name]["tracers/debugTracers"]) == 0
    _, surface = _run(name, config_physics_mode="correct")
    _, by_key = _run(name, woof_ideal_age_mask="surface")
    assert surface["tracers/debugTracers"].tobytes() == by_key["tracers/debugTracers"].tobytes()
    nc = case["dims"]["nCells"]
    before = case["pools"]["tracers"]["debugTracers"][:nc]
    mask = case["pools"]["tracersIdealAgeFields"]["debugTracersIdealAgeMask"][:nc]
    mlc = case["pools"]["mesh"]["maxLevelCell"][:nc]
    level = (np.arange(before.shape[1])[None, :] < mlc[:, None])[:, 1:, None]
    # below the top level: masked in exact mode, untouched when corrected
    assert np.array_equal(surface["tracers/debugTracers"][:nc, 1:], before[:, 1:])
    assert np.array_equal(exact["tracers/debugTracers"][:nc, 1:],
                          np.where(level, mask[:, None, :] * before[:, 1:], before[:, 1:]))
    # the top level is the TTD mask's in both (TTD runs after the ideal age)
    assert np.array_equal(surface["tracers/debugTracers"][:nc, 0], exact["tracers/debugTracers"][:nc, 0])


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
                    str(tmp_path / "build"), "--piece", "tend_tracer_forcing", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in BOTH:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.word_mismatches(fresh[key], pinned[key]) == 0, (precision, key)
