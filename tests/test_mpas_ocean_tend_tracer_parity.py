"""MPAS-Ocean's ocn_tend_tracer (active tracers), word for word against v8.4.2, at RKIND 4 and 8.

The reference is MPAS-Model v8.4.2's own ``ocn_tend_tracer``, with
``mpas_ocn_tendency.F`` compiled verbatim against the real tracer modules
(advection, mixing, surface flux, short-wave absorption, non-local flux),
bulk forcing, diagnostics and equation of state, with gfortran -O0
-ffp-contract=off at MPAS's default single precision and at its double
precision, driven by ``tools/mpas_ocean_oracle/run_tend_tracer.F90``. The
outputs are committed (tests/data/oracles/mpas_ocean_tend_tracer,
PROVENANCE.md). When ``GFORTRAN`` (or gfortran on PATH) and
``WOOF_MPAS_V842_SOURCE`` are set, the fixture itself is rebuilt and compared.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance, in either precision.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: the bulk forcing with and without the
   bulk thickness flux, the sea-ice salt flux limited, the surface flux's
   remainder sent to the bottom level, Jerlov absorption with the
   buoyancy-depth search ending inside and below the column, the budgets,
   the surface flux, the active tracers or the whole tendency switched off;
   KPP's input fields (both equations of state, the attenuation clamped and
   not, nCellsArray's extents apart) and its non-local flux (on, left to the
   implicit mixing, disabled, with its budget).
4. A gate that cannot fail: a mutated evaluation order or branch must produce
   mismatches.
5. An option this port does not carry silently skipped: refused by name.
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
from woof.verify import mpas_ocean_tend_tracer_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
TEND = "tracersTend/activeTracersTend"


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_branches(precision):
    fixture = oo.load_fixture(precision)
    cases = {case["name"]: case for case in oo.cases(precision)}
    assert set(fixture) == set(cases)
    limited = deep_search = shallow_search = remainder = 0
    for name, out in fixture.items():
        case = cases[name]
        c = case["config"]
        tend_before = case["pools"]["tracersTend"]["activeTracersTend"]
        changed = oo.word_mismatches(out[TEND], tend_before)
        if c["config_disable_tr_all_tend"] or not c["config_use_activeTracers"]:
            assert changed == 0, name
            continue
        assert changed > 0 and np.isfinite(out[TEND]).all(), name
        nc = case["dims"]["nCells"]
        removed = out["tracersSurfaceFlux/activeTracersSurfaceFluxRemoved"][:nc, 1]
        if c["config_use_activeTracers_surface_bulk_forcing"]:
            limited += int((removed != 0).sum())
        fraction = case["pools"]["forcing"]["fractionAbsorbed"][:nc]
        mlc = case["pools"]["mesh"]["maxLevelCell"][:nc]
        remainder += int(sum(1.0 - fraction[i, :mlc[i]].sum() > 0 for i in range(nc)))
        if c["config_sw_absorption_type"] == "jerlov":
            h = case["pools"]["state"]["layerThickness"][:nc].astype(np.float64)
            column = np.array([h[i, :mlc[i]].sum() for i in range(nc)])
            depth = abs(c["config_surface_buoyancy_depth"])
            deep_search += int((column <= depth).sum())
            shallow_search += int((column > depth).sum())
        if c["config_compute_active_tracer_budgets"]:
            for field in oo.BUDGET_FIELDS:
                assert np.isfinite(out[f"diagnostics/{field}"]).all()
    assert limited > 0 and remainder > 0 and deep_search > 0 and shallow_search > 0


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_kpp(precision):
    fixture = oo.load_fixture(precision)
    cases = {case["name"]: case for case in oo.cases(precision)}
    kinds = set()
    for name, case in cases.items():
        c = case["config"]
        if not c["config_use_cvmix_kpp"]:
            continue
        out = fixture[name]
        n3 = int(case["pools"]["mesh"]["nCellsArray"][2])
        for field in ("diagnostics/surfaceFrictionVelocity", "forcing/surfaceStressMagnitude",
                      "diagnostics/surfaceBuoyancyForcing", "tracersSurfaceFlux/nonLocalSurfaceTracerFlux"):
            before = case["pools"][field.split("/")[0]][field.split("/")[1]]
            assert oo.word_mismatches(out[field][:n3], before[:n3]) > 0, (name, field)
            # past nCellsArray(3) the input fields are left alone
            assert oo.word_mismatches(out[field][n3:-1], before[n3:-1]) == 0, (name, field)
        assert (out["diagnostics/surfaceFrictionVelocity"][:n3] > 0).all(), name
        kinds.add(c["config_eos_type"])
        nonlocal_on = not (c["config_cvmix_kpp_nonlocal_with_implicit_mix"] or c["config_disable_tr_nonlocalflux"])
        if c["config_compute_active_tracer_budgets"] and not c["config_cvmix_kpp_nonlocal_with_implicit_mix"]:
            budget = out["diagnostics/activeTracerNonLocalTendency"][:case["dims"]["nCells"]]
            assert (np.abs(budget).max() > 0) == nonlocal_on, name
        kinds.add("on" if nonlocal_on else "implicit" if c["config_cvmix_kpp_nonlocal_with_implicit_mix"]
                  else "disabled")
        if c["config_flux_attenuation_coefficient"] > 1.0:
            kinds.add("attenuated")
        if len(set(case["pools"]["mesh"]["nCellsArray"].tolist())) == 4:
            kinds.add("halos")
    assert kinds == {"linear", "jm", "on", "implicit", "disabled", "attenuated", "halos"}


def test_options_not_ported_are_refused_by_name():
    from woof.hex.mpas_ocean import tend_tracer_v842 as tt
    base = dict(oo.BASE_CONFIG, **oo.KPP_CONFIG)
    tt.check_config(base)
    tt.check_config(dict(base, config_use_frazil_ice_formation=True))  # ported (frazil_v842)
    tt.check_config(dict(base, config_use_standardGM=True))  # Redi, ported (tracer_hmix_v842)
    for mode in ("standalone", "coupled"):  # ported (land_ice_v842)
        tt.check_config(dict(base, config_land_ice_flux_mode=mode))
    tt.check_config(dict(base, config_use_cvmix_kpp=True))  # KPP's input fields and non-local flux, ported
    for knob in ("config_use_activeTracers_surface_restoring", "config_use_activeTracers_interior_restoring",
                 "config_use_activeTracers_exponential_decay", "config_use_activeTracers_idealAge_forcing",
                 "config_use_activeTracers_ttd_forcing", "config_use_debugTracers"):
        tt.check_config(dict(base, **{knob: True}))  # ported (C3)
    tt.check_config(dict(base, config_sw_absorption_type="ohlmann00", config_use_activeTracers_surface_bulk_forcing=True))
    tt.check_config(base, groups=("activeTracers", "debugTracers"))
    for knob, value in (("config_use_ecosysTracers", True), ("config_use_DMSTracers", True),
                        ("config_use_MacroMoleculesTracers", True), ("config_sw_absorption_type", "ohlmann"),
                        ("config_monotonic", False)):
        with pytest.raises(ConfigurationRefusal) as exc:
            tt.check_config(dict(base, **{knob: value}))
        assert knob in str(exc.value)
    # HollandJenkins is ported (C5); its advection-diffusion fluxes, which
    # v8.4.2 cannot run, are refused in exact mode (this module's)
    tt.check_config(dict(base, config_land_ice_flux_mode="standalone",
                         config_land_ice_flux_formulation="HollandJenkins"))
    with pytest.raises(ConfigurationRefusal, match="useHollandJenkinsAdvDiff"):
        tt.check_config(dict(base, config_land_ice_flux_mode="standalone",
                             config_land_ice_flux_formulation="HollandJenkins",
                             config_land_ice_flux_useHollandJenkinsAdvDiff=True))
    with pytest.raises(ConfigurationRefusal, match="tracer group"):
        tt.check_config(base, groups=("activeTracers", "ecosysTracers"))
    with pytest.raises(ValueError, match="bulk forcing off"):
        tt.check_config(dict(base, config_sw_absorption_type="jerlov"))


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_gpu_matches_the_v842_oracle_word_for_word(precision):
    report = oo.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("original, mutated, case_name, field", [
    # the heat fluxes summed in the other order (the long-wave terms cancel)
    ("A(A(A(A(latentHeatFlux[iCell], sensibleHeatFlux[iCell]), longWaveHeatFluxUp[iCell]),\n"
     "                  longWaveHeatFluxDown[iCell]), seaIceHeatFlux[iCell])",
     "A(latentHeatFlux[iCell], A(sensibleHeatFlux[iCell], A(longWaveHeatFluxUp[iCell],\n"
     "                  A(longWaveHeatFluxDown[iCell], seaIceHeatFlux[iCell]))))",
     "bulk_jerlov_del2_budgets", "tracersSurfaceFlux/activeTracersSurfaceFlux"),
    # the removed salt flux as the flux less the allowed part
    ("M(M(S(C(1.0), D(allowedSalt, requiredSalt)), seaIceSalinityFlux[iCell]), sfluxFactor)",
     "S(seaIceSalinityFlux[iCell], M(D(allowedSalt, requiredSalt), seaIceSalinityFlux[iCell]))",
     "bulk_salt_limit_del4", "tracersSurfaceFlux/activeTracersSurfaceFluxRemoved"),
    # the runoff flux divided by rho_sw first
    ("D(M(riverRunoffFlux[iCell], tt_max(T1, C(0.0))), rhoSw)",
     "M(riverRunoffFlux[iCell], D(tt_max(T1, C(0.0)), rhoSw))", "bulk_jerlov_del2_budgets",
     "tracersSurfaceFlux/activeTracersSurfaceFluxRunoff"),
    # the surface flux's remainder kept from the bottom level
    ("    if (top > 0 && remaining > C(0.0)) {", "    if (false) {", "advection_only", TEND),
    # Jerlov's second band weighted as the whole less the first band's weight
    ("M(S(C(1.0), rfac), EXP(-D(depth, depth2)))", "S(EXP(-D(depth, depth2)), M(rfac, EXP(-D(depth, depth2))))",
     "bulk_jerlov_del2_budgets", "diagnostics/penetrativeTemperatureFluxOBL"),
    # the buoyancy-depth level taken where the search ends, without v8.4.2's special cases
    ("const int depLev = (kf == top || kf == 1) ? 2 : kf;", "const int depLev = kf > top ? top : kf;",
     "bulk_jerlov_del2_budgets", "diagnostics/penetrativeTemperatureFluxOBL"),
    # KPP's edge weight divided by the area rather than times its inverse
    ("M(M(M(C(0.5), dcEdge[iEdge]), dvEdge[iEdge]), invAreaCell)",
     "D(M(M(C(0.5), dcEdge[iEdge]), dvEdge[iEdge]), areaCell[iCell])", "kpp_nonlocal_bulk_budgets",
     "forcing/surfaceStressMagnitude"),
    # the friction velocity's square root split
    ("SQRT(D(magnitude, rhoSw))", "D(SQRT(magnitude), SQRT(rhoSw))", "kpp_nonlocal_jm_attenuated",
     "diagnostics/surfaceFrictionVelocity"),
    # the absorbed thickness flux's product associated the other way
    ("M(M(fracAbsorbed, surfaceThicknessFlux[iCell]), t1[iT - 1])",
     "M(fracAbsorbed, M(surfaceThicknessFlux[iCell], t1[iT - 1]))", "kpp_nonlocal_jm_attenuated",
     "tracersSurfaceFlux/nonLocalSurfaceTracerFlux"),
    # the non-local flux's divergence added one face at a time
    ("A(t[(k - 1) * nTracers + i], S(top, bottom))", "S(A(t[(k - 1) * nTracers + i], top), bottom)",
     "kpp_nonlocal_bulk_budgets", TEND),
])
def test_a_mutated_port_is_caught(monkeypatch, precision, original, mutated, case_name, field):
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


def _kpp_run(case_name, mode, shifted_level1):
    """The KPP case through tend_tracer in physics mode ``mode``; with ``shifted_level1`` time level 1's
    tracers differ from the current ones."""
    import cupy as cp
    from woof.hex.mpas_ocean import tend_tracer_v842 as tt
    case = next(c for c in oo.cases("r8") if c["name"] == case_name)
    config = dict(case["config"], config_physics_mode=mode)
    dev = oo._stream.on_device(oo.FIELDS, case)
    level1 = dev["tracers"]
    if shifted_level1:
        level1 = dict(level1, activeTracers=level1["activeTracers"] * 1.25 + 0.5)
    tt.tend_tracer(dt=case["dt"], mesh=dev["mesh"], state=dev["state"], tracers=dev["tracers"],
                   tracers_tend=dev["tracersTend"], tracers_surface_flux=dev["tracersSurfaceFlux"],
                   diagnostics=dev["diagnostics"], forcing=dev["forcing"], configs=config, tracers_level1=level1)
    return (cp.asnumpy(dev["tracersSurfaceFlux"]["nonLocalSurfaceTracerFlux"]),
            cp.asnumpy(dev["tracersTend"]["activeTracersTend"]))


@requires_gpu
def test_kpp_surface_flux_time_level_correction():
    """FQ14: v8.4.2 reads KPP's surface-flux tracers at time level 1; correct mode reads the current level."""
    name = "kpp_nonlocal_bulk_budgets"
    exact_same = _kpp_run(name, "exact", False)
    exact_moved = _kpp_run(name, "exact", True)
    fixed_same = _kpp_run(name, "correct", False)
    fixed_moved = _kpp_run(name, "correct", True)
    # the time levels differ: exact mode reads level 1 (the quirk), the correction does not
    assert exact_moved[0].tobytes() != exact_same[0].tobytes()
    assert exact_moved[0].tobytes() != fixed_moved[0].tobytes()
    # the correction reads the current level whatever level 1 holds; level 1 = current is the oracle's call
    assert fixed_moved[0].tobytes() == fixed_same[0].tobytes() == exact_same[0].tobytes()
    assert fixed_moved[1].tobytes() == fixed_same[1].tobytes() == exact_same[1].tobytes()
    # exact mode word for word: the oracle's fixture, with the two levels equal
    ref = oo.load_fixture("r8")[name]
    assert oo.word_mismatches(exact_same[0], ref["tracersSurfaceFlux/nonLocalSurfaceTracerFlux"]) == 0
    # the correction needs no level-1 tracers; exact mode does
    from woof.hex.mpas_ocean import tend_tracer_v842 as tt
    case = next(c for c in oo.cases("r8") if c["name"] == name)
    # (this module runs in exact mode by default; the correct-mode default is named)
    assert tt.kpp_surface_flux_current_level(dict(case["config"], config_physics_mode="correct")) is True
    assert tt.kpp_surface_flux_current_level(case["config"]) is False
    assert tt.kpp_surface_flux_current_level(dict(case["config"], config_physics_mode="exact")) is False
    assert tt.kpp_surface_flux_current_level(dict(case["config"], config_physics_mode="exact",
                                                  woof_kpp_surface_flux_time_level="current")) is True
    with pytest.raises(ConfigurationRefusal, match="woof_kpp_surface_flux_time_level"):
        tt.kpp_surface_flux_current_level({"woof_kpp_surface_flux_time_level": "level2"})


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
                    str(tmp_path / "build"), "--piece", "tend_tracer", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in BOTH:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.word_mismatches(fresh[key], pinned[key]) == 0, (precision, key)
