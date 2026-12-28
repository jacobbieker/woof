"""E3SM MALI's flux-corrected transport and ice-shelf melt, word for word.

The reference is E3SM's own land-ice modules (f5749c3), compiled verbatim with gfortran -O0 -ffp-contract=off at
RKIND 4 and 8 (``tools/mali_oracle/build_e3sm.sh``); its words are committed (tests/data/oracles/mali_fct_e3sm and
mali_melt_e3sm), so the GPU comparison runs without gfortran. The breakages this prevents: a port equal only to a
tolerance; a case generator whose bytes drift; cases that miss a branch; a gate that cannot fail.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.hex.errors import ConfigurationRefusal
from woof.verify import mali_fct_oracle as fct
from woof.verify import mali_melt_oracle as melt
from woof.verify.measure_common import word_mismatches

ORACLES = {"fct": fct, "melt": melt}


@pytest.mark.parametrize("name", sorted(ORACLES))
def test_case_inputs_are_the_recorded_bytes(name):
    oracle = ORACLES[name]
    lines = (oracle.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines()
    assert {n: digest for digest, n in map(str.split, lines)} == {
        case["name"] + suffix: oracle.input_digest(case) for precision, suffix in (("r4", ""), ("r8", "/r8"))
        for case in oracle.cases(precision)}


@pytest.mark.parametrize("precision", ["r4", "r8"])
def test_the_transport_cases_cover_the_branches(precision):
    fixture = fct.load_fixture(precision)
    for case in fct.cases(precision):
        out = fixture[case["name"]]
        assert not out["errors"].any() and all(np.isfinite(v).all() for v in out.values())
        # a rim at second order or upwind; the interior at high order, but for order 2
        high, second = out["advMaskHighOrder"], out["advMask2ndOrder"]
        assert (second == 1).any() and (second == 0).any() and ((high == 0) & (second == 1)).any()
        assert (high == 1).any() == (case["order"] != 2)
        # mass is conserved, the tracer stays within its range
        area = case["areaCell"].astype(np.float64)[:, None]
        before, after = (area * case["layerThickness"]).sum(), (area * out["layerThickness"]).sum()
        assert abs(after - before) < 1e-5 * before and word_mismatches(out["layerThickness"], case["layerThickness"])
        if case["tracerAdvection"] == "fct":
            assert out["tracer"].max() < 273.01 and word_mismatches(out["tracer"], case["tracer"])
    assert (fct.make_case(*fct.CASES[2])["cellsOnEdge"] > fct.make_case(*fct.CASES[2])["nCells"]).any()


@pytest.mark.parametrize("precision", ["r4", "r8"])
def test_the_melt_cases_cover_the_branches(precision):
    fixture = melt.load_fixture(precision)
    for case in melt.cases(precision):
        out = fixture[case["name"]]
        assert not out["errors"].any() and all(np.isfinite(v).all() for v in out.values())
        floating, ocean = out["cellMask"] & 4 == 4, out["connectedOceanMask"] == 1
        assert (floating & ocean).any() and (floating & ~ocean).any()   # a shelf, and a lake
        assert (out["floatingBasalMassBal"][floating & ocean] < 0).any()
        assert not out["floatingBasalMassBal"][~(floating & ocean)].any()
        if case["option"] != "temperature_profile":
            draft, z = case["lowerSurface"][floating & ocean], case["zOcean"]
            assert (draft > z[0]).any() and ((draft < z[0]) & (draft > z[-1])).any()
        else:
            assert (case["lowerSurface"][floating & ocean] > -20.0).any()


@requires_gpu
@pytest.mark.parametrize("precision", ["r4", "r8"])
@pytest.mark.parametrize("name", sorted(ORACLES))
def test_gpu_matches_the_e3sm_oracle_word_for_word(name, precision):
    report = ORACLES[name].measure(precision=precision)
    assert report
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize("name, original, mutated, case, field", [
    ("fct", "M(M(invArea, dvEdge[e]), (rk)edgeSignOnCell[c * maxEdges + i])",
     "M(invArea, M(dvEdge[e], (rk)edgeSignOnCell[c * maxEdges + i]))", "fct_fct_varres", "tracer"),
    ("fct", "M(M(t, wgt), A(advCoefs[e * nAdv + i], M(coef3, sgn)))",
     "M(t, M(wgt, A(advCoefs[e * nAdv + i], M(coef3, sgn))))", "fct_fct_varres", "layerThickness"),
    ("melt", "D(A(M(S(zUp, draft), t[above]), M(S(draft, zLow), t[above - 1])), S(zUp, zLow))",
     "A(D(M(S(zUp, draft), t[above]), S(zUp, zLow)), D(M(S(draft, zLow), t[above - 1]), S(zUp, zLow)))", "ismip6",
     "TFdraft"),
    ("melt", "M(M(p[0], profile[7]), lm_plume_forcing(S(lowerSurface[c], seaLevel), p, profile))",
     "M(p[0], M(profile[7], lm_plume_forcing(S(lowerSurface[c], seaLevel), p, profile)))", "profile",
     "floatingBasalMassBal"),
])
def test_a_mutated_evaluation_order_is_caught(monkeypatch, name, original, mutated, case, field):
    from woof.hex.mpas_ice import fct_e3sm, iceshelf_melt_e3sm
    module = {"fct": fct_e3sm, "melt": iceshelf_melt_e3sm}[name]
    source = module.module_source("r4")
    assert source.count(original) == 1
    monkeypatch.setattr(module, "module_source", lambda p="r4": source.replace(original, mutated))
    module._module_on.cache_clear()
    try:
        oracle = ORACLES[name]
        got = oracle.run_gpu(next(c for c in oracle.cases() if c["name"] == case))
        assert word_mismatches(got[field], oracle.load_fixture()[case][field]) > 0
    finally:
        module._module_on.cache_clear()


def test_the_options_the_model_or_the_port_refuses():
    from woof.hex.mpas_ice import fct_e3sm, iceshelf_melt_e3sm, run_v842
    base = dict(run_v842.default_config())
    fct_e3sm.check_config(dict(base, config_thickness_advection="fct", config_tracer_advection="fct"))
    for change, knob in (({"config_thickness_advection": "fct", "config_tracer_advection": "fo"}, "combination"),
                         ({"config_thickness_advection": "fct", "config_tracer_advection": "fct",
                           "config_horiz_tracer_adv_order": 5}, "adv_order")):
        with pytest.raises(ConfigurationRefusal, match=knob):
            fct_e3sm.check_config(dict(base, **change))
    iceshelf_melt_e3sm.check_config(dict(base, config_basal_mass_bal_float="ismip6"), "r4")
    for change, knob in (({"config_front_mass_bal_grounded": "ismip6"}, "config_front_mass_bal_grounded"),
                         ({"config_basal_mass_bal_float": "temperature_profile",
                           "config_temperature_profile_variability_period": 0.0}, "variability_period"),
                         ({"config_basal_mass_bal_float": "ismip7", "config_ismip7_melt_coriolis": 0.0}, "coriolis"),
                         ({"config_basal_mass_bal_float": "ismip7", "config_ismip7_melt_salinity_source": "x"},
                          "salinity_source")):
        with pytest.raises(ConfigurationRefusal, match=knob):
            iceshelf_melt_e3sm.check_config(dict(base, **change), "r4")
    with pytest.raises(ConfigurationRefusal, match="ismip6shelfMelt_gamma0"):
        iceshelf_melt_e3sm.require_fields({}, {"config_basal_mass_bal_float": "ismip6"})


def test_the_added_defaults_are_the_registrys():
    from woof.hex.mpas_ice import fct_e3sm, iceshelf_melt_e3sm, run_v842
    defaults = run_v842.default_config()
    assert {k: defaults[k] for k in iceshelf_melt_e3sm.DEFAULTS} == iceshelf_melt_e3sm.DEFAULTS
    assert defaults["config_horiz_tracer_adv_order"] == fct_e3sm.ORDER
    assert defaults["config_advection_coef_3rd_order"] == fct_e3sm.COEF_3RD_ORDER
    # v8.4.2's own defaults stay
    assert defaults["config_thickness_advection"] == "fo" and defaults["config_basal_mass_bal_float"] == "none"


@requires_gpu
def test_a_run_takes_the_options(tmp_path):
    """The door's step with both options: mass changes only by the balance, and a restart ends on the same words."""
    from woof.hex.mpas_ice import forward_v842, run_v842
    from woof.verify import mali_forward_oracle as fo
    case = next(c for c in fo.cases("r4") if c["name"].startswith("simple_radial_shelf"))
    config = dict(run_v842.default_config(), **case["config"])
    config.update(config_thickness_advection="fct", config_tracer_advection="fct", config_calving="none",
                  config_basal_mass_bal_float="ismip7", config_run_duration="20_00:00:00")

    def pools():
        import cupy as cp
        out = fo.device_pools(case)
        normals = cp.asnumpy(out["mesh"]["edgeNormalVectors"])
        n = out["geometry"]["thickness"].shape[0]
        out["mesh"]["angleEdge"] = cp.asarray(np.arctan2(normals[:, 1], normals[:, 0]).astype(np.float32))
        fields = {"connectedOceanMask": np.zeros(n, np.int32), "ismip6shelfMelt_zOcean": np.array([-30.0, -300.0]),
                  "ismip6shelfMelt_3dThermalForcing": np.full((n, 2), 1.5), "ismip6shelfMelt_deltaT": np.zeros(n),
                  "ismip6shelfMelt_TFdraft": np.zeros(n), "ismip7shelfMelt_3dSalinity": np.full((n, 2), 34.5),
                  "ismip7shelfMelt_Sdraft": np.zeros(n), "ismip7shelfMelt_K": np.array([8.5e-5])}
        out["geometry"].update({k: cp.asarray(v if v.dtype == np.int32 else v.astype(np.float32))
                                for k, v in fields.items()})
        return out

    straight = pools()
    clock = forward_v842.run(pools=straight, config=config)
    assert clock.stopped
    melted = straight["geometry"]["floatingBasalMassBal"].get()
    assert (melted < 0).any() and np.isfinite(straight["geometry"]["thickness"].get()).all()
    half = pools()
    clock = forward_v842.cold_start(pools=half, config=config)
    forward_v842.advance(pools=half, config=config, clock=clock, n_steps=1)
    forward_v842.write_restart(tmp_path / "r.npz", pools=half, clock=clock)
    half, clock = forward_v842.read_restart(tmp_path / "r.npz", config=config)
    forward_v842.advance(pools=half, config=config, clock=clock)
    for name in ("thickness", "layerThickness", "floatingBasalMassBal"):
        assert word_mismatches(half["geometry"][name].get(), straight["geometry"][name].get()) == 0
    assert word_mismatches(half["thermal"]["temperature"].get(), straight["thermal"]["temperature"].get()) == 0
