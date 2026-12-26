"""The MPAS v8.4.2 ocean under E3SM v3.2.0's coupler, word for word.

"E3SM v3.2.0 coupler with MPAS v8.4.2 components, not an E3SM configuration"
(:mod:`woof.hex.coupled.hybrid_ocean`). The reference is
``tools/e3sm_coupler_oracle/run_hybrid_ocean.F90``: E3SM v3.2.0's
``ocn_init_mct`` and ``ocn_run_mct`` sequence around MPAS v8.4.2's forward
mode (every module verbatim, RKIND 8) and E3SM's ``ocn_import_mct`` and
``ocn_export_mct`` (cut verbatim) compiled against v8.4.2's modules, with
E3SM's build's constants or v8.4.2's own. The outputs are committed
(tests/data/oracles/e3sm_hybrid_ocean, PROVENANCE.md).

THE BREAKAGES THESE PREVENT
---------------------------
1. A hybrid that agrees with the oracle only to a tolerance, or only under
   strict numerics: o2x after the init and every window, and every array,
   halo cells included, in fast and strict child processes too.
2. A case generator whose bytes drift. The input digests are pinned.
3. A run loop that drifts from E3SM's: the means not reset per window, the
   clock not moved to its first alarm, T0_Kelvin or gravity from the wrong
   build. Each mutation must mismatch.
4. A divergence half-ported: each one E3SM's loop has and v8.4.2's lacks is
   listed, and each refused one is refused by name.
5. The default changed: nothing on the default path builds the hybrid.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
from woof.hex.coupled import hybrid_ocean as ho
from woof.hex.errors import ConfigurationRefusal
from woof.verify import e3sm_hybrid_ocean_oracle as oracle

ROOT = Path(__file__).resolve().parents[1]


def _case(name):
    return next(c for c in oracle.cases() if c["name"] == name)


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oracle.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {case["name"]: oracle.input_digest(case) for case in oracle.cases()}


def test_fixture_covers_the_branches():
    ref = oracle.load_fixture()
    cases = {c["name"]: c for c in oracle.cases()}
    assert set(ref) == set(cases)
    col = {n: i for i, n in enumerate(oracle.O2X_FIELDS)}
    for name, case in cases.items():
        windows = [ref[name][f"o2x/{w}"] for w in range(case["hybrid"]["windows"] + 1)]
        # every window moves the ocean
        assert all((a[:, col["So_t"]] != b[:, col["So_t"]]).any() for a, b in zip(windows, windows[1:]))
        # Faoo_h2otemp: v8.4.2 has no source, sent as 0
        assert all((w[:, col["Faoo_h2otemp"]] == 0).all() for w in windows)
        # the sea-ice pressure cap with v8.4.2's framework gravity (9.80616_RKIND)
        cap = (case["config"]["config_density0"] * ho.MPAS_GRAVITY) * 5.0
        assert (ref[name]["forcing/seaIcePressure"] == cap).any()
    assert (ref["hybrid_frazil"]["o2x/1"][:, col["Fioo_q"]] != 0).any()
    assert (ref["hybrid_frazil_heat_of_fusion"]["o2x/1"][:, col["Fioo_q"]] != 0).any()
    assert cases["hybrid_frazil_heat_of_fusion"]["config"]["config_frazil_heat_of_fusion"] != 3.34e5
    assert (ref["hybrid_land_ice_coupled"]["o2x/1"][:, col["So_blt"]] != 0).any()
    assert cases["hybrid_frazil_land_ice_mpas_constants"]["hybrid"]["constants"] == "mpas"


def test_the_r4_oracle_is_the_hybrid_at_single_precision():
    """The RKIND 4 fixture: its inputs are the pinned ones, its words binary32,
    and what the coupler receives within single precision's reach of r8."""
    recorded = dict(reversed(line.split()) for line in
                    (oracle.FIXTURE_DIR / "inputs-r4.sha256").read_text(encoding="utf-8").splitlines())
    cases = oracle.cases("r4")
    assert recorded == {case["name"]: oracle.input_digest(case) for case in cases}
    r4, r8 = oracle.load_fixture("r4"), oracle.load_fixture()
    assert {name: sorted(out) for name, out in r4.items()} == {name: sorted(out) for name, out in r8.items()}
    # frazil forms where a small difference passes zero: its rate keeps two digits, not six
    loose = {"Fioo_frazil": 0.3}
    # the first window starts level, so the surface's height and slopes are r4 rounding of the depth (m, m/m)
    floor = {"So_ssh": 2.0e-4, "So_dhdx": 1.0e-7, "So_dhdy": 1.0e-7}
    for case in cases:
        name = case["name"]
        for w in range(case["hybrid"]["windows"] + 1):
            a, b = r4[name][f"o2x/{w}"], r8[name][f"o2x/{w}"]
            assert a.dtype == np.float32 and np.isfinite(a).all()
            for i, field in enumerate(oracle.O2X_FIELDS):
                scale = np.abs(b[:, i]).max()
                bound = max(loose.get(field, 1.0e-4) * scale, floor.get(field, 0.0))
                assert np.abs(a[:, i] - b[:, i]).max() <= bound, (name, w, field)
        for key, value in r4[name].items():
            want = np.float32 if r8[name][key].dtype == np.float64 else r8[name][key].dtype
            assert value.dtype == want, (name, key)
            if value.dtype == np.float32:  # non-finite only where r8 holds the 1e34 fill's products
                bad = ~np.isfinite(value)
                assert (np.abs(r8[name][key][bad]) > 1.0e28).all(), (name, key)


@requires_gpu
def test_gpu_matches_the_hybrid_oracle_word_for_word():
    report = oracle.measure()
    bad = {case: {k: v for k, v in r.items() if v} for case, r in report.items()}
    assert not any(bad.values()), bad
    assert all(len(r) > 150 for r in report.values())


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_hybrid_oracle_word_for_word"], numerics, exact)


def _mismatches(name, *, mutate=None):
    case = _case(name)
    got, want = oracle.run_gpu(case, mutate=mutate), oracle.load_fixture()[name]
    return sum(oracle.word_mismatches(got[k], want[k]) for k in want)


@requires_gpu
@pytest.mark.parametrize("attr, value, case", [
    # the means not reset each window
    ("time_average_init", lambda forcing, configs: None, "hybrid_forward"),
    # v8.4.2's standalone T0_Kelvin under E3SM's constants
    ("SHR_T0_KELVIN", 273.16, "hybrid_forward"),
    # E3SM v3.2.0's float32-rounded gravity in the sea-ice pressure cap
    ("MPAS_GRAVITY", float(np.float32(9.80616)), "hybrid_frazil"),
])
def test_a_mutated_run_loop_is_caught(monkeypatch, attr, value, case):
    monkeypatch.setattr(ho, attr, value)
    assert _mismatches(case) > 0


@requires_gpu
def test_the_freezing_coefficients_default_to_the_components():
    # configs without the open-ocean freezing coefficients take v8.4.2's defaults (coeff_0 = -1.8)
    case = _case("hybrid_frazil")
    for k in ("coeff_0", "coeff_S", "coeff_p", "coeff_pS"):
        del case["config"][f"config_open_ocean_freezing_temperature_{k}"]
    got, want = oracle.run_gpu(case), oracle.load_fixture()["hybrid_frazil"]
    bad = {k: n for k in want if (n := oracle.word_mismatches(got[k], want[k]))}
    assert not bad, bad


@requires_gpu
def test_a_default_heat_of_fusion_is_caught_on_the_non_default_case():
    # the export's Fioo_q with the default 3.34e5 where the component's is 3.0e5
    def default_fusion(ocean):
        ocean.opts = dataclasses.replace(ocean.opts, config_frazil_heat_of_fusion=3.34e5)
    assert _mismatches("hybrid_frazil_heat_of_fusion", mutate=default_fusion) > 0


@requires_gpu
def test_the_clock_lag_at_start_is_caught():
    # the clock not moved to its first coupling alarm (daysSinceStartOfSim, xtime)
    def lag(ocean):
        ocean.clock.now -= ocean.n_steps * ocean.clock.step
    assert _mismatches("hybrid_forward", mutate=lag) > 0


@requires_gpu
def test_a_nonzero_iceberg_flux_is_refused():
    case = _case("hybrid_forward")
    x2o = case["hybrid"]["x2o"].copy()
    x2o[0, 0, oracle.X2O_FIELDS.index("PFioi_bergw")] = 1.0e-9
    case["hybrid"]["x2o"] = x2o
    with pytest.raises(ConfigurationRefusal, match="iceberg"):
        oracle.run_gpu(case)


def test_every_divergence_is_listed_with_a_disposition():
    names = [d.name for d in ho.DIVERGENCES]
    assert len(names) == len(set(names))
    assert {d.disposition for d in ho.DIVERGENCES} <= {"ported", "refused", "omitted"}
    for d in ho.DIVERGENCES:
        assert d.where and d.reason
        if d.disposition == "refused":
            assert d.knob, d.name
    assert "not an E3SM configuration" in ho.HYBRID_NAME
    from woof.hex.coupled import registry
    name, module, components = registry.hybrids()["e3sm-v3.2.0-coupler+mpas-v8.4.2"]
    assert (name, module) == (ho.HYBRID_NAME, ho.__name__) and "ocean" in components


_BASE = {"config_density0": 1026.0, "config_dt": "00:02:00", "config_land_ice_flux_mode": "off"}


@pytest.mark.parametrize("change, kwargs, match", [
    ({"config_use_precip_scaling": True}, {}, "precipitation scaling"),
    ({"config_scale_dismf_by_removed_ice_runoff": True}, {}, "dismf"),
    ({"config_remove_ais_river_runoff": True}, {}, "removedRiverRunoffFlux"),
    ({"config_remove_ais_ice_runoff": True}, {}, "removedIceRunoffFlux"),
    ({"config_cvmix_kpp_use_theory_wave": True}, {}, "windSpeed10m"),
    ({"config_eke_correction_enable": True}, {}, "windSpeed10m"),
    ({"config_momentum_use_active_wave": True}, {}, "wave"),
    ({"config_submesoscale_enable": True}, {}, "submesoscale"),
    ({"config_use_ecosysTracers": True}, {}, "ecosystem"),
    ({"config_use_CFCTracers": True}, {}, "CFC"),
    ({}, {"wav_ocn_coup": "twoway"}, "wave"),
    ({"config_land_ice_flux_mode": "standalone"}, {}, "standalone"),
    ({"config_land_ice_flux_mode": "data"}, {}, "data"),
    ({"config_glc_thermal_forcing_coupling_mode": "3d"}, {}, "avgThermalForcingAtZLevels"),
    ({}, {"glc_nzoc": 4}, "avgThermalForcingAtZLevels"),
    ({"config_open_ocean_freezing_temperature_reference_pressure": -1.0}, {}, "reference pressure"),
    ({"config_density0": 1027.0}, {}, "1026"),
])
def test_the_divergences_are_refused_by_name(change, kwargs, match):
    with pytest.raises(ConfigurationRefusal, match=match) as info:
        ho.check({**_BASE, **change}, ocn_cpl_dt=1800, **kwargs)
    assert ho.HYBRID_NAME in str(info.value)


def test_the_accepted_configurations_pass():
    ho.check(_BASE, ocn_cpl_dt=1800)
    ho.check({**_BASE, "config_density0": 1027.0}, ocn_cpl_dt=1800, constants="mpas")
    for mode in ("pressure_only", "coupled"):
        ho.check({**_BASE, "config_land_ice_flux_mode": mode}, ocn_cpl_dt=1800)
    with pytest.raises((ConfigurationRefusal, ValueError)):
        ho.check(_BASE, ocn_cpl_dt=1801)
    with pytest.raises(ValueError):
        ho.check(_BASE, ocn_cpl_dt=1800, constants="cesm")


def test_the_default_path_does_not_build_the_hybrid():
    hits = [p for p in (ROOT / "woof").rglob("*.py")
            if "HybridOcean(" in p.read_text(encoding="utf-8") and p.name != "hybrid_ocean.py"
            and "verify" not in p.parts
            # the opt-in --ocean-mode mpas-ocean (X1); its tests hold that the default path imports none of it
            and p.relative_to(ROOT).as_posix() != "woof/hex/coupled/hex_atmosphere.py"]
    assert hits == []
