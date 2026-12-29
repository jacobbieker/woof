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
        # mass is conserved but for what the wind takes over the rim of a hole, the tracer stays within its range
        area = case["areaCell"].astype(np.float64)[:, None]
        before, after = (area * case["layerThickness"]).sum(), (area * out["layerThickness"]).sum()
        rim = (case["cellsOnEdge"] > case["nCells"]).any(1)          # these edges name the cell that is there first
        lost = (float(case["dt"]) * case["dvEdge"].astype(np.float64)[rim, None] * case["layerNormalVelocity"][rim]
                * case["layerThicknessEdge"][rim]).sum()
        assert rim.any() == (case["nCells"] < fct.MESH_N**2) == (lost != 0.0)
        assert abs(after - before + lost) < 1e-7 * before and word_mismatches(out["layerThickness"], case["layerThickness"])
        if case["tracerAdvection"] == "fct":
            assert out["tracer"].max() < 273.01 and word_mismatches(out["tracer"], case["tracer"])
    assert (fct.make_case(*fct.CASES[2])["cellsOnEdge"] > fct.make_case(*fct.CASES[2])["nCells"]).any()


@pytest.mark.parametrize("precision", ["r4", "r8"])
def test_the_melt_cases_cover_the_branches(precision):
    fixture, reached = melt.load_fixture(precision), dict(over=0, under=0, bed=0, between=0)
    for case in melt.cases(precision):
        out = fixture[case["name"]]
        assert not out["errors"].any() and all(np.isfinite(v).all() for v in out.values())
        floating, ocean = out["cellMask"] & 4 == 4, out["connectedOceanMask"] == 1
        assert (floating & ocean).any() and (floating & ~ocean).any()   # a shelf, and a lake
        assert (out["floatingBasalMassBal"][floating & ocean] < 0).any()
        assert not out["floatingBasalMassBal"][~(floating & ocean)].any()
        if case["option"] != "temperature_profile":
            draft, z = case["lowerSurface"][floating & ocean], case["zOcean"]
            bed = case["bedTopography"][floating & ocean]
            above = (z[None, :] >= draft[:, None]).sum(1)            # layers above the draft
            next_layer = z[np.minimum(above, len(z) - 1)]
            reached["over"] += (above == 0).sum()
            reached["under"] += (above == len(z)).sum()
            reached["bed"] += ((above > 0) & (above < len(z)) & (next_layer < bed)).sum()
            reached["between"] += ((above > 0) & (above < len(z)) & (next_layer >= bed)).sum()
        else:
            assert (case["lowerSurface"][floating & ocean] > -20.0).any()
    assert all(reached.values()), reached          # each way of taking the ocean at the draft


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
    ("fct", "tracer[p] = M(A(M(tracer[p], layerThickness[p]), M(dt, work)), hProvInv[p]);",
     "tracer[p] = A(M(M(tracer[p], layerThickness[p]), hProvInv[p]), M(M(dt, work), hProvInv[p]));", "fct_fct_varres",
     "tracer"),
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


def test_what_a_run_needs_and_refuses_before_its_first_step():
    from woof.hex.mpas_ice import forward_v842, run_v842
    base = dict(run_v842.default_config(), config_velocity_solver="sia")
    ismip7 = dict(base, config_basal_mass_bal_float="ismip7")
    named = lambda config: [name for _, name in run_v842.required(config)]
    assert not named(base) and "ismip7shelfMelt_3dSalinity" not in named(ismip7)
    assert "ismip7shelfMelt_3dSalinity" in named(dict(ismip7, config_ismip7_melt_salinity_source="data"))
    fct_on = dict(base, config_thickness_advection="fct")
    forward_v842.check_config(dict(fct_on, config_tracer_advection="fct", config_thermal_solver="temperature"), "r4", {})
    # a thermal solver advects its tracers with 'fo', a pair E3SM does not have
    with pytest.raises(ConfigurationRefusal, match="combination"):
        forward_v842.check_config(dict(fct_on, config_tracer_advection="none", config_thermal_solver="temperature"), "r4", {})
    with pytest.raises(ConfigurationRefusal, match="on_a_sphere"):
        forward_v842.check_config(dict(fct_on, config_tracer_advection="fct", on_a_sphere=True), "r4", {})


@requires_gpu
def test_the_melt_takes_the_time_at_the_steps_end(monkeypatch):
    """E3SM's clock moves before the melt, v8.4.2's after the step."""
    from woof.hex.mpas_ice import forward_v842, iceshelf_melt_e3sm, run_v842
    from woof.verify import mali_forward_oracle as fo
    case = next(c for c in fo.cases("r4") if c["name"].startswith("simple_radial_shelf"))
    seen = []
    monkeypatch.setattr(iceshelf_melt_e3sm, "melt", lambda **k: seen.append(k["days_since_start"]))
    config = dict(run_v842.default_config(), **case["config"])
    config.update(config_basal_mass_bal_float="temperature_profile", config_calving="none")
    pools = fo.device_pools(case)
    pools["geometry"]["connectedOceanMask"] = pools["geometry"]["cellMask"] * 0
    clock = forward_v842.cold_start(pools=pools, config=config)
    for _ in range(2):
        forward_v842.advance(pools=pools, config=config, clock=clock, n_steps=1)
        assert np.float32(seen[-1]) == pools["mesh"]["daysSinceStart"].get()[0] and seen[-1] > 0
    assert len(seen) == 2 and seen[0] < seen[1]


@requires_gpu
def test_the_edge_thickness_follows_the_layers_velocity(monkeypatch):
    """E3SM takes the upwind cell by the layer's own velocity, v8.4.2 by the one at its upper interface; the 'fo' flux
    under 'fct' tracers is a product of both, so it had the wrong cell's ice where the two signs differ."""
    import cupy as cp
    from woof.hex.mpas_ice import advection_v842, forward_v842, run_v842
    from woof.verify import mali_forward_oracle as fo
    case = next(c for c in fo.cases("r4") if c["name"].startswith("simple_radial_shelf"))
    seen = {}

    class Seen(Exception):
        pass

    def stop(*, mesh, geometry, velocity, **_):
        seen.update(h=geometry["layerThickness"].get(), edge=geometry["layerThicknessEdge"].get(),
                    v=velocity["layerNormalVelocity"].get(), top=velocity["normalVelocity"].get()[:, :-1],
                    cells=mesh["cellsOnEdge"].get() - 1)
        raise Seen

    monkeypatch.setattr(advection_v842, "advect_thickness_tracers", stop)
    for tracers in ("fct", "fo"):
        config = {**run_v842.default_config(), **case["config"], "config_calving": "none"}
        config.update(config_thickness_advection="fo", config_tracer_advection=tracers)
        pools = fo.device_pools(case)
        if tracers == "fct":
            pools["mesh"].setdefault("angleEdge", cp.zeros_like(pools["mesh"]["dcEdge"]))
        clock = forward_v842.cold_start(pools=pools, config=config)
        speed = pools["velocity"]["normalVelocity"]
        speed[...] = 0
        speed[::2, 0], speed[::2, 1], speed[1::4] = 1e-8, -3e-8, -0.0
        with pytest.raises(Seen):
            forward_v842.advance(pools=pools, config=config, clock=clock, n_steps=1)
        by = seen["v"] if tracers == "fct" else seen["top"]
        first = np.where(np.signbit(by), -seen["h"][seen["cells"][:, 0]], seen["h"][seen["cells"][:, 0]])
        second = np.where(np.signbit(by), seen["h"][seen["cells"][:, 1]], -seen["h"][seen["cells"][:, 1]])
        assert word_mismatches(seen["edge"], np.where(second > first, second, first)) == 0
        assert (np.signbit(seen["v"]) != np.signbit(seen["top"])).any()


@requires_gpu
def test_a_state_without_the_options_fields_is_refused_before_the_step(tmp_path):
    from woof.hex.mpas_ice import forward_v842, run_v842
    from woof.verify import mali_forward_oracle as fo
    case = next(c for c in fo.cases("r4") if c["name"].startswith("simple_radial_shelf"))
    config = {**run_v842.default_config(), **case["config"], "config_calving": "none"}
    pools = fo.device_pools(case)
    pools["mesh"].pop("angleEdge", None)
    clock = forward_v842.cold_start(pools=pools, config=config)
    forward_v842.write_restart(tmp_path / "restart.npz", pools=pools, clock=clock)
    before = pools["geometry"]["thickness"].get().tobytes()
    for change, words in ((dict(config_thickness_advection="fct", config_tracer_advection="fct"), "mesh='angleEdge' is refused"),
                          (dict(config_basal_mass_bal_float="ismip6"), "ismip6shelfMelt_gamma0")):
        with pytest.raises(ConfigurationRefusal, match=words):
            forward_v842.read_restart(tmp_path / "restart.npz", config=dict(config, **change))
        with pytest.raises(ConfigurationRefusal, match=words):
            forward_v842.advance(pools=pools, config=dict(config, **change), clock=clock, n_steps=1)
        with pytest.raises(ConfigurationRefusal, match=words):
            forward_v842.cold_start(pools=pools, config=dict(config, **change))
    assert pools["geometry"]["thickness"].get().tobytes() == before


def test_the_salinity_is_carried_only_where_it_is_read():
    """A 'constant' run kept the default 34.5 as the ocean's salinity, and a restart with 'data' melted with it."""
    from woof.hex.mpas_ice import iceshelf_melt_e3sm
    constant = {"config_basal_mass_bal_float": "ismip7"}
    data = dict(constant, config_ismip7_melt_salinity_source="data")
    state = {row[0]: None for row in iceshelf_melt_e3sm.fields(constant)}
    iceshelf_melt_e3sm.require_fields(state, constant)
    with pytest.raises(ConfigurationRefusal, match="ismip7shelfMelt_3dSalinity"):
        iceshelf_melt_e3sm.require_fields(state, data)
    assert len(iceshelf_melt_e3sm.fields(data)) == len(state) + 1


@requires_gpu
def test_a_run_from_an_input_file_takes_both_options(tmp_path):
    """The door reads the forcing by E3SM's names and axes, and a restart ends on the straight run's words."""
    import netCDF4
    from test_mali_run_door import write_input, write_namelist
    from woof.hex.cli import main
    from woof.hex.mpas_ice import run_v842
    from woof.verify import mali_forward_oracle as fo
    case = next(c for c in fo.cases("r4") if c["name"] == "simple_radial_shelf_varres")
    config = dict(case["config"], config_thickness_advection="fct", config_tracer_advection="fct", config_calving="none",
                  config_basal_mass_bal_float="ismip7", config_ismip7_melt_salinity_source="data")
    write_namelist(tmp_path / "namelist.landice", config)
    write_input(tmp_path / "input.nc", case)
    normals = np.asarray(case["pools"]["mesh"]["edgeNormalVectors"])
    fields = {"ismip6shelfMelt_zOcean": (("nISMIP6OceanLayers",), np.array([-20.0, -300.0])),
              "ismip6shelfMelt_3dThermalForcing": (("nCells", "nISMIP6OceanLayers"), np.tile([1.0, 3.0], (case["dims"]["nCells"], 1))),
              "ismip7shelfMelt_3dSalinity": (("nCells", "nISMIP6OceanLayers"), np.tile([33.0, 35.0], (case["dims"]["nCells"], 1))),
              "ismip7shelfMelt_K": ((), np.array(8.5e-5))}

    def run(folder, *source):
        return main(["ice", "run", "--namelist", str(tmp_path / "namelist.landice"), "--out", str(tmp_path / folder),
                     *source])

    first = ("--input", str(tmp_path / "input.nc"), "--precision", "r4")
    assert run("bare", *first) == 2                               # the forcing is missing: refused by name
    with netCDF4.Dataset(tmp_path / "input.nc", "a") as ds:
        ds.createDimension("nISMIP6OceanLayers", 2)
        if "angleEdge" not in ds.variables:
            ds.createVariable("angleEdge", "f4", ("nEdges",))[:] = np.arctan2(normals[:, 1], normals[:, 0])
        for name, (axes, value) in fields.items():
            ds.createVariable(name, "f4", ("Time", *axes))[0] = value
    assert run("straight", *first) == 0
    assert run("half", *first, "--steps", "1") == 0
    assert run("rest", "--restart", str(tmp_path / "half" / "restart.npz")) == 0
    end, resumed = (np.load(tmp_path / folder / "restart.npz") for folder in ("straight", "rest"))
    assert set(end.files) == set(resumed.files)
    for name in end.files:
        assert end[name].tobytes() == resumed[name].tobytes(), name
    melt_rate, forcing = end["dev:geometry/floatingBasalMassBal"], end["dev:geometry/ismip6shelfMelt_TFdraft"]
    salt = end["dev:geometry/ismip7shelfMelt_Sdraft"]
    under = melt_rate < 0
    assert under.any() and np.isfinite(end["dev:geometry/thickness"]).all()
    # between the two layers both are taken at the same depth; where the next layer is under the bed the upper one's
    # salinity stays and the forcing follows the freezing point down
    between = under & (salt > 33.0) & (salt < 35.0)
    assert between.any() and np.allclose(salt[between] - 33.0, forcing[between] - 1.0, atol=2e-4)
    assert (salt[under] >= 33.0).all() and (salt[under] <= 35.0).all() and (forcing[under] >= 1.0).all()
