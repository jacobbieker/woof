"""Opt-in crown fire for SFIRE (woof.core.sfire_crown, non-WRF): equations, refusals and fire-grid gates.

WRF 4.8.1 has no canopy fire (canhfx = canqfx = 0). ``fire_crown = 1`` ignites a node's canopy when the
surface fire-line intensity exceeds Van Wagner's (1977) critical intensity and burns WRF's canopy fuel
(fci_d at fcbr = fci_d / fct), releasing cmbcnst per kg of dry canopy fuel and its moisture (fuelmc_c)
plus the water of combustion. The host tests hold the module to an independent NumPy statement of those
equations; the device gates run the coupled model's own fire grid (``FireState``).
"""
import math

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import sfire_crown as C
from woof.core.sfire_phys import FuelTable

NX, NY, DX = 120, 60, 30.0
STEPS, DT = 120, 5.0
CHAPARRAL = 4.0          # Anderson 4: fci_d = 1.123 kg m-2, fct = 60 s in WRF's fuel table


# ------------------------------------------------------------------------------------- host: equations

def test_van_wagner_critical_intensity_matches_the_paper():
    # Van Wagner (1977): I0 = (C z h)^1.5, h = 460 + 25.9 m; z = 6 m, m = 100 % gives (0.01*6*3050)^1.5.
    assert C.van_wagner_critical_intensity(6.0, 100.0) == pytest.approx(183.0 ** 1.5)
    assert C.van_wagner_critical_intensity(4.0, 100.0) == pytest.approx(1347.5, rel=1e-4)
    assert C.van_wagner_critical_intensity(0.0, 100.0) == 0.0
    # Wetter foliage and a higher canopy base both raise the threshold.
    assert C.van_wagner_critical_intensity(6.0, 120.0) > C.van_wagner_critical_intensity(6.0, 100.0)
    assert C.van_wagner_critical_intensity(8.0, 100.0) > C.van_wagner_critical_intensity(6.0, 100.0)


def test_canopy_rows_are_wrf_fuel_table_canopy_rows():
    table = FuelTable()
    fci, rate = C.canopy_rows(table, fallback=1)
    assert fci[4] == np.float32(1.123) and rate[4] == np.float32(1.123) / np.float32(60.0)
    assert fci[10] == np.float32(1.121) and rate[10] == np.float32(1.121) / np.float32(180.0)
    for grass in (1, 3, 101, 14, 91, 0):
        assert fci[grass] == 0 and rate[grass] == 0
    # External codes map to rows as the device sfire_category does.
    assert [C.category_row(c, 1) for c in (0, 4, 101, 124, 141, 165, 189, 204, 91, 255)] == \
        [1, 4, 15, 27, 28, 41, 50, 54, 14, 14]


def _reference_step(state, flineint, fgrnhfx, ts, dt, *, model, hfgl, cmbcnst, fmc, xlv):
    """Independent float64 statement of initiation, consumption and release, node by node."""
    tign, fuel, fcbr, i0 = (state[k].astype(np.float64).copy() for k in ("tign", "fuel", "fcbr", "i0"))
    heat, water = np.zeros_like(fuel), np.zeros_like(fuel)
    for k in np.ndindex(fuel.shape):
        if fcbr[k] > 0 and tign[k] >= 1e30:
            above = flineint[k] > i0[k] if model == 1 else fgrnhfx[k] > hfgl
            if above:
                tign[k] = ts
        if tign[k] < 1e30 and fuel[k] > 0:
            burnt = min(fuel[k], fcbr[k] * dt)
            fuel[k] -= burnt
            heat[k] = burnt / dt * cmbcnst
            water[k] = burnt / dt * (fmc + 0.56) * xlv
    return dict(tign=tign, fuel=fuel, fcbr=fcbr, i0=i0), heat, water


@pytest.mark.parametrize("model", [1, 2])
def test_burn_matches_an_independent_numpy_statement(model):
    rng = np.random.default_rng(7)
    shape = (9, 11)
    table = FuelTable()
    cat = rng.choice(np.array([1, 3, 4, 8, 10, 14], np.float32), size=shape)
    cbh = rng.uniform(0.0, 8.0, size=shape).astype(np.float32)
    cbh[0, :] = 0.0                                   # no canopy base: no canopy
    crown = C.CrownModel(model=model, base_height_source="CANOPY_BASE_HEIGHT",
                         foliar_moisture=table.scalars["fuelmc_c"], hfgl=table.scalars["hfgl"],
                         cmbcnst=table.scalars["cmbcnst"])
    data = dict(nfuel_cat=cat, canopy_base_height=cbh)
    data.update(crown.initial_fields(data, table, 1, xp=np))
    fci, rate = C.canopy_rows(table, 1)
    present = (cbh > 0) & (rate[cat.astype(int)] > 0)
    i0_ref = (0.010 * cbh.astype(np.float64) * (460.0 + 25.9 * 100.0 * table.scalars["fuelmc_c"])) ** 1.5
    np.testing.assert_allclose(data["crown_i0"], i0_ref, rtol=2e-6)
    np.testing.assert_array_equal(data["crown_fuel"], np.where(present, fci[cat.astype(int)], 0))
    ref = dict(tign=data["crown_tign"], fuel=data["crown_fuel"], fcbr=data["crown_fcbr"], i0=data["crown_i0"])
    released = 0.0
    for step in range(40):
        ts, dt = 2.5 * step, 2.5
        flineint = rng.uniform(0.0, 4000.0, size=shape).astype(np.float32)
        fgrnhfx = rng.uniform(0.0, 3.0e5, size=shape).astype(np.float32)
        data.update(flineint=flineint, fgrnhfx=fgrnhfx)
        crown.burn(data, np.float32(ts), np.float32(dt), xp=np)
        ref, heat, water = _reference_step(ref, flineint, fgrnhfx, ts, dt, model=model,
                                           hfgl=table.scalars["hfgl"], cmbcnst=table.scalars["cmbcnst"],
                                           fmc=table.scalars["fuelmc_c"], xlv=2.5e6)
        np.testing.assert_array_equal(data["crown_tign"] < 1e30, ref["tign"] < 1e30)
        np.testing.assert_allclose(data["crown_fuel"], ref["fuel"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(data["fcanhfx"], heat, rtol=1e-5, atol=5.0)  # float32 tail of a burnt-out canopy
        np.testing.assert_allclose(data["fcanqfx"], water, rtol=1e-5, atol=5.0)
        released += float(np.sum(data["fcanhfx"], dtype=np.float64)) * dt
        assert data["fcanhfx"].dtype == np.float32 and data["crown_tign"].dtype == np.float32
    consumed = float(np.sum(np.where(present, fci[cat.astype(int)], 0) - data["crown_fuel"], dtype=np.float64))
    assert consumed > 0
    assert released == pytest.approx(consumed * table.scalars["cmbcnst"], rel=1e-5)


def _cfg(**kw):
    from woof.config import RunConfig
    return RunConfig(nx=5, ny=4, nz=3, dx=100.0, dy=100.0, ztop=1000.0, dt=1.0, run_seconds=10.0, **kw)


def test_crown_settings_refuse_what_cannot_run(monkeypatch):
    with pytest.raises(ValueError, match="fire_crown must be"):
        C.CrownModel(model=3)
    with pytest.raises(ValueError, match="needs a canopy base height"):
        C.CrownModel(model=1)
    C.CrownModel(model=1, base_height_source="CANOPY_BASE_HEIGHT")
    C.CrownModel(model=2)                             # the hfgl rule needs no base height
    from woof.config import RunConfig
    from woof.sfire_config import validate_fire_config
    for bad, message in ((dict(fire_crown=3), "fire_crown must be"),
                         (dict(fire_crown=1, fire_crown_cbh=-1.0), "fire_crown_cbh"),
                         (dict(fire_crown=1, fire_crown_cbh=math.nan), "fire_crown_cbh")):
        with pytest.raises(ValueError, match=message):
            validate_fire_config(_cfg(ifire=2, sr_x=4, sr_y=4, **bad))


def test_exact_mode_refuses_crown_fire(monkeypatch):
    from woof import correct_mode

    class Exact:
        mode = correct_mode.PHYSICS_MODE_EXACT
    monkeypatch.setattr(correct_mode, "resolution_of", lambda cfg: Exact())
    with pytest.raises(ValueError, match="exact"):
        C.refuse_exact_mode(object())


def test_crown_option_is_a_woof_fire_key_labelled_non_wrf():
    from woof.config import FIRE_RUN_FIELDS, RunConfig
    from woof.io.sfire_schema import sfire_history_shapes
    assert {"fire_crown", "fire_crown_cbh"} <= set(FIRE_RUN_FIELDS)
    assert _cfg().fire_crown == 0
    identity = C.CrownModel(model=1, base_height_m=6.0).identity()
    assert identity["name"] == "van_wagner_1977" and identity["wrf"].startswith("non-WRF")
    base = dict(ifire=2, sr_x=2, sr_y=2)
    assert "FIRE_CROWN_TIGN" not in sfire_history_shapes(_cfg(**base))
    assert sfire_history_shapes(_cfg(**base, fire_crown=1, fire_crown_cbh=4.0))["FIRE_CROWN_TIGN"] == (8, 10)


# ------------------------------------------------------------------------------------- device gates

def _fire(crown=None, *, cat=CHAPARRAL, max_fire_dt=None):
    import cupy as cp
    from dataclasses import replace
    from woof.core.sfire import FireOptions, FireState, registry_core_options
    from woof.core.sfire_core import IgnitionLine
    fuel = np.full((NY, NX), cat, np.float32)
    flat = np.zeros_like(fuel)
    options = FireOptions(core=replace(registry_core_options(), boundary_guard=-1), max_fire_dt=max_fire_dt)
    state = FireState.from_static(fuel, flat, flat, flat, DX, DX, options=options,
                                  ignitions=[IgnitionLine(450.0, 450.0, 450.0, 1350.0, 0., 0., 60., 1.0)])
    if crown is not None:
        state.attach_crown(crown)
    wind = (cp.full(state.shape, 5.0, cp.float32), cp.zeros(state.shape, cp.float32))
    return state, wind


def _words(a):
    a = a.get() if hasattr(a, "get") else np.asarray(a)
    return np.ascontiguousarray(a).view(np.uint32)


def _run(crown=None, steps=STEPS, **kw):
    state, wind = _fire(crown, **kw)
    trace = []
    for _ in range(steps):
        state.advance(DT, *wind)
        d = state.data
        trace.append({k: (d[k].get() if hasattr(d[k], "get") else np.asarray(d[k])).copy()
                      for k in ("flineint", "fgrnhfx", "fcanhfx", "fcanqfx", *(
                          C.STATE_FIELDS if crown is not None else ()))})
    return state, trace


def _model(base_height, model=1):
    table = FuelTable()
    return C.CrownModel(model=model, base_height_m=base_height, foliar_moisture=table.scalars["fuelmc_c"],
                        hfgl=table.scalars["hfgl"], cmbcnst=table.scalars["cmbcnst"])


@pytest.fixture(scope="module")
def baseline():
    return _run()


@requires_gpu
def test_crown_off_leaves_every_surface_word_and_zero_canopy_flux(baseline):
    state, trace = baseline
    assert state.crown is None and "crown" not in state.metadata()
    assert not any(t["fcanhfx"].any() or t["fcanqfx"].any() for t in trace)
    # A crown model on fuel without canopy (grass) changes no surface word either.
    grass, _ = _run(_model(2.0), cat=3.0, steps=30)
    plain, _ = _run(None, cat=3.0, steps=30)
    for name in ("lfn", "tign", "fuel_frac", "fgrnhfx", "fgrnqfx", "flineint", "ros"):
        assert np.array_equal(_words(grass.data[name]), _words(plain.data[name])), name
    assert not bool(grass.data["fcanhfx"].any())


@requires_gpu
def test_crowning_starts_only_above_the_van_wagner_threshold(baseline):
    _, trace = baseline
    peak = max(float(t["flineint"].max()) for t in trace)
    assert peak > 0
    fmc = 100.0 * FuelTable().scalars["fuelmc_c"]
    # Canopy base height whose critical intensity is just above / well below the fire's peak intensity.
    high = 1.05 * peak ** (2.0 / 3.0) / (0.010 * (460.0 + 25.9 * fmc))
    low = 0.25 * peak ** (2.0 / 3.0) / (0.010 * (460.0 + 25.9 * fmc))
    assert C.van_wagner_critical_intensity(high, fmc) > peak > C.van_wagner_critical_intensity(low, fmc)
    _, quiet = _run(_model(high))
    assert not any(t["fcanhfx"].any() for t in quiet)
    assert (quiet[-1]["crown_tign"] >= C.UNIGNITED).all()
    _, crowning = _run(_model(low))
    tign = crowning[-1]["crown_tign"]
    assert (tign < C.UNIGNITED).any()
    i0 = crowning[-1]["crown_i0"]
    previous = np.full(tign.shape, C.UNIGNITED, np.float32)
    for t in crowning:
        newly = (t["crown_tign"] < C.UNIGNITED) & (previous >= C.UNIGNITED)
        assert (t["flineint"][newly] > i0[newly]).all()
        previous = t["crown_tign"]
    # Every node that crowned had a surface front above I0; none crowned where the front never was.
    ever_above = np.zeros(tign.shape, bool)
    for t in crowning:
        ever_above |= t["flineint"] > i0
    assert np.array_equal(tign < C.UNIGNITED, ever_above)


@requires_gpu
@pytest.mark.parametrize("max_fire_dt", [None, 2.0])
def test_canopy_energy_and_water_are_the_canopy_fuel_consumed(max_fire_dt):
    table = FuelTable()
    model = _model(1.0)
    state, trace = _run(model, max_fire_dt=max_fire_dt)
    load = np.float32(1.123)
    fuel = trace[-1]["crown_fuel"]
    consumed = float(np.sum(np.where(trace[-1]["crown_fcbr"] > 0, load, 0) - fuel, dtype=np.float64))
    assert consumed > 0
    burnt_out = (trace[-1]["crown_tign"] < C.UNIGNITED) & (trace[-1]["crown_tign"] < STEPS * DT - 60.0 - DT)
    assert burnt_out.any() and (fuel[burnt_out] == 0).all()
    heat = sum(float(np.sum(t["fcanhfx"], dtype=np.float64)) for t in trace) * DT
    water = sum(float(np.sum(t["fcanqfx"], dtype=np.float64)) for t in trace) * DT
    assert heat == pytest.approx(consumed * table.scalars["cmbcnst"], rel=1e-5)
    # qv: the canopy fuel's own moisture (fuelmc_c per kg dry) plus the water of combustion.
    assert water / 2.5e6 == pytest.approx(consumed * (table.scalars["fuelmc_c"] + 0.56), rel=1e-5)
    # The canopy burns at fcbr = fci_d / fct: a node that crowned releases fci_d * cmbcnst over fct seconds.
    node = tuple(np.argwhere(burnt_out)[0])
    rates = [t["fcanhfx"][node] for t in trace if t["fcanhfx"][node] > 0]
    assert sum(rates) * DT == pytest.approx(float(load) * table.scalars["cmbcnst"], rel=1e-5)
    assert max(rates) == pytest.approx(float(load) / 60.0 * table.scalars["cmbcnst"], rel=1e-5)


@requires_gpu
def test_hfgl_rule_crowns_where_the_surface_flux_exceeds_hfgl(baseline):
    _, trace = baseline
    hfgl = FuelTable().scalars["hfgl"]
    _, crowning = _run(_model(0.0, model=2))
    ever_above = np.zeros(trace[0]["fgrnhfx"].shape, bool)
    for t in crowning:
        ever_above |= (t["fgrnhfx"] > hfgl) & (t["crown_fcbr"] > 0)
    assert np.array_equal(crowning[-1]["crown_tign"] < C.UNIGNITED, ever_above)


@requires_gpu
def test_restart_continues_the_crown_fire_exactly():
    from woof.core.sfire import FireState
    whole, wind = _fire(_model(1.0))
    half, _ = _fire(_model(1.0))
    for _ in range(STEPS // 2):
        whole.advance(DT, *wind)
        half.advance(DT, *wind)
    meta = half.metadata()
    assert meta["crown"]["model"] == 1
    resumed = FireState.from_restart(half.arrays(), meta)
    assert resumed.crown == half.crown
    for _ in range(STEPS // 2):
        whole.advance(DT, *wind)
        resumed.advance(DT, *wind)
    for name in ("lfn", "fgrnhfx", *C.STATE_FIELDS, "fcanhfx", "fcanqfx"):
        assert np.array_equal(_words(whole.data[name]), _words(resumed.data[name])), name


@requires_gpu
def test_coarse_canopy_fluxes_sum_the_fire_cells_like_the_surface_exchange():
    import cupy as cp
    rng = np.random.default_rng(3)
    fine = [rng.uniform(0, 1e5, (8, 12)).astype(np.float32) for _ in range(2)]
    heat, water = C.coarse_canopy_fluxes(cp.asarray(fine[0]), cp.asarray(fine[1]), 4, 2, 0.5)
    for got, src in ((heat, fine[0]), (water, fine[1])):
        expect = 0.5 * src.astype(np.float64).reshape(4, 2, 3, 4).sum(axis=(1, 3)) / 8.0
        np.testing.assert_allclose(got.get() if hasattr(got, "get") else np.asarray(got), expect, rtol=1e-6)


# ------------------------------------------------------------------------------------- coupled gate

def _coupled(cp, **crown):
    from dataclasses import replace
    from woof.core.sfire_coupler import FireCoupler
    from test_sfire_restart_coupled_gpu import _coupled_state
    state, cfg, driver = _coupled_state(cp)
    cfg = replace(cfg, fire_fuel_cat=4, **crown)
    driver.fire = FireCoupler(state, cfg, driver.fields, {})
    return state, cfg, driver


@requires_gpu
def test_coupled_canopy_fluxes_reach_the_atmosphere_and_restart(tmp_path):
    import cupy as cp
    from woof.core.dycore import run_steps
    from woof.io import restart
    from woof.io.restart import STATE_SERIALIZED_ATTRS
    from woof.io.sfire_schema import sfire_history_shapes
    from test_restart import _assert_restart_equal
    plain, cfg0, off = _coupled(cp)
    quiet, _, high = _coupled(cp, fire_crown=1, fire_crown_cbh=60.0)
    run_steps(plain, cfg0, 6)
    run_steps(quiet, cfg0, 6)
    # A crown model that never crowns leaves every atmosphere word as the run without it.
    assert not bool(high.fire.grid.data["fcanhfx"].any())
    for name in STATE_SERIALIZED_ATTRS:
        value = getattr(plain, name, None)
        if value is not None:
            assert cp.asnumpy(value).tobytes() == cp.asnumpy(getattr(quiet, name)).tobytes(), name
    assert "crown" not in off.fire.setup_identity()
    state, cfg, driver = _coupled(cp, fire_crown=1, fire_crown_cbh=0.5)
    run_steps(state, cfg, 6)
    fire = driver.fire
    assert fire.setup_identity()["crown"]["wrf"].startswith("non-WRF")
    assert fire.output_attributes()["FIRE_CROWN_MODEL"] == "van_wagner_1977"
    canhfx = cp.asnumpy(fire.data["canhfx"])
    assert canhfx.max() > 0
    fine = cp.asnumpy(fire.grid.data["fcanhfx"][fire.grid.interior]).astype(np.float64)
    expect = fine.reshape(cfg.ny, cfg.sr_y, cfg.nx, cfg.sr_x).sum(axis=(1, 3)) / (cfg.sr_x * cfg.sr_y)
    np.testing.assert_allclose(canhfx, cfg.fire_atm_feedback * expect, rtol=1e-5, atol=1e-3)
    # The crowned columns warm more than the surface fire alone warms them.
    assert not np.array_equal(cp.asnumpy(fire.data["rthfrten"]), cp.asnumpy(off.fire.data["rthfrten"]))
    fields = {name: value.shape for name, value in fire.output_fields().items()}
    assert fields == sfire_history_shapes(cfg)
    # Through a disk checkpoint, the crown fire continues word for word.
    split, _, _ = _coupled(cp, fire_crown=1, fire_crown_cbh=0.5)
    reference, _, _ = _coupled(cp, fire_crown=1, fire_crown_cbh=0.5)
    run_steps(split, cfg, 3)
    mid = restart.write_restart(tmp_path / "crown-mid.npz", split, cfg)
    resumed, _, _ = _coupled(cp, fire_crown=1, fire_crown_cbh=0.5)
    restart.restore_restart(mid, resumed, cfg)
    run_steps(resumed, cfg, 3)
    run_steps(reference, cfg, 6)
    _assert_restart_equal(restart.write_restart(tmp_path / "crown-full.npz", reference, cfg),
                          restart.write_restart(tmp_path / "crown-resumed.npz", resumed, cfg))
    other, _, _ = _coupled(cp, fire_crown=2)
    with pytest.raises(ValueError, match="crown"):
        restart.restore_restart(mid, other, replace_cfg(cfg, fire_crown=2))


def replace_cfg(cfg, **kw):
    from dataclasses import replace
    return replace(cfg, **kw)
