"""Opt-in crown fire (woof.core.sfire_crown, non-WRF) on the hex fire patch (woof.hex.fire_patch), on the card.

* a crown model that never crowns leaves every atmosphere and surface-fire word as the run without it;
* with crowning, the heat and water put into the columns are the ground plus the canopy fire's power and water;
* the WRF route's SFIRE on the ARW twin (woof.verify.cases.hex_fire_patch.wrf_twin) with the same crown model
  crowns the same fire-grid nodes, one-way and coupled;
* a checkpoint continues the crown fire word for word, fire-patch.nc and the receipt carry the non-WRF label,
  and a resume with another fire_crown is refused by name.
"""
import numpy as np
import pytest

from conftest import requires_gpu

STEPS = 120
CP = 1004.5
XLV = 2.5e6
#: Chaparral (fuel category 4) carries canopy fuel in the WRF fuel table (fci_d 1.123 kg m-2, fct 60 s).
CHAPARRAL = dict(fire_fuel_cat=4)
#: Van Wagner (1977) with a low canopy base: the surface front crowns.
VAN_WAGNER = dict(CHAPARRAL, fire_crown=1, fire_crown_cbh=0.5)


def _run(driver, steps):
    for _ in range(steps):
        driver.atmosphere = driver.step_device().atmosphere


def _atmosphere_words(driver):
    import cupy as cp
    atm = driver.atmosphere
    return {name: cp.asnumpy(value).tobytes() for name, value in (
        ("rho", atm.state.rho), ("rho_u", atm.state.rho_u), ("rho_theta", atm.state.rho_theta),
        ("scalars", atm.state.scalars), ("theta_m", atm.saved.theta_m),
        ("normal_velocity", atm.saved.normal_velocity))}


def _fire_words(state, names=None):
    import cupy as cp
    arrays = state.arrays()
    return {name: cp.asnumpy(value).tobytes() for name, value in arrays.items() if names is None or name in names}


def _crowned(grid):
    import cupy as cp
    from woof.core.sfire_crown import UNIGNITED
    return cp.asnumpy(grid.data["crown_tign"][1:-1, 1:-1] < UNIGNITED)


def _burnt(grid):
    import cupy as cp
    return cp.asnumpy(grid.data["fuel_frac"][1:-1, 1:-1] < 1.0)


@requires_gpu
def test_a_crown_model_that_never_crowns_leaves_every_word():
    """fire_crown = 1 with a canopy base no surface fire reaches: the canopy fluxes stay zero, and every
    atmosphere word and every surface-fire word is the crown-off run's."""
    import cupy as cp
    from woof.verify.cases import hex_fire_patch as case

    _, plain, receipt = case.build(**CHAPARRAL)
    assert "non_wrf" not in receipt and plain.fire_patch.state.crown is None
    _run(plain, STEPS)
    _, quiet, crown_receipt = case.build(**CHAPARRAL, fire_crown=1, fire_crown_cbh=60.0)
    _run(quiet, STEPS)
    assert crown_receipt["non_wrf"]["fire_crown"]["wrf"].startswith("non-WRF")
    assert _burnt(plain.fire_patch.state).sum() > 50
    assert not bool(cp.any(quiet.fire_patch.state.data["fcanhfx"]))
    assert _atmosphere_words(quiet) == _atmosphere_words(plain)
    surface = set(plain.fire_patch.state.arrays())
    assert _fire_words(quiet.fire_patch.state, surface) == _fire_words(plain.fire_patch.state)


@requires_gpu
@pytest.mark.parametrize("crown", [VAN_WAGNER, dict(CHAPARRAL, fire_crown=2)], ids=["van_wagner", "hfgl"])
def test_column_heat_and_water_are_the_ground_and_canopy_fires(crown):
    import cupy as cp
    from woof.verify.cases import hex_fire_patch as case

    _, driver, _ = case.build(**crown)
    patch = driver.fire_patch
    _, plain, _ = case.build(**CHAPARRAL)
    _run(driver, STEPS)
    _run(plain, STEPS)
    g = patch.geometry
    th, qv = patch.last_tendencies
    rho = cp.asnumpy(patch._last_rho).astype(np.float64)[:, 0, :]
    dz = cp.asnumpy(patch.dz).astype(np.float64)[:, 0, :]
    area = g.dx * g.dy / g.area_ratio
    heat = (rho * CP * cp.asnumpy(th).astype(np.float64) * dz).sum(axis=0) @ area
    water = (rho * cp.asnumpy(qv).astype(np.float64) * dz).sum(axis=0) @ area
    out = patch.state.outputs()
    total = lambda name: float(cp.asnumpy(out[name][1:-1, 1:-1]).astype(np.float64).sum()) * g.dx * g.dy
    canopy = total("fcanhfx")
    assert canopy > 1e5                                              # the canopy burns
    assert heat == pytest.approx(total("fgrnhfx") + canopy, rel=2e-4)
    assert water == pytest.approx((total("fgrnqfx") + total("fcanqfx")) / XLV, rel=2e-4)
    assert float(patch.canopy_power_w) == pytest.approx(canopy, rel=1e-6)
    receipt = patch.receipt()
    assert receipt["crowned_fire_cells"] == int(_crowned(patch.state).sum()) > 0
    assert receipt["non_wrf"]["fire_crown"]["name"] == {1: "van_wagner_1977", 2: "heat_flux_threshold_hfgl"}[
        crown["fire_crown"]]
    # The crowned columns take more heat than the surface fire gives them.
    theta, theta_plain = (cp.asnumpy(d.atmosphere.saved.theta_m).astype(np.float64) for d in (driver, plain))
    assert np.all(np.isfinite(theta))
    owners = g.cells[:g.n_owner]
    assert theta[:, owners].sum() > theta_plain[:, owners].sum()


@requires_gpu
@pytest.mark.parametrize("feedback", [0.0, 1.0])
def test_wrf_route_twin_crowns_the_same_nodes(feedback):
    """The WRF route's SFIRE with the same crown model on the ARW twin (fire grid = the patch's, wind scaled to
    the patch's fire-grid wind) crowns the same nodes, one-way and coupled (to 3 % of the crowned nodes, the
    crown head to one fire cell)."""
    import cupy as cp
    from woof.core.dycore import run_steps
    from woof.verify.cases import hex_fire_patch as case

    _, driver, _ = case.build(fire_atm_feedback=feedback, **VAN_WAGNER)
    vx, _ = driver.fire_patch.fire_winds(driver.atmosphere.saved.normal_velocity)
    hex_wind = float(cp.asnumpy(vx[1:-1, 1:-1]).astype(np.float64).mean())
    state, cfg, physics = case.wrf_twin(u=1.0, fire_atm_feedback=0.0, dt=case.TWIN_DT, **CHAPARRAL)
    run_steps(state, cfg, 1)
    unit = float(cp.asnumpy(physics.fire.grid.data["vx"][1:-1, 1:-1]).astype(np.float64).mean())
    _run(driver, STEPS)
    state, cfg, physics = case.wrf_twin(u=hex_wind / unit, fire_atm_feedback=feedback, dt=case.TWIN_DT,
                                        **VAN_WAGNER)
    run_steps(state, cfg, int(round(STEPS * case.DT / case.TWIN_DT)))
    assert physics.fire.grid.crown is not None
    hex_crowned, wrf_crowned = _crowned(driver.fire_patch.state), _crowned(physics.fire.grid)
    assert wrf_crowned.sum() > 50
    assert np.logical_xor(hex_crowned, wrf_crowned).sum() <= 0.03 * wrf_crowned.sum()
    head_hex = np.flatnonzero(hex_crowned.any(axis=0)).max()
    head_wrf = np.flatnonzero(wrf_crowned.any(axis=0)).max()
    assert abs(int(head_hex) - int(head_wrf)) <= 1


@requires_gpu
def test_checkpoint_resume_continues_the_crown_fire_word_for_word(tmp_path):
    import pickle
    from netCDF4 import Dataset
    from dataclasses import replace
    from woof.verify.cases import hex_fire_patch as case

    half = STEPS // 2
    _, straight, _ = case.build(**VAN_WAGNER)
    straight.fire_patch.history = (tmp_path / "fire-patch.nc", 30.0)
    _run(straight, 2 * half)
    _, split, _ = case.build(**VAN_WAGNER)
    _run(split, half)
    record = pickle.loads(pickle.dumps(split.fire_patch.checkpoint_state()))
    assert {"crown_tign", "crown_fuel", "crown_fcbr", "crown_i0"} <= set(record["arrays"])
    assert record["metadata"]["crown"]["model"] == 1
    split.fire_patch.state = split.fire_patch._fire_state(0.0)        # what a resume's attach builds
    split.fire_patch.restore(record)
    _run(split, half)
    assert _crowned(straight.fire_patch.state).sum() > 0
    assert _fire_words(split.fire_patch.state) == _fire_words(straight.fire_patch.state)
    assert split.fire_patch.state.metadata() == straight.fire_patch.state.metadata()
    assert _atmosphere_words(split) == _atmosphere_words(straight)
    with Dataset(tmp_path / "fire-patch.nc") as history:
        assert {"FIRE_CROWN_TIGN", "FIRE_CROWN_FUEL", "FCANHFX", "FCANQFX"} <= set(history.variables)
        assert history.FIRE_CROWN_MODEL == "van_wagner_1977"
        assert history.FIRE_CROWN_WRF.startswith("non-WRF")
        assert float(np.asarray(history["FCANHFX"][:]).max()) > 0
    # A resume with another fire_crown is refused by name.
    patch = split.fire_patch
    patch.settings = replace(patch.settings, fire=dict(patch.settings.fire, fire_crown=2))
    with pytest.raises(ValueError, match=r"\[fire\] fire_crown \(checkpoint 1, now 2\)"):
        patch.restore(record)
