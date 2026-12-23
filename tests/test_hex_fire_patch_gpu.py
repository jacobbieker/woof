"""Hex fire patch (woof.hex.fire_patch) coupled to the resident hex dycore, CUDA.

* fire_atm_feedback = 0 burns the fire and leaves every atmosphere word as the run without a patch;
* with feedback the heat and water put into the columns are the fire's released power and water;
* the WRF-route oracle on the flat idealised case (woof.verify.cases.hex_fire_patch): the WRF
  route's SFIRE (FireCoupler on an ARW domain whose fire grid is the patch's) under the same fire-grid
  wind burns the same fire as the hex patch, one-way and coupled.
"""
import numpy as np
import pytest

from conftest import requires_gpu

STEPS = 120
CP = 1004.5
XLV = 2.5e6


def _atmosphere_words(driver):
    import cupy as cp
    atm = driver.atmosphere
    return {name: cp.asnumpy(value).tobytes() for name, value in (
        ("rho", atm.state.rho), ("rho_u", atm.state.rho_u), ("rho_theta", atm.state.rho_theta),
        ("scalars", atm.state.scalars), ("theta_m", atm.saved.theta_m),
        ("normal_velocity", atm.saved.normal_velocity))}


def _burnt(patch_or_grid):
    import cupy as cp
    frac = patch_or_grid.data["fuel_frac"][1:-1, 1:-1]
    return cp.asnumpy(frac < 1.0)


def _run(driver, steps):
    for _ in range(steps):
        driver.atmosphere = driver.step_device().atmosphere


def _column_budget(patch):
    """(heat W, water kg/s) the held tendencies put into the owner columns."""
    import cupy as cp
    g = patch.geometry
    th, qv = patch.last_tendencies
    atm_rho = cp.asnumpy(patch._last_rho).astype(np.float64)[:, 0, :]
    dz = cp.asnumpy(patch.dz).astype(np.float64)[:, 0, :]
    area = g.dx * g.dy / g.area_ratio
    heat = (atm_rho * CP * cp.asnumpy(th).astype(np.float64) * dz).sum(axis=0) @ area
    water = (atm_rho * cp.asnumpy(qv).astype(np.float64) * dz).sum(axis=0) @ area
    return heat, water


@requires_gpu
def test_feedback_off_burns_and_leaves_the_atmosphere_words():
    from woof.verify.cases import hex_fire_patch as case

    _, plain, _ = case.build(patch=False)
    _run(plain, STEPS)
    _, coupled, receipt = case.build(fire_atm_feedback=0.0)
    _run(coupled, STEPS)
    assert receipt["geometry"]["fire_shape"] == list(case.FIRE_SHAPE)
    assert _atmosphere_words(coupled) == _atmosphere_words(plain)
    assert _burnt(coupled.fire_patch.state).sum() > 0
    assert coupled.fire_patch.launches == 0


@requires_gpu
def test_column_heat_and_water_are_the_fires():
    import cupy as cp
    from woof.verify.cases import hex_fire_patch as case

    _, driver, receipt = case.build()
    patch = driver.fire_patch
    theta0 = cp.asnumpy(driver.atmosphere.saved.theta_m).astype(np.float64)
    _run(driver, STEPS)
    heat, water = _column_budget(patch)
    g = patch.geometry
    outputs = patch.state.outputs()
    power = float(cp.asnumpy(outputs["fgrnhfx"][1:-1, 1:-1]).astype(np.float64).sum()) * g.dx * g.dy
    vapour = float(cp.asnumpy(outputs["fgrnqfx"][1:-1, 1:-1]).astype(np.float64).sum()) * g.dx * g.dy / XLV
    assert power > 1e6                                   # a burning grass line, megawatts
    assert heat == pytest.approx(power, rel=2e-4)
    assert water == pytest.approx(vapour, rel=2e-4)
    theta = cp.asnumpy(driver.atmosphere.saved.theta_m).astype(np.float64)
    owners = g.cells[:g.n_owner]
    assert np.all(np.isfinite(theta))
    assert (theta - theta0)[0, owners].max() > 0.05      # the air over the fire warms
    others = np.setdiff1d(np.arange(theta.shape[1]), g.cells)
    assert np.abs(theta - theta0)[:, others].max() < (theta - theta0)[0, owners].max()
    assert float(cp.asnumpy(driver.atmosphere.state.scalars[0]).max()) > 0.0
    assert patch.launches > 0 and receipt["water"].startswith("applied")


def _wrf_fire_wind(u):
    import cupy as cp
    from woof.core.dycore import run_steps
    from woof.verify.cases import hex_fire_patch as case
    state, cfg, physics = case.wrf_twin(u=u, fire_atm_feedback=0.0, dt=case.TWIN_DT)
    run_steps(state, cfg, 1)
    vx = cp.asnumpy(physics.fire.grid.data["vx"][1:-1, 1:-1]).astype(np.float64)
    return vx


@requires_gpu
@pytest.mark.parametrize("feedback", [0.0, 1.0])
def test_wrf_route_twin_burns_the_same_fire(feedback):
    """The WRF route's SFIRE on an ARW twin whose fire grid is the patch's, in a uniform wind
    scaled so its fire-grid wind is the hex patch's: the same cells burn, one-way and coupled
    (to 3 % of the burnt cells, the head to one fire cell; measured: identical)."""
    import cupy as cp
    from woof.core.dycore import run_steps
    from woof.verify.cases import hex_fire_patch as case

    _, driver, _ = case.build(fire_atm_feedback=feedback)
    vx, vy = driver.fire_patch.fire_winds(driver.atmosphere.saved.normal_velocity)
    hex_wind = float(cp.asnumpy(vx[1:-1, 1:-1]).astype(np.float64).mean())
    assert 3.0 < hex_wind < 5.0 and abs(float(vy[1:-1, 1:-1].mean())) < 0.05 * hex_wind
    unit = _wrf_fire_wind(1.0)
    assert np.ptp(unit) < 1e-5 * unit.mean()
    _run(driver, STEPS)
    state, cfg, physics = case.wrf_twin(u=hex_wind / unit.mean(), fire_atm_feedback=feedback, dt=case.TWIN_DT)
    run_steps(state, cfg, int(round(STEPS * case.DT / case.TWIN_DT)))
    twin_wind = float(cp.asnumpy(physics.fire.grid.data["vx"][1:-1, 1:-1]).astype(np.float64).mean())
    if feedback == 0.0:
        assert twin_wind == pytest.approx(hex_wind, rel=1e-4)
    hex_burnt, wrf_burnt = _burnt(driver.fire_patch.state), _burnt(physics.fire.grid)
    assert wrf_burnt.sum() > 50
    assert np.logical_xor(hex_burnt, wrf_burnt).sum() <= 0.03 * wrf_burnt.sum()
    head_hex = np.flatnonzero(hex_burnt.any(axis=0)).max()
    head_wrf = np.flatnonzero(wrf_burnt.any(axis=0)).max()
    assert abs(int(head_hex) - int(head_wrf)) <= 1


def _fire_words(patch):
    import cupy as cp
    return {name: cp.asnumpy(value).tobytes() for name, value in patch.state.arrays().items()}


@requires_gpu
def test_checkpoint_resume_continues_the_fire_word_for_word(tmp_path):
    """A checkpoint's fire record (HexFirePatch.checkpoint_state, through pickle as the carrier) put back
    into a fresh fire grid continues it: the split run's atmosphere and fire words are the straight run's.
    The straight run also writes its fire grid (WRF SFIRE names) at a 30 s cadence."""
    import pickle
    from netCDF4 import Dataset
    from woof.verify.cases import hex_fire_patch as case

    half = STEPS // 2
    _, straight, _ = case.build()
    straight.fire_patch.history = (tmp_path / "fire-patch.nc", 30.0)
    _run(straight, 2 * half)
    _, split, _ = case.build()
    _run(split, half)
    record = pickle.loads(pickle.dumps(split.fire_patch.checkpoint_state()))
    split.fire_patch.state = split.fire_patch._fire_state(0.0)        # what a resume's attach builds
    restored = split.fire_patch.restore(record)
    assert restored["restored_fire_seconds"] == half * case.DT
    _run(split, half)
    assert _burnt(straight.fire_patch.state).sum() > 0
    assert _fire_words(split.fire_patch) == _fire_words(straight.fire_patch)
    assert split.fire_patch.state.metadata() == straight.fire_patch.state.metadata()
    assert _atmosphere_words(split) == _atmosphere_words(straight)
    with Dataset(tmp_path / "fire-patch.nc") as history:
        assert len(history.dimensions["Time"]) == int(2 * half * case.DT // 30)
        assert history["FUEL_FRAC"].shape[1:] == case.FIRE_SHAPE
        assert float(history["XTIME"][-1]) == 2 * half * case.DT / 60.0
        assert {"LFN", "TIGN_G", "FGRNHFX", "FXLAT", "FXLONG"} <= set(history.variables)
        assert abs(float(history["FXLAT"][:].mean())) < 0.01


@requires_gpu
def test_a_resume_with_another_patch_is_refused_by_name():
    from dataclasses import replace
    from woof.verify.cases import hex_fire_patch as case

    _, driver, _ = case.build()
    _run(driver, 2)
    record = driver.fire_patch.checkpoint_state()
    driver.fire_patch.settings = replace(driver.fire_patch.settings, dx=20.0)
    with pytest.raises(ValueError, match=r"\[fire_patch\] dx \(checkpoint 10.0, now 20.0\)"):
        driver.fire_patch.restore(record)
