"""WRF-SFIRE's bulk fire smoke from the hex fire patch (woof.hex.fire_patch, [fire] fire_smoke = true), on the card.

* the smoke is passive: every other atmosphere word and every fire-grid word is the smoke-off run's;
* each step's emission is WRF's add_fire_tracer_emissions on the owner cells: ``avgw fire_tracer_smoke
  burnt_area_dt fgip 1000 / (rho dz8w)`` g/kg into the first layer (fire_smk_scheme = 0) or by the truncated
  Gaussian's layer fractions (1), times 1e6 into the ug/kg-dry row; its mass is fire_tracer_smoke times the
  consumed fuel mass, and the transported row keeps it;
* fire_atm_feedback does not scale it (WRF's smoke ignores it);
* a checkpoint continues the smoke and its accumulators word for word;
* on the MPAS suite route's column chemistry the sfire_smoke row is refused without a fire patch to feed it,
  and the patch's mass goes to the SFIRE_SMOKE_* records and the ``emitted`` ledger.
"""
import numpy as np
import pytest

from conftest import requires_gpu

#: The case's line fire starts consuming fuel at about 100 s.
STEPS = 150
SMOKE = dict(fire_smoke=True)


def _run(driver, steps):
    for _ in range(steps):
        driver.atmosphere = driver.step_device().atmosphere


def _words(driver, *, smoke_row=None):
    import cupy as cp
    atm = driver.atmosphere
    scalars = cp.asnumpy(atm.state.scalars)
    if smoke_row is not None:
        scalars = np.delete(scalars, smoke_row, axis=0)
    words = {name: cp.asnumpy(value).tobytes() for name, value in (
        ("rho", atm.state.rho), ("rho_u", atm.state.rho_u), ("rho_theta", atm.state.rho_theta),
        ("theta_m", atm.saved.theta_m), ("normal_velocity", atm.saved.normal_velocity))}
    words["scalars"] = scalars.tobytes()
    return words


def _fire_words(patch):
    import cupy as cp
    return {name: cp.asnumpy(value).tobytes() for name, value in patch.state.arrays().items()}


def _mesh_area(mesh):
    """areaCell (m2; the fire patch's geometry reads it as such)."""
    return np.asarray(mesh.arrays["areaCell"], np.float64)


@requires_gpu
@pytest.mark.parametrize("scheme", [0, 1])
def test_smoke_is_passive(scheme):
    """Smoke on is the smoke-off run with the smoke row added: every other word, and the fire grid, unchanged."""
    import cupy as cp
    from woof.verify.cases import hex_fire_patch as case

    _, plain, _ = case.build()
    _run(plain, STEPS)
    _, smoky, receipt = case.build(**SMOKE, fire_smk_scheme=scheme, fire_smk_peak=30.0)
    assert receipt["smoke"]["row"] == 1 and receipt["smoke"]["fire_smk_scheme"] == scheme
    _run(smoky, STEPS)
    assert _words(smoky, smoke_row=1) == _words(plain)
    assert _fire_words(smoky.fire_patch) == _fire_words(plain.fire_patch)
    smoke = cp.asnumpy(smoky.atmosphere.state.scalars[1])
    assert float(smoke.max()) > 0 and np.all(np.isfinite(smoke)) and float(smoke.min()) >= -1e-6 * float(smoke.max())


@requires_gpu
@pytest.mark.parametrize("scheme", [0, 1])
def test_each_steps_emission_is_wrfs(scheme):
    """One step's emission into the row, against WRF's formula in float64 from the patch's own fire grid, and its
    mass against fire_tracer_smoke times the consumed fuel."""
    import cupy as cp
    from woof.core import sfire_atm
    from woof.verify.cases import hex_fire_patch as case

    _, driver, _ = case.build(**SMOKE, fire_smk_scheme=scheme, fire_smk_peak=30.0, fire_tracer_smoke=0.03)
    _run(driver, STEPS)
    patch = driver.fire_patch
    atm = driver.atmosphere
    before = cp.asnumpy(atm.state.scalars[1]).astype(np.float64)
    patch.emit_smoke(atm)                         # the burnt_area_dt of the last step, once more
    after = cp.asnumpy(atm.state.scalars[1]).astype(np.float64)
    g = patch.geometry
    owners = g.cells[:g.n_owner]
    others = np.setdiff1d(np.arange(before.shape[1]), owners)
    assert np.array_equal(after[:, others], before[:, others])
    increment = after[:, owners] - before[:, owners]
    data, interior = patch.state.data, patch.state.interior
    consumed_fine = (cp.asnumpy(data["burnt_area_dt"][interior]).astype(np.float64)
                     * cp.asnumpy(data["fgip"][interior]).astype(np.float64)).ravel()
    consumed = np.append(consumed_fine, 0.0)[np.asarray(g.members)].sum(axis=1)
    assert consumed.sum() > 0
    rho = (cp.asnumpy(atm.state.rho[:, owners]) * cp.asnumpy(patch.zz)).astype(np.float64)
    dz = cp.asnumpy(patch.dz[:, 0, :]).astype(np.float64)
    avgw = np.asarray(g.area_ratio, np.float64)
    if scheme == 0:
        prop = np.zeros_like(rho)
        prop[0] = 1.0
    else:
        prop = cp.asnumpy(sfire_atm.truncated_gaussian(patch.dz, patch.z_at_w, patch.terrain, peak=30.0,
                                                       upper=patch.cfg.fire_tg_ub, extinction=patch.cfg.fire_smk_ext,
                                                       domain=(0, owners.size - 1, 0, 0))[:, 0, :]).astype(np.float64)
        assert np.count_nonzero(prop.sum(axis=1)) > 1
    want = prop * avgw * 0.03 * consumed * 1000.0 / (rho * dz) * 1e6
    burning = consumed > 0
    np.testing.assert_allclose(increment[:, burning], want[:, burning], rtol=2e-5, atol=1e-7 * want.max())
    if scheme == 0:
        assert not np.any(increment[1:])                       # every word above the first layer as it was
    area = g.dx * g.dy / avgw
    mass = ((increment * rho * dz).sum(axis=0) * 1e-9 * area).sum()
    assert mass == pytest.approx(0.03 * consumed.sum() * g.dx * g.dy, rel=2e-5)


def _row_mass(driver, mesh, row, scale):
    """A scalar row's mass on the whole mesh (kg): q x rho_d dz x areaCell (x ``scale``: 1e-9 for ug/kg)."""
    import cupy as cp
    atm = driver.atmosphere
    q = cp.asnumpy(atm.state.scalars[row]).astype(np.float64)
    rho = (cp.asnumpy(atm.state.rho) * cp.asnumpy(atm.vertical.zz)).astype(np.float64)
    dz = np.diff(cp.asnumpy(atm.vertical.zgrid).astype(np.float64), axis=0)
    column = (q * rho * dz).sum(axis=0) * scale
    return column, float(column @ _mesh_area(mesh))


@requires_gpu
def test_the_transported_row_keeps_the_fuel_source():
    """The row takes fire_tracer_smoke x the consumed fuel mass (receipt), the wind carries it off the fire, and the
    transport holds both rows' mass: the smoke is what was injected and the qv row is the fire's water, as the MPAS
    suite route's smoke is.  (With config_monotonic = false the post-transport negative clamp adds back every
    undershoot beside the plume: +45 % qv and +60 % smoke after 150 s.)"""
    import cupy as cp
    from woof.verify.cases import hex_fire_patch as case

    mesh, driver, _ = case.build(**SMOKE)
    patch = driver.fire_patch
    g = patch.geometry
    water = 0.0
    for _ in range(STEPS):
        driver.atmosphere = driver.step_device().atmosphere
        flux = cp.asnumpy(patch.state.data["fgrnqfx"][1:-1, 1:-1]).astype(np.float64).sum()
        water += flux * g.dx * g.dy / 2.5e6 * case.DT
    receipt = patch.receipt()["smoke"]
    assert receipt["fuel_source_kg"] > 0
    assert receipt["injected_kg"] == pytest.approx(receipt["fuel_source_kg"], rel=2e-5)
    column, smoke = _row_mass(driver, mesh, 1, 1e-9)
    _, vapour = _row_mass(driver, mesh, 0, 1.0)
    assert smoke == pytest.approx(receipt["injected_kg"], rel=1e-4)
    assert vapour == pytest.approx(water, rel=2e-4)
    owners = g.cells[:g.n_owner]
    assert float(column[np.setdiff1d(np.arange(column.size), owners)].sum()) > 0     # carried off by the wind


@requires_gpu
def test_the_case_transport_holds_a_passive_row():
    """No fire: a sharp blob on a uniform background in the passive row keeps its mass and makes no new minimum
    under the case's transport (MPAS's monotonic one).  The unlimited one gains +163 % on the blob alone (no
    background) in 150 s, all of it what the post-transport negative clamp adds back."""
    import cupy as cp
    from woof.verify.cases import hex_fire_patch as case

    mesh, driver, _ = case.build(patch=False, fire_smoke=True)
    lat = np.asarray(mesh.arrays["latCell"], np.float64)
    lon = np.asarray(mesh.arrays["lonCell"], np.float64)
    blob = case.RADIUS * np.hypot(lat, lon) < 60.0
    scalars = cp.asnumpy(driver.atmosphere.state.scalars)
    scalars[1] = 1.0e3
    scalars[1][:3, blob] = 1.0e6
    driver.atmosphere.state.scalars[...] = cp.asarray(scalars)
    _, start = _row_mass(driver, mesh, 1, 1e-9)
    _run(driver, STEPS)
    _, end = _row_mass(driver, mesh, 1, 1e-9)
    assert end == pytest.approx(start, rel=1e-5)
    assert float(driver.atmosphere.state.scalars[1].min()) >= 1.0e3 * (1 - 1e-4)          # f32 rounding, no undershoot


@requires_gpu
def test_feedback_does_not_scale_the_smoke():
    """fire_atm_feedback = 0 leaves the atmosphere alone but the fire still smokes its whole source, as in WRF."""
    from woof.verify.cases import hex_fire_patch as case

    _, off, _ = case.build(**SMOKE, fire_atm_feedback=0.0)
    _run(off, STEPS)
    _, plain, _ = case.build(patch=False, fire_smoke=True)
    _run(plain, STEPS)
    assert _words(off, smoke_row=1) == _words(plain, smoke_row=1)
    smoke = off.fire_patch.receipt()["smoke"]
    assert smoke["fuel_source_kg"] > 0
    assert smoke["injected_kg"] == pytest.approx(smoke["fuel_source_kg"], rel=2e-5)


@requires_gpu
def test_checkpoint_resume_continues_the_smoke_word_for_word():
    import pickle
    from woof.verify.cases import hex_fire_patch as case

    half = STEPS // 2
    _, straight, _ = case.build(**SMOKE)
    _run(straight, 2 * half)
    _, split, _ = case.build(**SMOKE)
    _run(split, half)
    record = pickle.loads(pickle.dumps(split.fire_patch.checkpoint_state()))
    assert record["smoke_injected_kg"].dtype == np.float64
    split.fire_patch.state = split.fire_patch._fire_state(0.0)
    split.fire_patch.smoke_expected_kg *= 0
    split.fire_patch.smoke_injected_kg *= 0
    split.fire_patch.restore(record)
    _run(split, half)
    assert _words(split) == _words(straight)
    assert _fire_words(split.fire_patch) == _fire_words(straight.fire_patch)
    assert split.fire_patch.receipt()["smoke"] == straight.fire_patch.receipt()["smoke"]
    # A checkpoint without smoke (fire_smoke = false then) does not resume a smoking patch.
    _, other, _ = case.build()
    _run(other, 1)
    with pytest.raises(ValueError, match=r"\[fire\] fire_smoke \(checkpoint False, now True\)"):
        split.fire_patch.restore(other.fire_patch.checkpoint_state())


@requires_gpu
def test_a_smoke_row_must_be_its_own():
    from woof.hex import fire_patch
    from woof.verify.cases import hex_fire_patch as case

    mesh, driver, _ = case.build(patch=False)
    with pytest.raises(ValueError, match="needs a transported smoke row"):
        fire_patch.attach(driver, mesh, case.settings(**SMOKE), qv_index=0)
    with pytest.raises(ValueError, match="is not a scalar row of its own"):
        fire_patch.attach(driver, mesh, case.settings(**SMOKE), qv_index=0, smoke_index=0)
    with pytest.raises(ValueError, match="fire_smoke is false"):
        fire_patch.attach(driver, mesh, case.settings(), qv_index=0, smoke_index=1)


@requires_gpu
def test_the_suite_column_chemistry_books_the_patch_smoke(tmp_path):
    """The sfire_smoke set on the MPAS suite route's column chemistry: refused by name until a fire patch feeds it;
    then the patch's mass is in SFIRE_SMOKE_FUEL_SOURCE / _INJECTED / _EMITTED and the ``emitted`` ledger, and the
    step's transport bucket stays the transport (none here)."""
    import cupy as cp
    import test_hex_chem_suite_v842_gpu as suite_test
    import test_hex_chem_wrf_gpu as base
    from woof.core import chem_sfire
    from woof.core.chem_state import ledger_attr, process_attr

    raw = {"schema": "gpuwm-hex.chemistry/v1", "wrf_chem": {"chem_sets": "sfire_smoke"}}
    inputs = base._profile()
    state2 = {n: inputs[n].copy() for n in ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "pressure", "rho_dry",
                                            "z_interface")}
    columns = base._columns(inputs, state2)
    area = np.full(suite_test.NCOL, 2.25e8)
    chem, dycore, session, _holder = suite_test._suite(tmp_path, raw, area, columns=columns)
    runtime = chem.runtime
    assert runtime.patch_sourced == {"emission.sfire"} and not runtime.fire_patch_bound
    with pytest.raises(ValueError, match="takes its source from the fire patch"):
        chem.step(session=session, dt=suite_test.DT)
    runtime.fire_patch_bound = True
    row = len(suite_test.REGISTRY)
    cells = cp.asarray([1, 3], dtype=cp.int32)
    nz = suite_test.NZ
    rho = cp.asarray(columns["rho_dry"])[:, cells].astype(cp.float64)
    dz = cp.diff(cp.asarray(columns["z_interface"]), axis=0)[:, cells].astype(cp.float64)
    increment = cp.zeros((nz, 2), cp.float32)
    increment[0] = cp.asarray([500.0, 1250.0], dtype=cp.float32)
    scalars = dycore.atmosphere.state.scalars
    scalars[row][:, cells] += increment
    added = (increment.astype(cp.float64) * rho * dz).sum(axis=0) * 1e-9
    injected = added * cp.asarray(area)[cells]
    expected = injected * 1.0000001
    runtime.fire_patch_smoke(cells, expected, injected, added)
    chem.step(session=session, dt=suite_test.DT)
    s = runtime.state
    alloc = {a.name: a for a in chem_sfire.ALLOCATES}
    got = lambda name: cp.asnumpy(getattr(s, process_attr(alloc[name]))[0, 0])
    np.testing.assert_array_equal(got("sfire_source_injected")[[1, 3]], cp.asnumpy(injected))
    np.testing.assert_array_equal(got("sfire_source_expected")[[1, 3]], cp.asnumpy(expected))
    assert got("sfire_source_injected")[[0, 2]].sum() == 0
    np.testing.assert_allclose(got("sfire_source_areal")[[1, 3]], cp.asnumpy(added) * 1e9, rtol=1e-6)
    emitted = float(cp.asnumpy(getattr(s, ledger_attr("emitted")))[0])
    assert emitted == pytest.approx(float(injected.sum()), rel=1e-12)
    transport = float(cp.asnumpy(getattr(s, ledger_attr("transport")))[0])
    assert abs(transport) < 1e-3 * emitted
    # The native WRF-unit history row (fire_smoke, g per kg of moist air) is the WRF route's conversion of the row.
    native = cp.asnumpy(getattr(s, process_attr(alloc["sfire_native_output"])))[0, 0, [1, 3]]
    qv = np.maximum(cp.asnumpy(cp.asarray(columns["qv"]))[0, [1, 3]], 0.0)
    np.testing.assert_allclose(native, cp.asnumpy(scalars[row][0, cells]) * 1e-6 / (1.0 + qv), rtol=1e-5)
