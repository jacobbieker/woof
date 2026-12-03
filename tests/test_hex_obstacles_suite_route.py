"""--obstacle-opt (and obstacle_heat_opt) on the MPAS suite route (mpasphys.runtime_v842).

The suite route steps the same resident dycore driver (cuda_driver.CudaDryDycoreDriver) as the WOOF-physics
route, so the obstacle momentum and heat terms run at the same seats of its RK stage.  What differs is the
scalar block: the suite's theta_m is moist with its own qv row, so the heat takes the row from the suite's
scalar names.  Host: the door resolves instead of refusing, refuses by name where the seat is absent, the
runtime attaches with the suite's qv row and the carrier records the identity.  Device: with a qv row the kernel
divides theta_m by (1 + Rv/Rd qv) and scales the tendency by it, word for word against a float32 replay, and the
air still gains what the surfaces give up.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_hex_obstacle_heat as heat_tests  # noqa: E402

from woof.hex import forecast_door as door  # noqa: E402


def _resolved(**kw):
    return SimpleNamespace(**{"w_damping_crit_cfl": None, "inflow_perturbation_options": None,
                              "samehost_devices": None, "hosts": None, **kw})


def test_the_door_admits_one_card_and_refuses_runs_off_the_seat():
    settings = {"obstacle_opt": 1, "obstacle_file": "/x"}
    assert door.suite_route_seat_refusal(_resolved(obstacle_settings=settings), environ={}) is None
    for kw, environ, where in (({"samehost_devices": "0,1"}, {}, "--samehost-devices"),
                               ({"hosts": "a,b"}, {}, "--hosts"),
                               ({}, {"WOOF_HEX_HOSTS": "a,b"}, "--hosts")):
        refusal = door.suite_route_seat_refusal(_resolved(obstacle_settings=settings, **kw), environ=environ)
        assert "--obstacle-opt" in refusal and where in refusal and "never applied" in refusal


def test_the_door_refuses_a_moving_region_with_obstacles():
    from woof.hex import fullstep_lts_admission
    switch = fullstep_lts_admission.MOVING_LAUNCH_VARIABLES[0]
    refusal = door.suite_route_seat_refusal(_resolved(obstacle_settings={"obstacle_opt": 1}),
                                            environ={switch: "1"})
    assert "--obstacle-opt" in refusal and "moving region" in refusal


def test_the_suite_route_resolves_the_obstacles_instead_of_refusing(tmp_path):
    source = inspect.getsource(door._run_forecast)
    assert "the MPAS suite route would accept them and never apply them" not in source
    assert "arguments.obstacle_settings = _resolve_obstacles(arguments)" in source
    product = tmp_path / "buildings_hex.nc"
    product.write_bytes(b"")
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    args = parser.parse_args(["--obstacle-opt", "1", "--obstacle-file", str(product),
                              "--obstacle-heat-opt", "1", "--obstacle-wall-temperature", "300",
                              "--obstacle-roof-temperature", "305"])
    resolved = door._resolve_obstacles(args)
    assert resolved["obstacle_heat_opt"] == 1 and resolved["obstacle_wall_temperature"] == 300.0
    assert "MPAS suite" in {a.dest: a.help for a in parser._actions}["obstacle_opt"]


def test_the_runtime_attaches_with_the_suites_qv_row_and_the_carrier_records_it():
    from woof.hex.mpasphys import moving_v842, runtime_v842
    run = inspect.getsource(runtime_v842)
    assert "attach_obstacles(dycore, ObstacleSettings(**settings), qv_index=qv_row)" in run
    assert "list(names).index('qv')" in run
    assert "check_restart_identity(dycore, obstacles_carried)" in run
    assert "a native-file restart" in run.split("obstacle_settings = getattr(arguments")[1].split(
        "attach_obstacles(")[0]
    carrier = inspect.getsource(moving_v842.MovingRoute.carrier_payload)
    assert "payload['obstacles'] = checkpoint_identity(dycore)" in carrier


def test_an_explicit_qv_row_is_carried_to_the_heat():
    from woof.hex import obstacles
    assert "qv_index" in inspect.signature(obstacles.attach).parameters


# --------------------------------------------------------------------------- device

def test_the_moist_heat_is_a_float32_replay_and_closes():
    cp = pytest.importorskip("cupy")
    from woof.hex import obstacles
    from woof.hex.cuda_gwdo_v841 import CP_F32
    from woof.hex.cuda_physics_v841 import RV_OVER_RD_F32
    from woof.verify.cases import hex_obstacles as case

    f32 = np.float32
    mesh, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    obstacles.attach(driver, heat_tests._heat_settings(), heat_tests._column(mesh, 7, 20.0), qv_index=0)
    obs = driver.obstacles
    heat = obs.heat
    assert heat is not None and heat.qv_index == 0
    for _ in range(3):
        driver.atmosphere = driver.step_device().atmosphere
    atm = driver.atmosphere
    nlev, ne, nc, max_edges = obs.shape
    rng = np.random.default_rng(7)
    qv = rng.uniform(0.004, 0.016, (1, nlev, nc)).astype(f32)
    # The suite's state: its scalar block holds qv in row 0 (the dry case's state carries none).
    state = SimpleNamespace(rho=atm.state.rho, scalars=cp.asarray(qv))
    diag, zz = atm.saved, atm.vertical.zz
    heat.flux_out = cp.zeros((heat.count, heat.nslot), cp.float32)
    tend = cp.zeros_like(atm.state.rho_theta)
    obs.apply_heat(tend, state, diag, zz, dt=0.2)
    get = cp.asnumpy
    cell = get(heat.cell).astype(np.int64)
    k, c = np.divmod(cell, nc)
    ts, aov, dz = get(heat.ts), get(heat.aov), get(heat.dz)
    moist = (f32(1.0) + (RV_OVER_RD_F32 * qv.reshape(-1)[cell]).astype(f32)).astype(f32)
    theta = (get(diag.theta_m).ravel()[cell].astype(f32) / moist).astype(f32)
    # The flux laws see the dry theta: the kernel's faces equal the probe's on the dry theta.
    from woof.core.obstacles import heat_flux_probe
    u = get(diag.normal_velocity).reshape(nlev, ne)
    eoc, neoc, wt = get(obs.edges_on_cell), get(obs.n_edges_on_cell), get(obs.ke_weight)
    vsq = np.zeros(cell.size, f32)
    for s in range(max_edges):
        live = s < neoc[c]
        ue = u[k, eoc[c, s]]
        vsq = np.where(live, (vsq + (wt[c, s] * (ue * ue).astype(f32)).astype(f32)).astype(f32), vsq)
    speed = np.sqrt(vsq).astype(f32)
    da = (get(atm.state.rho).ravel()[cell] * get(zz).ravel()[cell]).astype(f32)
    exner = get(diag.exner).ravel()[cell].astype(f32)
    rows, slots = np.nonzero(ts > 0)
    kind = (slots == max_edges).astype(np.int32)
    expect_flux = np.zeros_like(ts)
    expect_flux[rows, slots] = heat_flux_probe(
        kind, dz[rows], np.full(rows.size, heat.z0, f32), speed[rows], np.zeros(rows.size, f32),
        theta[rows], (ts[rows, slots] / exner[rows]).astype(f32), da[rows], np.full(rows.size, 0.2, f32))
    flux = get(heat.flux_out)
    np.testing.assert_array_equal(flux, expect_flux)
    total = np.zeros(cell.size, f32)
    for s in range(heat.nslot):
        on = ts[:, s] > 0
        total = np.where(on, (total + (flux[:, s] * aov[:, s]).astype(f32)).astype(f32), total)
    zzc = get(zz).ravel()[cell].astype(f32)
    rate = ((moist * total).astype(f32) / (zzc * CP_F32).astype(f32)).astype(f32)
    expect = np.zeros(nlev * nc, f32)
    expect[cell] = (f32(0.0) - rate).astype(f32)
    np.testing.assert_array_equal(get(tend).ravel(), expect)
    # rho_zz theta_m gains (1 + Rv/Rd qv) times the dry heat: the air's theta gains what the surfaces give up.
    area = np.asarray(mesh.arrays["areaCell"], np.float64)[c]
    volume = area * dz.astype(np.float64)
    gain = (get(tend).ravel()[cell].astype(np.float64) / moist.astype(np.float64)) * zzc * float(CP_F32) * volume
    given = -(flux.astype(np.float64) * aov.astype(np.float64) * volume[:, None]).sum()
    assert given > 0
    np.testing.assert_allclose(gain.sum(), given, rtol=1e-5)
