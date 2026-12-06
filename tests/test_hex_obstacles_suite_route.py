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
    seam = run.split("obstacle_settings = getattr(arguments")[1].split("attach_obstacles(")[0]
    assert "vars(dycore)" in seam and "'qv' not in names" in seam


def test_an_explicit_qv_row_is_carried_to_the_heat():
    from woof.hex import obstacles
    assert "qv_index" in inspect.signature(obstacles.attach).parameters


# --------------------------------------------------------------------------- device

def test_the_suite_qv_row_reaches_the_moist_heat():
    pytest.importorskip("cupy")
    from woof.hex import obstacles
    from woof.verify.cases import hex_obstacles as case

    mesh, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    obstacles.attach(driver, heat_tests._heat_settings(), heat_tests._column(mesh, 7, 20.0), qv_index=0)
    heat_tests.moist_heat_check(mesh, driver)


def test_the_iau_stage_density_wrapper_carries_the_obstacles_only_over_the_shared_loop():
    from woof.hex.cuda_driver import CudaDryDycoreDriver
    from woof.hex.cuda_driver_rrfs import CudaRRFSDycoreDriver
    from woof.hex.mpasphys.runtime_v842 import with_stage_density
    wrapped = with_stage_density(CudaDryDycoreDriver)
    assert wrapped.obstacles_subcycle and wrapped.obstacles_heat_subcycle
    rrfs = with_stage_density(CudaRRFSDycoreDriver)
    assert not rrfs.obstacles_subcycle and not rrfs.obstacles_heat_subcycle
