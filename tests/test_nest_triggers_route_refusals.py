"""[hex_nests] on runs whose loop never arms the look: refused by name, not silently dropped (gap H22, H23, H25).

CPU only: the refusals are read at the door, in the drivers' entry points and in the moving case reader, before any
card or member preparation."""

from __future__ import annotations

import json
from argparse import Namespace

import pytest

from woof.hex import nest_triggers
from woof.hex.forecast_door import nest_trigger_route_refusal
from woof.hex.nest_triggers import MOVING_SPEC_NAME, NEST_TRIGGERS_ENV, NestTriggerRefusal


def _arguments(**overrides):
    values = dict(nest_triggers="t.toml", samehost_devices=None, hosts=None, fullstep_local_timestep=False,
                  fullstep_lts_mode=None, fullstep_lts_max_rate=None)
    values.update(overrides)
    return Namespace(**values)


def test_names_nest_triggers_reads_both_spellings():
    assert nest_triggers.names_nest_triggers(["--physics-suite", "x", "--nest-triggers", "t.toml"])
    assert nest_triggers.names_nest_triggers(["--nest-triggers=t.toml"])
    assert not nest_triggers.names_nest_triggers(["--nest-trigger-x", "--uh-layers", "on"])
    assert not nest_triggers.names_nest_triggers(None)


def test_door_passes_what_arms_and_unarmed_runs():
    environ = {}
    # Unarmed: never refused, whatever the run is.
    assert nest_trigger_route_refusal(_arguments(nest_triggers=None, samehost_devices="0,1",
                                                 fullstep_local_timestep=True, fullstep_lts_mode="active"),
                                      native=False, environ=environ) is None
    # The one-card fixed step (ArWen), the shadow observer, and max-rate 1 (the fixed-step loop) all arm.
    assert nest_trigger_route_refusal(_arguments(), native=False, environ=environ) is None
    assert nest_trigger_route_refusal(_arguments(fullstep_local_timestep=True), native=False,
                                      environ=environ) is None
    assert nest_trigger_route_refusal(_arguments(fullstep_local_timestep=True, fullstep_lts_mode="active",
                                                 fullstep_lts_max_rate=1), native=False, environ=environ) is None
    # The MPAS route names its own refusals (lts_v842.admission_refusal, nest_look_v842 multi-card).
    assert nest_trigger_route_refusal(_arguments(samehost_devices="0,1", fullstep_local_timestep=True,
                                                 fullstep_lts_mode="active"), native=True, environ=environ) is None


def test_door_refuses_arwen_active_lts_h22():
    message = nest_trigger_route_refusal(_arguments(fullstep_local_timestep=True, fullstep_lts_mode="active"),
                                         native=False, environ={})
    assert message and "active full-step local time stepping" in message and "hex_nests" in message
    # Before the request: the door's LTS choice may still pick the fixed step, which arms the look.
    assert nest_trigger_route_refusal(_arguments(fullstep_local_timestep=True, fullstep_lts_mode="active"),
                                      native=False, environ={}, check_lts=False) is None
    # The resolved request decides: a choice that turned LTS off passes, active LTS is refused.
    chosen_fixed = Namespace(fullstep_local_timestep=False, fullstep_lts_mode=None, fullstep_lts_max_rate=None)
    assert nest_trigger_route_refusal(_arguments(fullstep_local_timestep=True, fullstep_lts_mode="active"),
                                      native=False, request=chosen_fixed, environ={}) is None
    request = Namespace(fullstep_local_timestep=True, fullstep_lts_mode="active", fullstep_lts_max_rate=8)
    assert "active full-step" in nest_trigger_route_refusal(_arguments(), native=False, request=request,
                                                            environ={})


def test_door_refuses_arwen_several_cards_h23():
    for arguments, samehost_options, where in (
            (_arguments(samehost_devices="0,1"), None, "--samehost-devices"),
            (_arguments(samehost_devices="0"), None, "--samehost-devices"),
            (_arguments(hosts="a:2,b:2"), None, "--hosts"),
            (_arguments(), {"devices": (0, 1)}, "--samehost-devices")):   # the door's own partition choice
        message = nest_trigger_route_refusal(arguments, native=False, samehost_options=samehost_options,
                                             environ={})
        assert message and where in message and "one card" in message, (arguments, message)
    assert "--hosts" in nest_trigger_route_refusal(_arguments(), native=False, environ={"WOOF_HEX_HOSTS": "a:1"})


@pytest.mark.parametrize("native", (True, False))
def test_door_refuses_a_moving_segment_on_both_routes(native):
    from woof.hex.fullstep_lts_admission import MOVING_LAUNCH_VARIABLES

    environ = {next(iter(MOVING_LAUNCH_VARIABLES)): "1"}
    message = nest_trigger_route_refusal(_arguments(), native=native, environ=environ)
    assert message == nest_triggers.MOVING_REFUSAL


def test_moving_refusal_names_the_spec_and_where_conditional_nests_run():
    message = nest_triggers.moving_refusal(["--nest-triggers", "t.toml"])
    assert MOVING_SPEC_NAME in message
    for words in ("whole globes", "zoom globes", "limited-area regions"):
        assert words in message
    assert nest_triggers.moving_refusal(["--physics-suite", "mesoscale_reference"]) is None


def _case(tmp_path, physics_args):
    case = {"start_time": "2026-01-01_00:00:00", "dt_seconds": 60, "n_levels": 55, "vertical_spec": "v.json",
            "storm": {"initial_center_deg": [20.0, -60.0]}, "physics_args": physics_args,
            "mesh": {"background_km": 60, "fine_km": 15, "fine_radius_km": 300, "fine_transition_km": 200,
                     "rings": 4}}
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    return path


def test_moving_case_reader_refuses_nest_triggers_h25(tmp_path):
    from woof.hex.moving_case import MovingCaseError, load_case

    assert load_case(_case(tmp_path, []))["_requested_physics_args"] == []
    with pytest.raises(MovingCaseError, match=MOVING_SPEC_NAME):
        load_case(_case(tmp_path, ["--nest-triggers", "t.toml"]))


def test_moving_controller_refuses_a_forecast_arg_naming_nest_triggers_before_members(tmp_path, monkeypatch):
    from woof.hex import moving_run

    a = Namespace(case=str(_case(tmp_path, [])), casedir=str(tmp_path), out=str(tmp_path / "out"), members=None,
                  forecast_arg=["--nest-triggers", "t.toml"])
    with pytest.raises(SystemExit, match=MOVING_SPEC_NAME):
        moving_run.Controller(a)
    assert not (tmp_path / "out").exists()


def test_samehost_executor_refuses_instead_of_dropping_the_look_h23(monkeypatch):
    """THE BREAKAGE (confirmed on bee856a9f by this test without the guard): the installed same-host execute_forecast
    handed a --nest-triggers run to execute_samehost, whose rank loops never arm the look."""
    from types import SimpleNamespace

    from woof.hex import arwen_lightning, solar_sites, wrf_hydro_hex
    from woof.hex.drivers import samehost_forecast_v841 as samehost

    reached = []
    monkeypatch.setattr(samehost, "execute_samehost", lambda forecast, **k: reached.append(k) or {})
    monkeypatch.setattr(wrf_hydro_hex, "refuse_unwired", lambda *a, **k: None)
    monkeypatch.setattr(solar_sites, "refuse_unwired", lambda *a, **k: None)
    monkeypatch.setattr(arwen_lightning, "refuse_unwired", lambda *a, **k: None)
    forecast = SimpleNamespace(execute_forecast=None)
    monkeypatch.delenv(NEST_TRIGGERS_ENV, raising=False)
    with samehost.installed(forecast, devices=(0, 1), layouts_path=None, part_path=None):
        forecast.execute_forecast(host={})
        assert len(reached) == 1
        monkeypatch.setenv(NEST_TRIGGERS_ENV, "/t.toml")
        with pytest.raises(NestTriggerRefusal, match="one card"):
            forecast.execute_forecast(host={})
        monkeypatch.delenv(NEST_TRIGGERS_ENV)
        with pytest.raises(NestTriggerRefusal, match="one card"):
            forecast.execute_forecast(host={"nest_triggers": "/t.toml"})
    assert len(reached) == 1


def test_driver_refuses_nest_triggers_before_the_class_executor_h22(monkeypatch):
    from woof.hex import wrf_hydro_hex
    from woof.hex.drivers import fullstep_lts_forecast_v841 as fullstep
    from woof.hex.drivers import run_cuda_v841_forecast as drv

    delegated = []
    monkeypatch.setattr(drv, "join_prepared_fingerprint", lambda host: None)
    monkeypatch.setattr(wrf_hydro_hex, "refuse_unwired", lambda *a, **k: None)
    monkeypatch.setattr(fullstep, "execute_fullstep_lts", lambda *a, **k: delegated.append(k) or {})
    monkeypatch.delenv(NEST_TRIGGERS_ENV, raising=False)
    kwargs = dict(schedule={}, cache_root=None, output_root=None, arwen_checkout=None, source_receipt={},
                  authority_receipt={}, fingerprint_every=0,
                  fullstep_lts_options={"fullstep_lts_mode": "active", "fullstep_lts_max_rate": 8})
    drv.execute_forecast(host={}, **kwargs)
    assert len(delegated) == 1
    with pytest.raises(NestTriggerRefusal, match="active full-step"):
        drv.execute_forecast(host={"nest_triggers": "/t.toml"}, **kwargs)
    monkeypatch.setenv(NEST_TRIGGERS_ENV, "/t.toml")
    with pytest.raises(NestTriggerRefusal, match="active full-step"):
        drv.execute_forecast(host={}, **kwargs)
    assert len(delegated) == 1
