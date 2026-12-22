"""--local-timestep on the MPAS suite route."""
from types import SimpleNamespace

import pytest

from woof.hex import cuda_driver_lts, forecast_door
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpasphys import acoustic_lts_v842 as route
from woof.hex.mpasphys.forecast_v842 import namelist_option

TEXT = "&nhyd_model\nconfig_dt=24.0\n/\n&physics\nconfig_physics_suite='convection_permitting'\n/\n"


def args(**kw):
    base = dict(acoustic_substeps=None, time_integration_order=None, monotonic=None, local_timestep=True, init="init.nc")
    base.update(kw)
    return SimpleNamespace(**base)


def schedule(text):
    return tuple(namelist_option(text, "nhyd_model", option) for option in route.SCHEDULE)


def test_the_flag_takes_the_schedule_its_rates_need():
    order, substeps, monotonic = schedule(forecast_door.bind_native_dynamics(args(), TEXT))
    assert (int(order), int(substeps)) == (3, 6)
    assert forecast_door._namelist_value(monotonic) is False
    assert forecast_door.bind_native_dynamics(args(local_timestep=False), TEXT) == TEXT


def test_a_named_schedule_is_kept():
    named = TEXT.replace("config_dt=24.0", "config_dt=24.0\nconfig_monotonic=.true.")
    order, substeps, monotonic = schedule(forecast_door.bind_native_dynamics(args(acoustic_substeps=12), named))
    assert (int(order), int(substeps)) == (3, 12)
    assert forecast_door._namelist_value(monotonic) is True


@pytest.mark.parametrize("given, word", [
    (dict(fullstep_local_timestep=True), "--fullstep-local-timestep"),
    (dict(adaptive_timestep="on"), "--adaptive-timestep"),
    (dict(samehost_devices="0,1"), "--samehost-devices"),
    (dict(hosts="a,b"), "--hosts"),
    (dict(nudging="n.toml"), "nudging"),
    (dict(local_timestep_classing="absent.npz"), "absent.npz"),
])
def test_what_it_cannot_run_with_is_named(given, word):
    assert word in route.door_refusal(args(**given), SimpleNamespace(), library=False)


def test_tables_libraries_moving_regions_and_the_fast_dycore_are_named(monkeypatch):
    config = SimpleNamespace()
    assert route.door_refusal(args(), config, library=False) is None
    assert route.door_refusal(args(local_timestep=False, hosts="a,b"), config, library=False) is None
    assert "hrrrv5" in route.door_refusal(args(), SimpleNamespace(table_key="hrrrv5"), library=False)
    assert "library" in route.door_refusal(args(), config, library=True)
    with monkeypatch.context() as fast:
        fast.setattr("woof.hex.turbo_controls.fwd_speed_enabled", lambda: True)
        assert "GPUWM_FWD_SPEED" in route.door_refusal(args(), config, library=False)
    monkeypatch.setenv("WOOF_HEX_MOVING_CONTROL", "/x")
    assert "moving region" in route.door_refusal(args(), config, library=False)


def test_bad_rates_are_refused():
    assert route.options(args(local_timestep_rates="1,3")).config_local_timestep_rates == (1, 3)
    with pytest.raises(ValueError, match="1,x"):
        route.options(args(local_timestep_rates="1,x"))
    with pytest.raises(ConfigurationRefusal):
        route.options(args(local_timestep_rates="2,4"))


def test_the_options_reach_a_driver_whose_configuration_has_no_block():
    driver = SimpleNamespace(config=SimpleNamespace(config_monotonic=True), v841_context=object())
    assert cuda_driver_lts.attach_local_timestep(driver, grid_path="grid.nc") is None
    with pytest.raises(ConfigurationRefusal, match="limiter"):
        cuda_driver_lts.attach_local_timestep(driver, grid_path="grid.nc", options=route.options(args()))


def test_a_rank_execution_is_refused():
    with pytest.raises(ValueError, match="rank"):
        route.attach(args(), SimpleNamespace(), execution=object())
