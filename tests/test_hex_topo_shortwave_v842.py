"""WRF's slope_rad / topo_shading on the hex MPAS v8.4.2 suite route (woof.hex.mpasphys.topo_shortwave_v842).

* ``--physics slope_rad=1`` (``topo_shading``, ``shadlen``) lays the options on the route's config; off, the
  default, the config and its receipt are unchanged; a run with them on names them in its receipt as WRF options;
* the driver holds the radiation call's sun and diffuse fraction after the radiation slots, on shortwave steps
  only, and scales the surface shortwave around the land surface and sea ice (and the lake service), every step;
* the ocean mixed layer reads the slope flux too, as WRF's ocean driver runs inside its slope bracket;
* a checkpoint carries the held radiation call, and a resume that adds, drops or changes the slope options is
  refused by name;
* the glue on the device (tests/test_hex_topo_shortwave_v842_gpu.py).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from woof.hex.mpasphys import topo_shortwave_v842 as topo
from woof.hex.mpasphys.driver_v842 import PhysicsDriver, PhysicsManager, SlotRegistry, resolve_namelist


def deck(suite="mesoscale_reference", **options):
    values = {"config_physics_suite": suite, **options}
    return "&physics\n" + "\n".join(f"{k} = {v!r}" for k, v in values.items()) + "\n/"


def test_off_by_default_and_the_receipt_is_unchanged():
    config = resolve_namelist(deck())
    assert config.topo_shortwave is None and not topo.enabled(config)
    assert topo.configure(config, {}) is config
    assert topo.configure(config, {"slope_rad": "0"}) is config
    assert "topo_shortwave" not in config.receipt()


def test_slope_rad_lays_on_and_the_receipt_names_a_wrf_option():
    config = resolve_namelist(deck())
    on = topo.configure(config, {"slope_rad": "1", "topo_shading": "1", "shadlen": "30000"})
    assert dict(on.topo_shortwave) == {"slope_rad": 1, "topo_shading": 1, "shadlen": 30000.0}
    row = on.receipt()["topo_shortwave"]
    assert row["slope_rad"] == 1 and "WRF" in row["origin"] and "MPAS v8.4.2 has no" in row["origin"]
    plain = topo.configure(config, {"slope_rad": "1"})
    assert dict(plain.topo_shortwave) == {"slope_rad": 1, "topo_shading": 0, "shadlen": topo.SHADLEN_DEFAULT}


@pytest.mark.parametrize("explicit,match", [
    ({"topo_shading": "1"}, "only with slope_rad=1"),
    ({"slope_rad": "0", "shadlen": "1000"}, "only with slope_rad=1"),
    ({"slope_rad": "1", "shadlen": "1000"}, "never read"),
    ({"slope_rad": "2"}, "0 \\(off\\) or 1"),
    ({"slope_rad": "1", "topo_shading": "1", "shadlen": "-5"}, "positive distance"),
    ({"slope_rad": "1", "topo_shading": "1", "shadlen": "far"}, "distance in metres"),
    ({"slope_rad": "1", "slope_bogus": "1"}, "unknown slope/shading"),
])
def test_options_that_would_be_accepted_and_never_read_are_refused(explicit, match):
    with pytest.raises(ValueError, match=match):
        topo.configure(resolve_namelist(deck()), explicit)


@pytest.mark.parametrize("options,match", [
    ({"config_radt_sw_scheme": "off"}, "RRTMG shortwave"),
    ({"config_radt_lw_scheme": "off"}, "longwave scheme on"),
    ({"config_lsm_scheme": "off"}, "no land"),
])
def test_wrfs_own_conditions_are_refused_by_name(options, match):
    with pytest.raises(ValueError, match=match):
        topo.configure(resolve_namelist(deck(**options)), {"slope_rad": "1"})


def test_the_physics_flag_reaches_the_route_config():
    from woof.hex.mpasphys.forecast_v842 import _native_route
    arguments = SimpleNamespace(physics=["slope_rad=1", "topo_shading=1"],
                                physics_suite="mesoscale_reference", physics_namelist=None, physics_mode=None,
                                physics_correct_skip=None, physics_backend=None, physics_default_backend=None,
                                physics_profile=None, physics_pin_set=None, init=None)
    config, _ = _native_route(arguments)
    assert dict(config.topo_shortwave) == {"slope_rad": 1, "topo_shading": 1, "shadlen": 25000.0}
    arguments.physics = ["topo_shading=1"]
    with pytest.raises(ValueError, match="only with slope_rad=1"):
        _native_route(arguments)


def test_runs_that_carry_no_slope_state_are_refused_by_name():
    config = topo.configure(resolve_namelist(deck()), {"slope_rad": "1"})
    layout = SimpleNamespace(configs={})
    arguments = SimpleNamespace()
    assert topo.refusal(arguments, config, layout, moving=None, execution=None) is None
    assert topo.refusal(arguments, resolve_namelist(deck()), layout, moving=SimpleNamespace(),
                        execution=None) is None
    assert "native-file restart" in topo.refusal(arguments, config, SimpleNamespace(
        configs={"config_do_restart": True}), moving=None, execution=None)
    # a carrier resume marks its layout as a restart (MovingRoute.mark_restart) and carries the held call
    assert topo.refusal(arguments, config, SimpleNamespace(configs={"config_do_restart": True}),
                        moving=SimpleNamespace(carrier={}, fixed_mesh=True, cli_restart=True),
                        execution=SimpleNamespace(single_card=True)) is None
    # a checkpoint, restart or DA analysis on the run's own mesh carries the held call; a move does not
    assert topo.refusal(arguments, config, layout, moving=SimpleNamespace(
        checkpoint_seconds=(3600.0,), fixed_mesh=True), execution=None) is None
    assert topo.refusal(arguments, config, layout, moving=SimpleNamespace(
        cli_restart=True, fixed_mesh=True), execution=SimpleNamespace(single_card=True)) is None
    moved = topo.refusal(arguments, config, layout, moving=SimpleNamespace(
        checkpoint_seconds=(3600.0,), fixed_mesh=False), execution=None)
    assert "moving region" in moved and "onto another mesh" in moved
    assert "rank" in topo.refusal(arguments, config, layout, moving=None, execution=SimpleNamespace())
    assert topo.refusal(arguments, config, layout, moving=None,
                        execution=SimpleNamespace(single_card=True)) is None


def _driver(config):
    class Hooks:
        def __init__(self):
            self.operations = []

        def invoke(self, operation, call):
            self.operations.append(operation)

        def restart_state(self):
            return {}

        def restore_restart_state(self, payload):
            pass
    hooks = Hooks()
    registry = SlotRegistry()
    for slot in config.selectors:
        if config.active(slot):
            registry.register(slot, config.selectors[slot], config.backends[slot],
                              lambda call, h=hooks: h.operations.append(call.slot))
    driver = PhysicsDriver(config, PhysicsManager(config, 360), registry, hooks)
    driver.initialize(None)
    hooks.operations.clear()
    return driver, hooks


def test_the_driver_holds_the_radiation_call_and_scales_around_the_surface_schemes():
    config = topo.configure(resolve_namelist(deck()), {"slope_rad": "1"})
    driver, hooks = _driver(config)
    for step, time in ((1, 0), (2, 360)):
        hooks.operations.clear()
        driver.begin_step(itimestep=step, time_seconds=time, pools=None)
        ops = hooks.operations
        assert ("radiation_sw" in ops) == (step == 1)
        assert ops.count("topo_sw_radiation") == (1 if step == 1 else 0)
        if step == 1:
            at = ops.index("topo_sw_radiation")
            assert ops[at - 1] == "deallocate_radiation_lw" and ops[at + 1] == "allocate_sfclayer"
        assert ops.count("topo_sw_adjust") == ops.count("topo_sw_restore") == 1
        adjust, restore = ops.index("topo_sw_adjust"), ops.index("topo_sw_restore")
        assert adjust < ops.index("land_surface") < restore
        assert ops[adjust + 1] == "allocate_lsm"
        assert ops[restore - 1] in ("deallocate_seaice", "deallocate_lsm")
        assert ops[restore + 1] == "atmphys_sfc_diagnostics"
        for rk in (1, 2, 3):
            driver.physics_get_tend(rk_step=rk, dynamics_substep=1, pools=None)
        driver.finish_step(pools=None)
    off, hooks_off = _driver(resolve_namelist(deck()))
    off.begin_step(itimestep=1, time_seconds=0, pools=None)
    assert not any(op.startswith("topo_sw") for op in hooks_off.operations)


def test_the_slope_flux_sits_inside_couple_farms():
    coupled = ("\n&hex_mpasphys\nconfig_farms_sw_backend = 'hex-cuda'\n"
               "config_couple_farms_backend = 'hex-cuda'\n/\n")
    config = topo.configure(resolve_namelist(deck() + coupled), {"slope_rad": "1"})
    driver, hooks = _driver(config)
    driver.begin_step(itimestep=1, time_seconds=0, pools=None)
    ops = hooks.operations
    assert ops.index("topo_sw_radiation") < ops.index("farms_sw")
    land = ops.index("land_surface")
    assert (ops.index("farms_couple") < ops.index("topo_sw_adjust") < land
            < ops.index("topo_sw_restore") < ops.index("farms_uncouple"))


def test_the_ocean_mixed_layer_reads_the_slope_flux_inside_its_own_bracket():
    # WRF 4.8.1 module_surface_driver.F: TOPO_RAD_ADJ_DRVR (:1987) ... ocean_driver (:4486-4506) ... restore
    # (:4575); MPAS calls the OML before the land surface, so it gets a bracket of its own.
    text = deck()[:-1] + "config_oml1d = .true.\n/"
    config = topo.configure(resolve_namelist(text), {"slope_rad": "1"})
    assert config.active("oml")
    driver, hooks = _driver(config)
    driver.begin_step(itimestep=1, time_seconds=0, pools=None)
    ops = hooks.operations
    oml = ops.index("oml")
    assert ops[oml - 1] == "topo_sw_adjust" and ops[oml + 1] == "topo_sw_restore"
    assert oml < ops.index("land_surface")
    assert ops.count("topo_sw_adjust") == ops.count("topo_sw_restore") == 2
    off, hooks_off = _driver(resolve_namelist(text))
    off.begin_step(itimestep=1, time_seconds=0, pools=None)
    ops = hooks_off.operations
    assert "oml" in ops and not any(op.startswith("topo_sw") for op in ops)


def _receipt(**explicit):
    config = resolve_namelist(deck())
    return topo.configure(config, explicit).receipt() if explicit else config.receipt()


@pytest.mark.parametrize("carried,ours,named", [
    ({"slope_rad": "1"}, {}, "the checkpoint ran slope_rad=1 and this resume asks without slope_rad"),
    ({}, {"slope_rad": "1"}, "the checkpoint ran without slope_rad and this resume asks slope_rad=1"),
    ({"slope_rad": "1"}, {"slope_rad": "1", "topo_shading": "1"}, "asks slope_rad=1, topo_shading=1"),
    ({"slope_rad": "1", "topo_shading": "1"}, {"slope_rad": "1", "topo_shading": "1", "shadlen": "40000"},
     "shadlen=40000"),
])
def test_a_resume_that_changes_the_slope_options_is_refused_by_name(carried, ours, named):
    import json
    checkpoint = json.loads(json.dumps(_receipt(**carried)))
    refused = topo.resume_refusal(checkpoint, json.loads(json.dumps(_receipt(**ours))))
    assert refused is not None and named in refused and "--physics slope_rad" in refused
    assert topo.resume_refusal(checkpoint, checkpoint) is None


def test_a_carrier_and_a_run_that_disagree_on_slope_rad_are_refused_by_name():
    session = SimpleNamespace(topo_shortwave=None)
    assert topo.restore_carried(session, {}) is None
    carried = {"topo_shortwave": {"settings": {"slope_rad": 1, "topo_shading": 0, "shadlen": 25000.0},
                                  "held": None}}
    with pytest.raises(ValueError, match="the checkpoint ran slope_rad=1; this run does not"):
        topo.restore_carried(session, carried)
    config = topo.configure(resolve_namelist(deck()), {"slope_rad": "1", "topo_shading": "1"})
    session = SimpleNamespace(config=config, device_pools=None)
    session.topo_shortwave = topo.TopoShortwaveService(session)
    with pytest.raises(ValueError, match="sealed without slope_rad"):
        topo.restore_carried(session, {})
    with pytest.raises(ValueError, match="topo_shading=1"):
        topo.restore_carried(session, carried)
    carried["topo_shortwave"]["settings"]["topo_shading"] = 1
    assert topo.restore_carried(session, carried) == {"restored": False,
                                                       "reason": "sealed before the first shortwave call"}
    assert session.topo_shortwave.held is None
