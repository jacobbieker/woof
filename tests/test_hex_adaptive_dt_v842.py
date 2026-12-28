"""Adaptive time step on the MPAS v8.4.2 suite route (woof.hex.mpasphys.adaptive_v842): host-only checks.

The GPU evidence (pinned adaptive == fixed step bitwise, at the row's step and at another step) is in the PR; these
check the refusals, the deadlines, the welded slots and the per-step rebinding without a card.
"""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import adaptive_dt
from woof.hex.mpasphys import adaptive_v842 as av
from woof.hex.mpasphys.driver_v842 import Alarm
from woof.hex.mpasphys.framework_init_v842 import step_scalars


def _arguments(**values):
    base = dict(adaptive_timestep="on", dt="row", hosts=None, restart_from=None, checkpoint_hours=None)
    base.update(values)
    return SimpleNamespace(**base)


def _configs(**values):
    base = dict(config_radtlw_interval="00:30:00", config_radtsw_interval="00:30:00", config_conv_interval="none",
                config_pbl_interval="none", config_microp_scheme="mp_thompson", config_do_restart=False,
                config_IAU_option="off", config_time_integration_order=2)
    base.update(values)
    return base


def test_off_refuses_nothing():
    assert av.door_refusal(_arguments(adaptive_timestep="off"), None, library=False) is None
    assert not av.requested(_arguments(adaptive_timestep="off"))


def test_door_admits_the_v842_table_and_refuses_the_rest_by_name(monkeypatch):
    for key in [k for k in __import__("os").environ if k.startswith("WOOF_HEX_MOVING")]:
        monkeypatch.delenv(key)
    monkeypatch.delenv("WOOF_HEX_HOSTS", raising=False)
    config = SimpleNamespace(table_key="mpasphys_v842")
    assert av.door_refusal(_arguments(), config, library=False) is None
    assert "physics table" in av.door_refusal(_arguments(), SimpleNamespace(table_key="mpasphys_rrfs"),
                                              library=False)
    assert "native MPAS library" in av.door_refusal(_arguments(), config, library=True)
    assert "--restart-from" in av.door_refusal(_arguments(restart_from="x"), config, library=False)
    assert "--checkpoint-hours" in av.door_refusal(_arguments(checkpoint_hours="1"), config, library=False)
    assert "--hosts" in av.door_refusal(_arguments(hosts="a,b"), config, library=False)
    # the shared refusals (woof.hex.adaptive_dt.refusal) apply too
    assert "--dt" in av.door_refusal(_arguments(dt="12"), config, library=False)
    monkeypatch.setenv("WOOF_HEX_RADAR_MINUTES", "5")
    assert "WOOF_HEX_RADAR_MINUTES" in av.door_refusal(_arguments(), config, library=False)
    monkeypatch.delenv("WOOF_HEX_RADAR_MINUTES")
    monkeypatch.setenv("WOOF_HEX_MOVING_TRACK", "1")
    assert "moving region" in av.door_refusal(_arguments(), config, library=False)
    monkeypatch.setenv("WOOF_HEX_MESH_EPOCH", "sha256:0")   # a segment of a run that changes its mesh
    assert av.door_refusal(_arguments(), config, library=False) is None


def test_runtime_backstop_names_each_refusal():
    layout = SimpleNamespace(configs=_configs())
    ok = dict(layout=layout, config=None, library=None, moving=None, execution=None, attachments={"LES": None})
    assert av.runtime_refusal(**ok) is None
    assert "native MPAS library" in av.runtime_refusal(**{**ok, "library": "lib.so"})
    assert "moving region" in av.runtime_refusal(**{**ok, "moving": object()})
    assert "execution" in av.runtime_refusal(**{**ok, "execution": object()})
    # a convection interval rings on model time, so it is admitted
    assert av.runtime_refusal(
        **{**ok, "layout": SimpleNamespace(configs=_configs(config_conv_interval="00:10:00"))}) is None
    assert "config_IAU_option" in av.runtime_refusal(
        **{**ok, "layout": SimpleNamespace(configs=_configs(config_IAU_option="on"))})
    assert "config_do_restart" in av.runtime_refusal(
        **{**ok, "layout": SimpleNamespace(configs=_configs(config_do_restart=True))})
    assert "LES" in av.runtime_refusal(**{**ok, "attachments": {"LES": object()}})
    assert av.diagnostics_refusal(SimpleNamespace(accdiag=None, lightning=object())).endswith(
        "the lightning diagnostics hold the step read at setup")


def test_step_scalars_follow_physics_run_init():
    f = np.float32
    values = step_scalars(_configs(), f(18))
    assert values["dt_dyn"] == f(18) and values["n_microp"] == 1 and values["dt_microp"] == f(18)
    assert values["dt_radtlw"] == f(1800) and values["dt_cu"] == f(18) and values["dt_pbl"] == f(18)
    assert values["n_cu"] == 1
    # Thompson sub-steps past 135 s (manager.F: nint(dt/90))
    values = step_scalars(_configs(), f(180))
    assert values["n_microp"] == 2 and values["dt_microp"] == f(90)
    values = step_scalars(_configs(config_microp_scheme="mp_wsm6"), f(180))
    assert values["n_microp"] == 1 and values["dt_microp"] == f(180)


def _manager(dt, *, intervals):
    dt = Fraction(dt)
    alarms = {slot: Alarm(Fraction(period), Fraction(0)) for slot, period in intervals.items()}
    scheme_dt = {slot: Fraction(intervals[slot]) if slot in intervals else dt for slot in av._BASE_SLOTS}
    for slot in ("oml", "seaice", "gwdo", "ngw"):
        scheme_dt[slot] = scheme_dt["pbl"]
    return SimpleNamespace(dt=dt, alarms=alarms, scheme_dt=scheme_dt)


def test_welded_slots_are_the_slots_without_an_interval():
    manager = _manager(18, intervals={"radiation_lw": 1800, "radiation_sw": 1800})
    assert av.welded_slots(manager) == {"convection", "pbl", "oml", "seaice", "gwdo", "ngw"}
    manager = _manager(18, intervals={"radiation_lw": 1800, "radiation_sw": 1800, "pbl": 18})
    # an interval equal to the step is a period, not a weld: it stays on model time
    assert av.welded_slots(manager) == {"convection"}


def test_stream_periods_skip_what_has_no_fixed_interval():
    streams = [SimpleNamespace(output_interval="00:30:00", input_interval="none"),
               SimpleNamespace(output_interval="none", input_interval="03:00:00"),
               SimpleNamespace(output_interval="initial_only", input_interval="initial_only")]
    assert av.stream_periods(streams) == [Fraction(1800), Fraction(10800)]


class _Clock:
    def __init__(self, dt):
        self.dt = Fraction(dt)
        self.current = Fraction(0)

    def advance(self):
        self.current += self.dt


class _Native:
    abi = {"variables": {name: {"kind": "integer" if name.startswith("n_") else "real"}
                         for name in ("dt_dyn", "dt_microp", "n_microp", "dt_radtlw", "dt_radtsw", "dt_cu",
                                      "dt_pbl", "n_cu")}}

    def __init__(self, dt):
        self.clock_state = _Clock(dt)
        self.variables = {}

    def put_variable(self, name, value):
        self.variables[name] = value


class _Dycore:
    def __init__(self, dt):
        self.config = SimpleNamespace(config_dt=float(dt), config_number_of_sub_steps=2)
        self.readmitted = []
        self.cp = SimpleNamespace(asarray=np.asarray, zeros=np.zeros, float32=np.float32, max=np.max,
                                  abs=np.abs, maximum=np.maximum, stack=np.stack, asnumpy=np.asarray)
        self.atmosphere = SimpleNamespace(saved=SimpleNamespace(normal_velocity=np.full((3, 4), 5.0)))

    def readmit_adaptive_step(self, config):
        self.readmitted.append((config.config_dt, config.config_number_of_sub_steps))
        self.config = config


def _run(monkeypatch, *, start="18", lo="12", hi="36", hours=Fraction(1, 6), conv=None):
    monkeypatch.setattr(adaptive_dt.MeshCflProbe, "attach", lambda self, driver: None)
    import dataclasses

    @dataclasses.dataclass
    class Config:
        config_dt: float = 18.0
        config_number_of_sub_steps: int = 2

        def validate(self):
            return True

    row = Fraction(18)
    options = adaptive_dt.resolve_options(
        SimpleNamespace(adaptive_timestep="on", dt="row", adaptive_starting_dt=start, adaptive_min_dt=lo,
                        adaptive_max_dt=hi),
        row_dt=18.0, row_substeps=2, order=2, center_latitude=56.0)
    dycore = _Dycore(18)
    dycore.config = Config()
    native = _Native(18)
    intervals = {"radiation_lw": 600, "radiation_sw": 600, **({"convection": conv} if conv else {})}
    manager = _manager(18, intervals=intervals)
    session = SimpleNamespace(driver=SimpleNamespace(manager=manager))
    mesh = SimpleNamespace(dcEdge=np.full(4, 3000.0))
    vertical = SimpleNamespace(rdzu=np.full(3, 0.01), fzm=np.full(3, 0.5), fzp=np.full(3, 0.5))
    layout = SimpleNamespace(configs=_configs(**({"config_conv_interval": "00:%02d:00" % (conv // 60)}
                                                if conv else {})), dimensions={"nCells": 2, "nEdges": 4})
    streams = [SimpleNamespace(output_interval="00:05:00", input_interval="none")]
    run = av.SuiteAdaptiveRun(options, dycore=dycore, session=session, native=native, mesh=mesh,
                              vertical=vertical, layout=layout, streams=streams, end=hours * 3600)
    run.probe.vertical_max = np.zeros((), dtype=np.float32)
    return run, dycore, native, manager


def test_the_loop_rebinds_every_holder_of_the_step_and_lands_on_every_deadline(monkeypatch):
    run, dycore, native, manager = _run(monkeypatch)
    seen = []
    for step in run.steps():
        steps = run.bound(step)
        if step == 0:
            assert steps == 1
            continue
        plan = run.plan
        dt = Fraction(str(run.dt))
        assert dt == plan.dt
        assert dycore.config.config_dt == float(dt)
        assert native.clock_state.dt == dt and manager.dt == dt
        for slot in ("convection", "pbl", "oml", "seaice", "gwdo", "ngw"):
            assert manager.scheme_dt[slot] == dt
        assert manager.scheme_dt["radiation_lw"] == 600
        assert native.variables["dt_dyn"] == np.float32(float(dt))
        assert native.variables["dt_radtlw"] == np.float32(1800)  # configs: 00:30:00
        assert run.start_seconds(step) == float(plan.start)
        run.probe.observed = 1
        run.after_step(step)
        native.clock_state.advance()
        seen.append((step, steps, plan.end))
        assert run.seconds_at(step) == float(plan.end)
    ends = [end for _, _, end in seen]
    assert ends[-1] == 600 and seen[-1][1] == seen[-1][0]
    assert all(bound == step + 1 for step, bound, _ in seen[:-1])
    # every 5-minute frame (and the 10-minute radiation period) is landed on exactly
    assert {300, 600} <= set(ends)
    assert native.clock_state.current == 600
    receipt = run.receipt()
    assert receipt["route"].startswith("MPAS v8.4.2") and receipt["summary"]["steps"] == len(seen)


def test_pinned_clock_takes_the_pinned_step(monkeypatch):
    run, dycore, native, manager = _run(monkeypatch, start="12", lo="12", hi="12")
    steps = []
    for step in run.steps():
        if step:
            run.probe.observed = 1
            run.after_step(step)
            native.clock_state.advance()
            steps.append(step)
    assert len(steps) == 50
    assert {row["dt"] for row in run.clock.series} == {"12"}
    assert set(dycore.readmitted) == {(12.0, 2)}


def test_a_segment_between_mesh_changes_is_admitted_and_a_checkpoint_route_is_not():
    from types import SimpleNamespace

    from woof.hex.mpasphys.moving_v842 import MovingRoute

    class Checkpoint(MovingRoute):
        pass

    layout = SimpleNamespace(configs={"config_do_restart": True})
    ok = dict(layout=layout, config=None, library=None, execution=None, attachments={})
    route, other = MovingRoute.__new__(MovingRoute), Checkpoint.__new__(Checkpoint)
    assert av.runtime_refusal(moving=route, **ok) is None
    assert "checkpoint route" in av.runtime_refusal(moving=other, **ok)
    route.shock = True
    assert "checkpoint route" in av.runtime_refusal(moving=route, **ok)
    assert "config_do_restart" in av.runtime_refusal(moving=None, **ok)


def test_the_hooks_of_a_mesh_change_see_nominal_steps():
    from fractions import Fraction
    from types import SimpleNamespace

    run = av.SuiteAdaptiveRun.__new__(av.SuiteAdaptiveRun)
    run.row, run.exact_time = Fraction(90), {0: Fraction(0), 7: Fraction(810)}
    run.plan = SimpleNamespace(end=Fraction(1000))
    assert [run.hook_step(k) for k in (0, 7, 8)] == [0, 9, None]


def test_a_convection_interval_rings_on_model_time_with_n_cu_from_the_live_step(monkeypatch):
    run, dycore, native, manager = _run(monkeypatch, conv=240)
    assert manager.model_time_convection
    rings, n_cu = [], set()
    for step in run.steps():
        if step == 0:
            continue
        dt = Fraction(str(run.dt))
        # the interval is not welded to the step; n_cu is the interval over this step, rounded (manager.F)
        assert manager.scheme_dt["convection"] == 240
        assert native.variables["dt_cu"] == np.float32(240)
        assert native.variables["n_cu"] == max(int(np.floor(np.float32(240) / np.float32(float(dt))
                                                             + np.float32(0.5))), 1)
        n_cu.add(int(native.variables["n_cu"]))
        flags = manager.alarms["convection"]
        start = run.start_seconds(step)
        if flags.ringing(Fraction(start)):
            rings.append(start)
            flags.reset(Fraction(start))
        run.probe.observed = 1
        run.after_step(step)
        native.clock_state.advance()
    # the clock lands on every 240 s multiple, so the alarm rings on the step that starts at each
    assert rings == [0.0, 240.0, 480.0]
    assert len(n_cu) > 1 or run.clock.series  # the step varied, or the run is pinned


def test_convection_none_keeps_the_welded_slot(monkeypatch):
    run, dycore, native, manager = _run(monkeypatch)
    assert not manager.model_time_convection


def test_kain_fritsch_step_test_passes_on_an_alarm_call():
    from woof.hex.mpasphys.kain_fritsch_v842 import model_time_step

    for n_cu in range(1, 40):
        step = model_time_step(n_cu)
        ktau = 1 if step == 1 else step + 1    # kf_driver_flags_kernel
        assert ktau == 1 or ktau % n_cu == 0


def test_kain_fritsch_launch_hands_the_kernel_a_step_that_follows_the_alarm(monkeypatch):
    import sys
    from types import MappingProxyType

    from woof.hex.mpasphys import kain_fritsch_v842 as kf
    from woof.hex.mpasphys.driver_v842 import MODEL_TIME_CONVECTION

    seen = []
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(empty=lambda n, dtype: np.zeros(n, np.uint8),
                                                             uint8=np.uint8))
    monkeypatch.setattr(kf, "_device_buffer", lambda *args: None)
    monkeypatch.setattr(kf, "convection_from_MPAS", lambda *args: (np.zeros((len(kf.FIELDS), 1, 2)), np.zeros((len(kf.STATE), 2)), None, None))
    monkeypatch.setattr("woof.hex.mpasphys.convection_water.per_dry_air_packed", lambda *args: None)
    monkeypatch.setattr(kf, "convection_to_MPAS", lambda *args: None)
    monkeypatch.setattr(kf, "run_packed", lambda *args, **kwargs: None)
    monkeypatch.setattr(kf, "_function", lambda name: lambda grid, block, args: seen.append(int(args[2])))
    import woof.hex.mpasphys.driver_v842 as driver
    monkeypatch.setattr(driver, "slot_corrections", lambda *args: ())
    pools = {"kain_fritsch": {"params": 0, "flags": 0}, "prepared": 0, "mesh": 0, "diag_physics": 0,
             "tend_physics": 0, "len_disp": 0, "dt_dyn": 18.0, "n_cu": 7}
    for options, expect in (({}, 123), ({MODEL_TIME_CONVECTION: True}, 6)):
        call = SimpleNamespace(pools=pools, dt=240.0, itimestep=123, options=MappingProxyType(options))
        kf.launch(call)
        assert seen[-1] == expect
