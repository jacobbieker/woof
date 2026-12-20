"""[hex_nests] carried across moving segments (A2): one trigger state, the run clock, the area re-cut per member.

The moving controller hands every segment one root under the run; each segment arms there on its member mesh
(own dt, own cells) with the run-clock offset, and resumes the state the last segment left.  ``--nest-triggers``
stays refused at the door, the case and the controller (``hexNestsMoving``) until A3.  Host (NumPy) by default;
the device leg runs on CUDA or the Metal facade."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from argparse import Namespace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import nest_triggers as nt
from woof.hex.nest_triggers import CARRIED_ROOT_ENV, MOVING_REFUSAL, NEST_TRIGGERS_ENV, NestTriggerRefusal

START = "2025-05-19_12:00:00"
HOURS = 6.0
TOP = 5

TABLE_TOML = """[hex_nests]
max_firings = 2
sustain_looks = 2
cooldown_s = 3600
cadence_s = 900
area = { box = { south = 31, north = 39, west = -103, east = -93 } }
nest = { dx_km = 3, size_km = 20, hours = 1 }

[[hex_nests.when]]
all = [ { field = "storm_object", op = ">=", value = 45, object_km2 = 500 } ]

[[hex_nests.when]]
all = [ { field = "wmax", op = ">=", value = 12.0, cover_km2 = 200 } ]
"""

#: Two members: different spacing and origin (different cell sets) and different dt.
MEMBERS = {"a": dict(step=0.1, lat0=30.0, lon0=-104.0, dt=60.0),
           "b": dict(step=0.08, lat0=30.03, lon0=-104.05, dt=30.0)}
#: (member, run-clock offset s, local base steps that look): seg A looks at 900/1800/2700 s, seg B at 3600..6300 s.
SEGMENTS = (("a", 0.0, (15, 30, 45)), ("b", 2700.0, (30, 60, 90, 120)))


def mesh(step, lat0, lon0, **_):
    lat = np.arange(lat0, lat0 + 10.0, step)
    lon = np.arange(lon0, lon0 + 12.0, step)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    ny, nx = la.shape
    idx = np.arange(la.size).reshape(ny, nx)
    coc = -np.ones((la.size, 6), int)
    for k, (dy, dx) in enumerate([(0, 1), (0, -1), (1, 0), (-1, 0)]):
        coc[:, k] = np.roll(idx, (-dy, -dx), axis=(0, 1)).ravel()
    area = np.full(la.size, (step * 111.0e3) ** 2) * np.cos(np.radians(la.ravel()))
    return SimpleNamespace(latCell=np.radians(la.ravel()), lonCell=np.radians(lo.ravel()), areaCell=area,
                           cellsOnCell=coc, nEdgesOnCell=np.full(la.size, 4), n_cells=int(la.size))


def fields(m):
    """A storm that holds block 0 on every look, wherever the member's cells lie (and a w core for block 1)."""
    la, lo = np.degrees(m.latCell), np.degrees(m.lonCell)
    rng = np.random.default_rng(20261220)
    refl = rng.uniform(-30.0, 20.0, (4, la.size)).astype(np.float32)
    refl[2, (np.abs(la - 35.5) < 0.3) & (np.abs(lo + 97.5) < 0.3)] = 52.5
    w = rng.uniform(-2.0, 4.0, (5, la.size)).astype(np.float32)
    w[3, (np.abs(la - 37.0) < 0.2) & (np.abs(lo + 100.0) < 0.2)] = 15.0
    return refl, w


def classes(n, n_classes=3):
    rng = np.random.default_rng(7)
    owner = rng.integers(0, n_classes, n)
    return [(rng.permutation(np.nonzero(owner == i)[0]).astype(np.int64), int((owner == i).sum()))
            for i in range(n_classes)]


@pytest.fixture
def host_card(monkeypatch):
    """NumPy as the card for arm_loop (its ledger reads the device), and a nest budget that always fits."""
    from woof.hex import card_ledger, nest_budget

    monkeypatch.setattr(np, "cuda", SimpleNamespace(runtime=SimpleNamespace(
        getDevice=lambda: 0, memGetInfo=lambda: (1 << 40, 1 << 40))), raising=False)
    monkeypatch.setattr(card_ledger, "CardLedger", lambda **k: None)
    monkeypatch.setattr(nest_budget, "card_fit_hook", lambda run_dir, ledger, **k: lambda f: (True, "fits"))
    return np


def _arm(route, cp, table, *, m, dt, offset, root, out, parts):
    """Arm one segment on the named route's arming, with the carried root and the run clock."""
    segment_hours = HOURS - offset / 3600.0
    steps = int(round(segment_hours * 3600.0 / dt))
    if route == "arwen":
        from woof.hex.drivers.fullstep_lts_forecast_v841 import _arm_class_look

        return _arm_class_look(str(table), host={"prepared": SimpleNamespace(mesh=m), "scalar_names": ["qv"]},
                               schedule={"steps": steps, "start_time": START, "forecast_hours": segment_hours},
                               output_root=out, start_step=0, base_dt=dt, top=TOP,
                               stacks=[{"backend": SimpleNamespace(computes_reflectivity=lambda: True)}] * len(parts),
                               layouts=[SimpleNamespace(cell_l2g=l2g, n_owned_cells=o) for l2g, o in parts],
                               class_meshes=[None] * len(parts), n_global_cells=m.n_cells, cp=cp,
                               carried_root=root, clock_offset=offset)
    from woof.hex.mpasphys.nest_look_v842 import arm_lts, lts_run_clock

    arguments = SimpleNamespace(nest_triggers=str(table))
    seg_start = (datetime.strptime(START, "%Y-%m-%d_%H:%M:%S") + timedelta(seconds=offset)).strftime(
        "%Y-%m-%d_%H:%M:%S")
    moving = SimpleNamespace(offset_seconds=offset, origin_time=START)
    import os

    os.environ[CARRIED_ROOT_ENV] = str(root)
    try:
        clock = lts_run_clock(arguments, moving, start=seg_start, steps=steps, base_dt=dt)
    finally:
        os.environ.pop(CARRIED_ROOT_ENV)
    config = SimpleNamespace(selectors={"microphysics": "mp_thompson"}, backends={"microphysics": "hex-cuda"})
    look = arm_lts(arguments, config, mesh=m, owned_cells=m.n_cells, start=seg_start, steps=steps, base_dt=dt,
                   top=TOP, out=out, cp=cp, classes=len(parts), clock=clock)
    for index, (l2g, owned) in enumerate(parts):
        look.add_class(index, cell_l2g=l2g, n_owned=owned, mesh=None, qv_index=None)
    return look


def run_moving(route, cp, tmp_path):
    """Both segments through LtsLook; returns (raw records per look, the carried root)."""
    table = tmp_path / "table.toml"
    table.write_text(TABLE_TOML)
    root = tmp_path / "run" / "nest-triggers"
    root.mkdir(parents=True)
    records = []
    for index, (name, offset, steps) in enumerate(SEGMENTS):
        spec = MEMBERS[name]
        m = mesh(**spec)
        out = tmp_path / "run" / f"segment-{index:03d}" / "fc"
        out.mkdir(parents=True)
        parts = classes(m.n_cells)
        look = _arm(route, cp, table, m=m, dt=spec["dt"], offset=offset, root=root, out=out, parts=parts)
        consider = look.trigger.state.consider
        look.trigger.state.consider = lambda record, **k: (records.append(np.array(record)), consider(record, **k))[1]
        refl, w = fields(m)
        refls, drivers = {}, {}
        for i, (l2g, _owned) in enumerate(parts):
            refls[i] = cp.asarray(refl[:, l2g])
            drivers[i] = SimpleNamespace(atmosphere=SimpleNamespace(saved=SimpleNamespace(
                vertical_velocity=cp.asarray(w[:, l2g]))))
        last = int(round((HOURS * 3600.0 - offset) / spec["dt"]))
        for step in range(TOP, last + 1, TOP):
            if look.due(step):
                assert step in steps, (name, step)
                look.look(step, refl=refls, drivers=drivers)
                look.poll()
                # Carried: the look's state is on disk before the segment could seal its carrier.
                state = json.loads((root / nt.STATE_NAME).read_text())
                assert state["step"] == look.trigger.offset_steps + step
            if step >= max(steps):
                break
        receipt = look.finish(out)
        assert receipt["carried"] == {"root": str(root), "clock_offset_s": offset,
                                      "offset_steps": int(round(offset / spec["dt"])), "dt_s": spec["dt"]}
        assert json.loads((out / "nest-trigger-receipt.json").read_text())["carried"]["root"] == str(root)
    return records, root


def _rows(root):
    return [json.loads(line) for line in (root / nt.LOOKS_NAME).read_text().splitlines()]


def check_carried(root):
    rows = _rows(root)
    armed = [r for r in rows if r.get("armed")]
    looks = [r for r in rows if not r.get("armed")]
    # The area re-cut on each member's mesh, one armed row per segment.
    assert [r["dt_s"] for r in armed] == [60.0, 30.0]
    assert [r["clock_offset_s"] for r in armed] == [0.0, 2700.0]
    assert armed[0]["area_cells"] != armed[1]["area_cells"]
    assert armed[0]["area_km2"] != armed[1]["area_km2"]
    # Looks on the run clock across the move: model seconds, valid time and the run-clock step.
    assert [r["model_seconds"] for r in looks] == [900.0, 1800.0, 2700.0, 3600.0, 4500.0, 5400.0, 6300.0]
    assert looks[3]["valid"] == "2025-05-19T13:00:00Z" and looks[3]["step"] == 120
    assert [r["step"] for r in looks[:3]] == [15, 30, 45]
    # Sustain, firings used and cooldown carried from segment a into segment b.
    sustain = [r["blocks"][0]["sustain"] for r in looks]
    assert sustain == [1, 2, 1, 2, 3, 4, 1], sustain      # 2 at 3600 s: segment a's 1 carried
    decisions = [r["decision"] for r in looks]
    assert decisions[1].startswith("fired nest 0")
    assert "cooldown" in decisions[3] and "cooldown" in decisions[4]
    assert decisions[5].startswith("fired nest 1") and "max_firings 2 used" in decisions[6]
    firings = nt.read_firings(root)
    assert [f["index"] for f in firings] == [0, 1]
    assert [f["look_model_seconds"] for f in firings] == [1800.0, 5400.0]
    assert firings[1]["look_valid"] == "2025-05-19T13:30:00Z"
    state = json.loads((root / nt.STATE_NAME).read_text())
    assert state["step"] == 210 and len(state["state"]["firings"]) == 2
    assert state["state"]["parent_seconds"] == HOURS * 3600.0


# --------------------------------------------------------------------------- (a) the controller's environment

def _controller(tmp_path, physics_args, forecast_arg=()):
    case = {"start_time": START, "physics_args": list(physics_args), "_requested_physics_args": list(physics_args),
            "mesh": {"fine_km": 15}}
    return SimpleNamespace(case=case, a=SimpleNamespace(seal_every_hours=12.0, device=None, out=str(tmp_path / "run"),
                                                        forecast_arg=list(forecast_arg)))


def test_segment_env_sets_the_root_only_for_a_triggered_case_and_never_from_the_caller(tmp_path, monkeypatch):
    from woof.hex.moving_control import RESIDENT_SEGMENT_VARIABLES
    from woof.hex.moving_run import CARRIED_STATE_VARIABLES, Controller

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv(CARRIED_ROOT_ENV, "/somewhere/else")
    member = dict(mesh_rows=str(tmp_path / "rows.json"))
    plain = Controller.segment_env(_controller(tmp_path, []), member, tmp_path / "c", tmp_path / "b.pkl",
                                   None, None, None)
    assert CARRIED_ROOT_ENV not in plain
    assert CARRIED_ROOT_ENV in CARRIED_STATE_VARIABLES and CARRIED_ROOT_ENV in RESIDENT_SEGMENT_VARIABLES
    for fake in (_controller(tmp_path, ["--nest-triggers", "t.toml"]),
                 _controller(tmp_path, [], forecast_arg=["--nest-triggers=t.toml"])):
        env = Controller.segment_env(fake, member, tmp_path / "c", tmp_path / "b.pkl", None, None, None)
        assert env[CARRIED_ROOT_ENV] == str(tmp_path / "run" / "nest-triggers")
        assert (tmp_path / "run" / "nest-triggers").is_dir()
    # No case at all (the existing fakes): nothing set, nothing inherited.
    bare = SimpleNamespace(a=SimpleNamespace(seal_every_hours=12.0, device=None))
    assert CARRIED_ROOT_ENV not in Controller.segment_env(bare, member, tmp_path / "c", tmp_path / "b.pkl",
                                                          None, None, None)


def test_the_carried_root_alone_is_not_a_moving_launch():
    from woof.hex.fullstep_lts_admission import moving_launch_switches, moving_region_requested

    environ = {CARRIED_ROOT_ENV: "/run/nest-triggers"}
    assert not moving_region_requested(environ) and not moving_launch_switches(environ)


# --------------------------------------------------------------------------- (b) two arms, two meshes

@pytest.mark.parametrize("route", ("arwen", "mpas"))
def test_two_segments_on_two_meshes_carry_one_trigger_state(route, host_card, tmp_path):
    _records, root = run_moving(route, host_card, tmp_path)
    check_carried(root)


def test_an_unarmed_offset_keeps_every_other_run_unchanged(tmp_path):
    m = mesh(**MEMBERS["a"])
    (tmp_path / "t.toml").write_text(TABLE_TOML)
    resolved = nt.load_table_file(tmp_path / "t.toml", start=datetime.strptime(START, "%Y-%m-%d_%H:%M:%S"))
    geometry = nt.area_geometry(resolved["area"], lat_rad=m.latCell, lon_rad=m.lonCell, area_cell=m.areaCell,
                                cells_on_cell=m.cellsOnCell, n_edges_on_cell=m.nEdgesOnCell)
    trig = nt.LoopTrigger(resolved, run_dir=tmp_path, run_start=START, dt_s=60.0, geometry=geometry, xp=np)
    armed = _rows(tmp_path)[0]
    assert set(armed) == {"armed", "schema", "table", "area_cells", "area_km2", "every_steps"}
    assert trig.offset_steps == 0 and trig.model_seconds(15) == 900.0 and "carried" not in trig.receipt()


# --------------------------------------------------------------------------- (c) the run clock and its refusals

def _trigger(tmp_path, *, dt, offset, cadence=900.0):
    m = mesh(**MEMBERS["a"])
    resolved = nt.resolve({"cadence_s": cadence, "area": {"box": {"south": 31, "north": 39, "west": -103,
                                                                  "east": -93}},
                           "when": [{"all": [{"field": "wmax", "op": ">=", "value": 12.0, "cover_km2": 200}]}]})
    geometry = nt.area_geometry(resolved["area"], lat_rad=m.latCell, lon_rad=m.lonCell, area_cell=m.areaCell,
                                cells_on_cell=m.cellsOnCell, n_edges_on_cell=m.nEdgesOnCell)
    return nt.LoopTrigger(resolved, run_dir=tmp_path, run_start=START, dt_s=dt, geometry=geometry, xp=np,
                          clock_offset_s=offset)


def test_due_on_the_run_clock_across_an_offset(tmp_path):
    from woof.hex.nest_look_lts import LtsLook

    trig = _trigger(tmp_path, dt=30.0, offset=2700.0)
    assert trig.offset_steps == 90 and trig.model_seconds(30) == 3600.0
    assert trig.due(0) and trig.due(30) and not trig.due(15) and not trig.due(45)
    late = _trigger(tmp_path, dt=60.0, offset=3000.0)        # 50 steps in: looks at 3600 s, 4500 s
    assert [s for s in range(0, 40) if late.due(s)] == [10, 25]
    look = LtsLook(late, np, n_cells=10, top=5, classes=1)
    assert look.due(10) and look.due(25) and not look.due(15)


def test_off_boundary_segments_and_cadences_are_refused_by_name(tmp_path):
    from woof.hex.nest_look_lts import LtsLook, table_cadence_refusal

    with pytest.raises(NestTriggerRefusal, match=r"cadence_s 900 s is not a whole number .* step \(70 s\)"):
        _trigger(tmp_path, dt=70.0, offset=0.0)
    with pytest.raises(NestTriggerRefusal, match=r"starts at 2730 s, off this member's step \(60 s\)"):
        _trigger(tmp_path, dt=60.0, offset=2730.0)
    # On the macro grid: dt 60 s, macros of 5 (300 s); a start 60 s past a macro boundary.
    with pytest.raises(NestTriggerRefusal, match=r"starts at 2760 s, off this member's macro step \(5 x 60 s\)"):
        LtsLook(_trigger(tmp_path, dt=60.0, offset=2760.0), np, n_cells=10, top=5, classes=1)
    # dt 30 s, macros of 4 (120 s): a 900 s cadence is not a whole number of macros on this member.
    with pytest.raises(NestTriggerRefusal, match=r"cadence_s 900 s .* macro step \(4 x 30 s\)"):
        LtsLook(_trigger(tmp_path, dt=30.0, offset=0.0), np, n_cells=10, top=4, classes=1)
    table = tmp_path / "t.toml"
    table.write_text(TABLE_TOML)
    assert table_cadence_refusal(table, start_text=START, base_dt=60.0, top=5, clock_offset_s=2700.0) is None
    assert "2760 s" in table_cadence_refusal(table, start_text=START, base_dt=60.0, top=5, clock_offset_s=2760.0)
    assert table_cadence_refusal(table, start_text=START, base_dt=60.0, top=5) is None


# --------------------------------------------------------------------------- (d) the executors' admission

def test_arwen_class_refusal_admits_a_moving_segment_only_with_the_root():
    from woof.hex.drivers.fullstep_lts_forecast_v841 import nest_carried_root, nest_class_refusal

    root = {CARRIED_ROOT_ENV: "/run/nest-triggers"}
    assert nest_class_refusal("/t.toml", moving=True, devices=None, environ={}) == MOVING_REFUSAL
    assert nest_class_refusal("/t.toml", moving=True, devices=None, environ=root) is None
    assert "one card" in nest_class_refusal("/t.toml", moving=True, devices=(0, 1), environ=root)
    assert nest_class_refusal(None, moving=True, devices=None, environ={}) is None
    assert nest_carried_root("/t.toml", moving=False, environ=root) is None   # a fixed run ignores it
    assert nest_carried_root("/t.toml", moving=True, environ=root) == "/run/nest-triggers"


@pytest.mark.parametrize("carried", (False, True))
def test_arwen_class_executor_passes_the_nest_check_with_the_root(monkeypatch, carried):
    from woof.hex import fullstep_lts_admission
    from woof.hex.drivers import fullstep_lts_forecast_v841 as fullstep

    monkeypatch.setenv(NEST_TRIGGERS_ENV, "/t.toml")
    monkeypatch.delenv("WOOF_HEX_MOVING_CHECKPOINT_IN", raising=False)
    if carried:
        monkeypatch.setenv(CARRIED_ROOT_ENV, "/run/nest-triggers")
    else:
        monkeypatch.delenv(CARRIED_ROOT_ENV, raising=False)
    monkeypatch.setattr(fullstep_lts_admission, "moving_region_requested", lambda: True)

    class Passed(Exception):
        pass

    class Host(dict):
        def __getitem__(self, key):        # the host's first indexed read comes after the nest check
            raise Passed(key)

    call = lambda: fullstep.execute_fullstep_lts(
        SimpleNamespace(proof=None), native_execute=None, policy={}, host=Host(), schedule={}, cache_root=None,
        output_root=None, arwen_checkout=None, source_receipt={}, authority_receipt={}, fingerprint_every=0)
    if carried:
        with pytest.raises(Passed):
            call()
    else:
        with pytest.raises(NestTriggerRefusal, match=nt.MOVING_SPEC_NAME):
            call()


def test_mpas_admission_refuses_moving_without_the_root_only(monkeypatch):
    from woof.hex.mpasphys import lts_v842
    from woof.hex.mpasphys.nest_look_v842 import lts_run_clock

    monkeypatch.delenv(NEST_TRIGGERS_ENV, raising=False)
    monkeypatch.delenv(CARRIED_ROOT_ENV, raising=False)
    layout = SimpleNamespace(configs={"config_IAU_option": "off"}, dimensions={"nCells": 10, "nCellsSolve": 10})
    config = SimpleNamespace(table_key="mpasphys_v842")
    one = SimpleNamespace(nest_triggers="/t.toml", samehost_devices=None)
    moving = SimpleNamespace(offset_seconds=2700.0, origin_time=START)
    assert lts_v842.admission_refusal(one, layout, config, moving) == MOVING_REFUSAL
    assert lts_run_clock(one, moving, start="x", steps=10, base_dt=60.0) == {
        "run_dir": None, "start": "x", "clock_offset_s": None, "parent_seconds": 600.0}
    monkeypatch.setenv(CARRIED_ROOT_ENV, "/run/nest-triggers")
    message = lts_v842.admission_refusal(one, layout, config, moving)
    assert message is None or "nest" not in message, message
    several = SimpleNamespace(nest_triggers="/t.toml", samehost_devices="0,1")
    assert "one card" in lts_v842.admission_refusal(several, layout, config, None)
    assert lts_run_clock(one, moving, start="2025-05-19_12:45:00", steps=10, base_dt=60.0) == {
        "run_dir": "/run/nest-triggers", "start": START, "clock_offset_s": 2700.0, "parent_seconds": 3300.0}
    assert lts_run_clock(one, None, start="x", steps=10, base_dt=60.0)["clock_offset_s"] is None


# --------------------------------------------------------------------------- (e) the user-facing refusal stays

def test_door_case_and_controller_still_refuse_nest_triggers_in_moving_runs(tmp_path):
    from woof.hex.forecast_door import nest_trigger_route_refusal
    from woof.hex.fullstep_lts_admission import MOVING_LAUNCH_VARIABLES
    from woof.hex.moving_case import MovingCaseError, load_case
    from woof.hex import moving_run

    arguments = Namespace(nest_triggers="t.toml", samehost_devices=None, hosts=None, fullstep_local_timestep=True,
                          fullstep_lts_mode="active", fullstep_lts_max_rate=None)
    environ = {MOVING_LAUNCH_VARIABLES[0]: "1", CARRIED_ROOT_ENV: "/run/nest-triggers"}
    for native in (True, False):
        assert nest_trigger_route_refusal(arguments, native=native, environ=environ) == MOVING_REFUSAL
    case = {"start_time": START, "dt_seconds": 60, "n_levels": 55, "vertical_spec": "v.json",
            "storm": {"initial_center_deg": [20.0, -60.0]}, "physics_args": ["--nest-triggers", "t.toml"],
            "mesh": {"background_km": 60, "fine_km": 15, "fine_radius_km": 300, "fine_transition_km": 200,
                     "rings": 4}}
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    with pytest.raises(MovingCaseError, match=nt.MOVING_SPEC_NAME):
        load_case(path)
    case["physics_args"] = []
    path.write_text(json.dumps(case))
    with pytest.raises(SystemExit, match=nt.MOVING_SPEC_NAME):
        moving_run.Controller(Namespace(case=str(path), casedir=str(tmp_path), out=str(tmp_path / "out"),
                                        members=None, forecast_arg=["--nest-triggers", "t.toml"]))


# --------------------------------------------------------------------------- (f) on the card

def _device_cupy():
    try:
        from woof import backend
        if backend.active() not in ("cuda", "mlx"):
            return None, None
        return importlib.import_module("cupy"), backend.active()
    except Exception:
        return None, None


@pytest.mark.parametrize("route", ("arwen", "mpas"))
def test_the_carried_look_on_the_device_is_the_host_look(route, tmp_path, monkeypatch):
    cp, active = _device_cupy()
    if cp is None:
        pytest.skip("needs the CUDA or Metal backend")
    from woof.hex import nest_budget

    monkeypatch.setattr(nest_budget, "card_fit_hook", lambda run_dir, ledger, **k: lambda f: (True, "fits"))
    (tmp_path / "device").mkdir()
    records, root = run_moving(route, cp, tmp_path / "device")
    check_carried(root)
    with monkeypatch.context() as patch:
        from woof.hex import card_ledger

        patch.setattr(np, "cuda", SimpleNamespace(runtime=SimpleNamespace(
            getDevice=lambda: 0, memGetInfo=lambda: (1 << 40, 1 << 40))), raising=False)
        patch.setattr(card_ledger, "CardLedger", lambda **k: None)
        (tmp_path / "host").mkdir()
        host, _ = run_moving(route, np, tmp_path / "host")
    assert len(records) == len(host) == 7
    for device_record, host_record in zip(records, host):
        # Held flags, maxima and counted cells exact; the evaluator's area sums are not last-ulp reproducible
        # on CUDA (fast default) and are summed in another order on the card than on the host.
        assert np.array_equal(device_record[:, [0, 1, 3]], host_record[:, [0, 1, 3]])
        np.testing.assert_allclose(device_record, host_record, rtol=1e-12 if active == "cuda" else 1e-9,
                                   atol=0.0 if active == "cuda" else 1e-9)


# --------------------------------------------------------------------------- re-runs, stale roots, odd dt

def test_a_re_run_segment_resumes_the_state_at_its_own_start(host_card, tmp_path):
    """A segment re-run from an earlier carrier (retry, fallback, resumed controller) must not count looks,
    sustain or firings a later segment already took: it resumes the carried history at its start."""
    _records, root = run_moving("arwen", np, tmp_path)
    final = json.loads((root / nt.STATE_NAME).read_text())["state"]
    at_move = nt.carried_state(root, 2700.0)
    assert len(final["firings"]) == 2 and len(at_move.firings) == 1
    history = [json.loads(line) for line in (root / nt.STATE_HISTORY_NAME).read_text().splitlines()]
    assert [row["model_seconds"] for row in history] == [900.0, 1800.0, 2700.0, 3600.0, 4500.0, 5400.0, 6300.0]
    assert at_move.to_dict() == history[2]["state"]
    assert nt.carried_state(root, 0.0) is None


def test_a_fresh_run_sets_aside_a_stale_root_once(tmp_path, monkeypatch):
    from woof.hex.moving_run import Controller

    monkeypatch.delenv(CARRIED_ROOT_ENV, raising=False)
    root = tmp_path / "run" / "nest-triggers"
    root.mkdir(parents=True)
    (root / nt.LOOKS_NAME).write_text("{}\n")
    events = []
    fake = _controller(tmp_path, ["--nest-triggers", "t.toml"])
    fake.state = {"segments": []}
    fake.event = lambda kind, **data: events.append((kind, data))
    member = dict(mesh_rows=str(tmp_path / "rows.json"))
    Controller.segment_env(fake, member, tmp_path / "c", tmp_path / "b.pkl", None, None, None)
    assert [kind for kind, _ in events] == ["set-aside-stale-nest-triggers"]
    assert root.is_dir() and not (root / nt.LOOKS_NAME).exists()
    assert (Path(events[0][1]["retained"]) / nt.LOOKS_NAME).is_file()
    (root / nt.LOOKS_NAME).write_text("{}\n")            # this run's own rows are kept on the next segment
    Controller.segment_env(fake, member, tmp_path / "c", tmp_path / "b.pkl", None, None, None)
    assert len(events) == 1 and (root / nt.LOOKS_NAME).is_file()
    resumed = _controller(tmp_path, ["--nest-triggers", "t.toml"])
    resumed.state = {"segments": [{"index": 0}]}
    resumed.event = fake.event
    Controller.segment_env(resumed, member, tmp_path / "c", tmp_path / "b.pkl", None, None, None)
    assert len(events) == 1


def test_a_decimal_dt_on_the_macro_grid_is_admitted(tmp_path):
    assert nt.carried_clock_refusal(900.0, 0.1, 2700.0, top=5) is None
    assert nt.carried_clock_refusal(900.0, 1.0 / 3.0, 2700.0, top=3) is None
    assert "starts at 2700.05 s" in nt.carried_clock_refusal(900.0, 0.1, 2700.05, top=5)
