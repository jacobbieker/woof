"""A run that decides its own adapts (hex AMR C6): looks, preparation, verdicts and rows, with a stand-in forecast."""

import json
import math
import os
import select
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from woof import proc_identity
from woof.hex import moving_case, moving_run, refine_live, refine_run
from woof.hex import nest_triggers as nt
from woof.hex.refine_amr import AmrRefusal
from woof.hex.refine_prepare import PatchRefused

FORECAST = '''
import json, os, sys, time
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from woof.hex.moving_control import MovingControl
epoch, end, storm = sys.argv[1], float(sys.argv[2]), json.loads(sys.argv[3])
env, carrier = dict(os.environ), os.environ.get("WOOF_HEX_MOVING_CHECKPOINT_IN")
begin = json.loads(Path(carrier + ".json").read_text())["time_seconds"] if carrier else 0.0
while True:
    folder = Path(env["WOOF_HEX_MOVING_CONTROL"]); seg = folder.parent
    control = MovingControl(folder)
    (seg / "ran.json").write_text(json.dumps(dict(epoch=epoch, pid=os.getpid(), mesh=env["WOOF_HEX_MESH_EPOCH"],
                                                  operator=env.get("WOOF_HEX_MOVING_OPERATOR"))))
    if env.get("WOOF_HEX_MOVING_RESIDENT") == "1":
        (folder / "resident-ready.json").write_text("{}")
    if env.get("WOOF_HEX_MOVING_OPERATOR"):
        control.epoch_changed(dict(state_hash_pre="pre", state_hash_post="post"))
    t = begin
    while True:
        t += 900.0
        frame = seg / f"frame-{int(t)}.nc"
        with Dataset(frame, "w") as ds:
            ds.createDimension("Time", 1); ds.createDimension("nCells", 4)
            ds.createVariable("refl10cm", "f4", ("Time", "nCells"))[0] = np.full(4, 50.0 if t in storm else 0.0)
        control.frame_written(model_seconds=t, history_path=str(frame), final=t >= end)
        if t >= end or control.at_frame(model_seconds=t, final=False, seal=lambda path: {}): break
    boundary, spec = Path(env["WOOF_HEX_MOVING_CHECKPOINT_OUT"]), folder / "resident-next.json"
    handed = spec.is_file()
    if not handed: boundary.write_bytes(b"x")
    Path(str(boundary) + ".json").write_text(json.dumps(dict(time_seconds=t, resident=handed)))
    if not handed: sys.exit(0)
    spec = json.loads(spec.read_text())
    assert spec["member"] == control.stopped["target"] and spec["begin_seconds"] == t
    (seg / "resident-closed.json").write_text("{}")
    env.pop("WOOF_HEX_MOVING_OPERATOR", None); env.update(spec["env"]); epoch, begin = spec["argv"][1], t
'''


@pytest.fixture
def run(tmp_path, monkeypatch):
    case = dict(start_time="2025-05-19_12:00:00", dt_seconds=90, n_levels=55, vertical_spec="x.txt",
                amr=dict(base={"background_km": 120}, dx_min_km=60, max_cells=10 ** 6, patch=dict(dx_km=60, size_km=7200),
                         cadence_s=900, sustain_looks=2, release_sustain_looks=2, min_dwell_s=900, margin_km=10,
                         when=[dict(all=[dict(field="refl", op=">=", value=40)])]))
    (tmp_path / "case.json").write_text(json.dumps(case))
    case, folder = refine_run.load_case(tmp_path / "case.json"), tmp_path / "case"
    folder.mkdir()
    base = dict(name="epoch-000", n_cells=100, grid="g0.nc", record=None, epoch_hash="m0", member=dict(mesh_rows="r0"))
    (folder / "epochs.json").write_text(json.dumps(dict(prepared=refine_run.prepared_identity(case, folder), epochs=[base],
                                                       tools=dict(threads=3))))
    (tmp_path / "forecast.py").write_text(FORECAST)
    prepared = []

    def prepare_epoch(case, casedir, out, index, old, live, steps, *, log, threads):
        assert casedir == folder and threads == 3 and old["name"] == f"epoch-{index - 1:03d}"
        time.sleep(0.3)   # longer than the forecast needs to reach the frame it holds at
        if len(prepared) in refusals:
            prepared.append(None)
            raise PatchRefused("quality_obtuse", "2 obtuse triangles")
        for step in steps:
            live = live + [step["add"]] if "add" in step else [p for p in live if p["id"] != step["remove"]]
        prepared.append(steps)
        return dict(name=f"epoch-{index:03d}", n_cells=100 + index, grid=f"g{index}.nc", operator=f"op{index}.npz",
                    record=dict(epoch_before=f"m{index - 1}", epoch_after=f"m{index}"), member=dict(mesh_rows="r")), live

    class Looks(refine_live.Looks):
        """The real records over a four-cell area; every live patch covers all of it."""

        def __init__(self, table, grid, live):
            a = np.radians([35.0, 35.0, 35.5, 35.5]), np.radians([-98.0, -97.5, -98.0, -97.5])
            xyz = np.stack([np.cos(a[0]) * np.cos(a[1]), np.cos(a[0]) * np.sin(a[1]), np.sin(a[0])], axis=1)
            mesh = nt.AreaGeometry(cells=np.arange(4), area_km2=np.full(4, 100.0), xyz=xyz,
                                   neighbours=np.array([[1, 2], [0, 3], [0, 3], [1, 2]]))
            one = refine_live.PatchEvaluator(table, mesh, nt.load_field_table())
            self.live, self.whole, self.inside = refine_live.footprints(live), one, {p["id"]: one for p in live}

    refusals: set[int] = set()
    monkeypatch.setattr(moving_case, "load_case", lambda path: {})
    monkeypatch.setattr(refine_run, "prepare_epoch", prepare_epoch)
    monkeypatch.setattr(refine_live, "Looks", Looks)
    monkeypatch.setattr(refine_run.rs, "adapt_row_from_patch", lambda record, **words: dict(words, row="adapt"))
    monkeypatch.setattr(refine_run.rs, "append", lambda path, row: path.open("a").write(json.dumps(row) + "\n"))

    def go(storm, out="out", hours=3, refuse=(), **words):
        refusals.clear(), refusals.update(refuse), prepared.clear()
        monkeypatch.setattr(moving_run, "segment_command", lambda *a, init_source, **k: [
            sys.executable, "-u", str(tmp_path / "forecast.py"), init_source.rsplit(" ", 1)[1], str(hours * 3600.0),
            json.dumps(storm)])
        record = refine_run.run(case, folder, tmp_path / out, hours=hours, history_minutes=15, poll_seconds=0.02,
                                log=lambda line: None, **words)
        rows = [json.loads(line) for line in (tmp_path / out / "amr-schedule.jsonl").read_text().splitlines()]
        return record, rows, list(prepared)

    return go, case, tmp_path


@pytest.mark.parametrize("resident", [True, False])
def test_a_storm_is_refined_a_lead_after_the_look_and_released_after_it_is_gone(run, resident):
    go, _, root = run
    record, rows, prepared = go([900.0, 1800.0, 2700.0, 3600.0], resident=resident)
    assert record["finished"] and record["refused"] == []
    # seen at 900 and 1800, made at 2700; quiet at 4500 and 5400, released at 6300
    assert [(s["epoch"], s["begin_seconds"], s["end_seconds"]) for s in record["segments"]] == [
        ("epoch-000", 0, 2700), ("epoch-001", 2700, 6300), ("epoch-002", 6300, 10800)]
    assert [s["continued_in_process"] for s in record["segments"]] == [False, resident, resident]
    adapts, looks = ([r for r in rows if r["row"] == kind] for kind in ("adapt", "look"))
    assert [(a["t_adapt_s"], a["kind"], a["source_look"], a["state_hash_post"]) for a in adapts] == [
        (2700, "refine", 1, "post"), (6300, "release", 4, "post")]
    crossings = [[side and side["t_s"] for side in (a["crossing"]["before"], a["crossing"]["after"])] for a in adapts]
    assert crossings == [[None, 900], [3600, 4500]] and adapts[0]["look_cadence_s"] == 900
    # no look while a change is being prepared, nor one too late to act on
    assert [look["t_s"] for look in looks] == [900, 1800, 3600, 4500, 5400, 7200, 8100, 9000]
    assert [list(step) for steps in prepared for step in steps] == [["add"], ["remove"]]
    ran = [json.loads((root / "out" / f"segment-{i:03d}" / "ran.json").read_text()) for i in range(3)]
    assert [(r["mesh"], r["operator"]) for r in ran] == [("m0", None), ("m1", "op1.npz"), ("m2", "op2.npz")]


def test_a_second_run_decides_the_same(run):
    go, *_ = run
    storm = [900.0, 1800.0, 2700.0, 3600.0]
    assert go(storm, "a")[1] == go(storm, "b", resident=False)[1]


@pytest.mark.parametrize("seconds", [0.0, 1.0])
def test_a_refusal_changes_no_look_however_long_it_took(run, monkeypatch, seconds):
    go, case, root = run
    monkeypatch.setitem(case["amr"]["policy"], "adapt_lead_s", 1800.0)
    listing = root / "case" / "epochs.json"
    listing.write_text(json.dumps(dict(json.loads(listing.read_text()),
                                       prepared=refine_run.prepared_identity(case, root / "case"))))
    inner = refine_run.prepare_epoch
    monkeypatch.setattr(refine_run, "prepare_epoch", lambda *a, **k: (time.sleep(seconds), inner(*a, **k))[1])
    _, rows, _ = go([900.0 * k for k in range(1, 12)], refuse={0})
    assert [r["t_s"] for r in rows if r["row"] == "look"][:3] == [900, 1800, 3600]


def test_a_run_that_fails_stops_the_mesh_being_built(run, monkeypatch):
    go, _, root = run
    from woof.hex import moving_members

    def prepare_epoch(*a, **k):
        (root / "building").write_text("")
        moving_members._run_logged([sys.executable, "-c", "import time; time.sleep(60)"], root / "logs" / "mesh.log")

    def broken(self, frame):
        while not (root / "building").exists():
            time.sleep(0.01)
        time.sleep(0.2)
        raise RuntimeError("no such frame")

    monkeypatch.setattr(refine_run, "prepare_epoch", prepare_epoch)
    monkeypatch.setattr(refine_live.Live, "_collect", lambda self, launch: self.pending and broken(self, None))
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="no such frame"):
        go([900.0 * k for k in range(1, 12)])
    assert time.monotonic() - began < 30
    late = moving_members.StageChildren()
    late.close()
    with pytest.raises(moving_members.MovingCaseError, match="stopped"):
        late.call([sys.executable, "-c", ""])


def test_a_refused_release_waits_out_a_cooldown(run):
    go, *_ = run
    record, rows, _ = go([900.0, 1800.0, 2700.0, 3600.0], hours=4, refuse={1})
    assert [r["kind"] for r in record["refused"]] == ["release"]
    # quiet at 5400, refused at 6300, asked again at 8100 and made at 9000
    assert [(s["epoch"], s["begin_seconds"]) for s in record["segments"]] == [
        ("epoch-000", 0), ("epoch-001", 2700), ("epoch-002", 9000)]
    waited = [r["policy"]["decision"] for r in rows if r["row"] == "look" and 6300 <= r["t_s"] <= 8100]
    assert waited == ["none", "none", "release"]


def test_a_patch_the_generator_refuses_leaves_the_run_on_its_mesh(run):
    go, *_ = run
    record, rows, _ = go([900.0 * k for k in range(1, 12)], refuse={0})
    # refused within the lead, but the frame at 2700 s is the first to be looked at again: no wall clock in the looks
    assert [r["t_s"] for r in rows if r["row"] == "look"][:3] == [900, 1800, 2700]
    assert [s["epoch"] for s in record["segments"]] == ["epoch-000", "epoch-001"]
    assert [r["why"][:39] for r in record["refused"]] == ["[hex_amr] patch refused (quality_obtuse)"[:39]]
    # 1800 s cooldown from the adapt that was not made at 2700 s
    assert record["segments"][1]["begin_seconds"] == 5400 and rows[-1]["policy"]["live"] == ["p2"]
    looks = [r["look_index"] for r in rows if r["row"] == "look"]
    assert looks == list(range(len(looks)))


@pytest.mark.parametrize("change, why", [
    (dict(when=[dict(all=[dict(field="wmax", op=">=", value=5)])]), "reads wmax"),
    (dict(adapt_lead_s=0), "adapt_lead_s must be positive"), (dict(quiets=1), "does not take")])
def test_a_policy_the_run_cannot_follow_is_refused(run, tmp_path, change, why):
    case = json.loads((tmp_path / "case.json").read_text())
    case["amr"].update(change)
    (tmp_path / "other.json").write_text(json.dumps(case))
    with pytest.raises(AmrRefusal, match=why):
        refine_run.load_case(tmp_path / "other.json")


def test_a_schedule_and_a_policy_exclude_each_other(run, tmp_path):
    go, case, _ = run
    raw = json.loads((tmp_path / "case.json").read_text())
    (tmp_path / "both.json").write_text(json.dumps(dict(raw, schedule=[])))
    with pytest.raises(AmrRefusal, match="exclude each other"):
        refine_run.load_case(tmp_path / "both.json")
    with pytest.raises(AmrRefusal, match="cannot be resumed yet"):
        refine_run.run(case, tmp_path / "case", tmp_path / "x", hours=3, history_minutes=15, resume=True)
    with pytest.raises(AmrRefusal, match="whole number of 60 min"):
        refine_run.run(case, tmp_path / "case", tmp_path / "x", hours=3, history_minutes=60)


def test_the_cell_estimate_is_the_ring_sum_and_the_footprint_is_round():
    # a ramp-free patch: the area at 60 km less the area at 120 km
    patch = dict(id="p", centre_lat=0.0, centre_lon=0.0, dx_km=60.0, size_km=2000.0)
    flat = math.pi * 1000.0 ** 2 * 2 / math.sqrt(3) * (60.0 ** -2 - 120.0 ** -2)
    assert 0 < refine_live.patch_cells([patch], 120.0, 32) < flat
    assert refine_live.patch_cells([patch], 120.0, 1) == pytest.approx(flat, rel=0.2)
    points = np.radians([[0.0, 0.0], [0.0, 8.9], [0.0, 9.1], [7.0, 7.0]])   # 1000 km is 8.99 deg
    xyz = np.stack([np.cos(points[:, 0]) * np.cos(points[:, 1]), np.cos(points[:, 0]) * np.sin(points[:, 1]),
                    np.sin(points[:, 0])], axis=1)
    mesh = nt.AreaGeometry(cells=np.arange(4), area_km2=np.ones(4), xyz=xyz, neighbours=np.full((4, 1), -1))
    look = refine_live.PatchEvaluator(dict(when=[]), mesh, {})
    assert look.covered(refine_live.footprints([patch])).tolist() == [True, True, False, False]


def test_a_look_joins_the_cells_that_touch(tmp_path):
    """A grid file counts cells from 1: read as counting from 0, a storm object joined cells that do not touch."""

    import netCDF4

    n = 12                                        # a ring of cells along 35 N, each beside the next
    with netCDF4.Dataset(tmp_path / "g.nc", "w") as ds:
        ds.createDimension("nCells", n), ds.createDimension("maxEdges", 2)
        for name, values in (("latCell", np.full(n, np.radians(35.0))), ("lonCell", np.radians(np.arange(n) * 0.5)),
                             ("areaCell", np.full(n, 1.0e8))):
            ds.createVariable(name, "f8", ("nCells",))[:] = values
        ds.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = 2
        ds.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = [
            [(i - 1) % n + 1, (i + 1) % n + 1] for i in range(n)]
    geometry = nt.area_geometry(dict(kind="everywhere"), **refine_live.grid_cells(tmp_path / "g.nc"))
    assert [sorted(row) for row in geometry.neighbours.tolist()] == [sorted([(i - 1) % n, (i + 1) % n]) for i in range(n)]


LOST = """
import signal, sys
from pathlib import Path
from types import SimpleNamespace
from woof.hex import moving_case, moving_run, refine_live, refine_run
root = Path(sys.argv[1])
moving_case.load_case = lambda path: {}
refine_live.Looks = lambda *a: None

def busy(self, launch, control, t_s, frame):   # no answer yet, as while a patch is prepared
    (root / "busy").write_text("x")

refine_live.Live._answer = busy
moving_run.segment_command = lambda *a, **k: [sys.executable, "-u", str(root / "forecast.py"), "epoch-000", "10800.0", "[]"]
refine_run._run(SimpleNamespace(case=root / "case.json", casedir=root / "case", out=root / "out", hours=3, device=None,
                                history_every_minutes=15, forecast_arg=[], resident=True, seal_every_hours=0.0, resume=False,
                                nest_triggers=None))
"""


def _gone(pid, seconds):
    until = time.monotonic() + seconds
    while proc_identity.running(pid) and time.monotonic() < until:
        time.sleep(0.1)
    return not proc_identity.running(pid)


def _read_until(terminal, done, seconds=60.0):
    """Wait for ``done()``, reading the terminal as a real one does (macOS holds an ending process until it is read)."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        found = done()
        if found:
            return found
        if terminal is None:
            time.sleep(0.05)
        elif select.select([terminal], [], [], 0.05)[0]:
            try:
                os.read(terminal, 65536)
            except OSError:   # nobody holds the other end any more
                terminal = None
    return done()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals and terminals")
@pytest.mark.parametrize("how", ["kill -9", "closed terminal", "closed terminal, nohup"])
def test_a_forecast_does_not_outlive_a_lost_controller(run, tmp_path, how):
    import pty

    (tmp_path / "lost.py").write_text(LOST)
    command = [sys.executable, "-u", str(tmp_path / "lost.py"), str(tmp_path)]
    pid, terminal = pty.fork()   # the controller leads the terminal's session, as a command in an ssh session does
    if pid == 0:
        os.chdir(tmp_path)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        os.execvp(*(("nohup", ["nohup", *command]) if "nohup" in how else (command[0], command)))
    child = None
    try:
        assert _read_until(terminal, (tmp_path / "busy").exists)
        child = json.loads((tmp_path / "out" / "segment-000" / "ran.json").read_text())["pid"]
        assert proc_identity.running(child)
        if how == "kill -9":
            os.kill(pid, signal.SIGKILL)
        else:
            os.close(terminal)
            terminal = None
        if "nohup" in how:
            time.sleep(4.0)
            assert os.waitpid(pid, os.WNOHANG) == (0, 0) and proc_identity.running(child)
            return
        ended = _read_until(terminal, lambda: (lambda row: row if row[0] else None)(os.waitpid(pid, os.WNOHANG)))
        assert ended, "the controller did not end"
        status = os.waitstatus_to_exitcode(ended[1])
        assert status == (-signal.SIGKILL if how == "kill -9" else 128 + signal.SIGHUP)
        assert _gone(child, 30.0)
        if how == "kill -9":
            log = (tmp_path / "out" / "segment-000" / "forecast.log").read_text()
            assert f"the controller (process {pid}) ended before it answered the frame at 900 s" in log
    finally:
        if terminal is not None:
            os.close(terminal)
        for lost in filter(None, (pid, child)):
            if proc_identity.running(lost):
                os.kill(lost, signal.SIGKILL)
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass


def test_only_the_controller_itself_counts_as_alive(tmp_path, monkeypatch):
    from woof.hex.moving_control import MovingControl

    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        named = proc_identity.identify(other.pid)
        assert not MovingControl._controller_gone(named) and not MovingControl._controller_gone(None)
        # the same number, given to a process started at another time
        assert MovingControl._controller_gone(dict(named, start="0"))
        control = tmp_path / "control"
        control.mkdir()
        (control / "await-verdict.json").write_text(json.dumps(dict(timeout_seconds=600, controller=dict(named, start="0"))))
        # an answer left behind is still taken, and a process table that could not be read once is no loss
        (control / "verdict-00001800.json").write_text(json.dumps(dict(stop=True)))
        assert MovingControl(control).at_frame(model_seconds=1800.0, final=False, seal=lambda path: {})
        answers = iter([True, True, False, True, True, False])

        def gone(_):
            found = next(answers, None)
            if found is None:
                (control / "verdict-00002700.json").write_text(json.dumps(dict(stop=False)))
            return bool(found)

        monkeypatch.setattr(MovingControl, "_controller_gone", staticmethod(gone))
        assert not MovingControl(control).at_frame(model_seconds=2700.0, final=False, seal=lambda path: {})
    finally:
        other.kill()
        other.wait()
