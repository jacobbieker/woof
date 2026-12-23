"""AMR C4 and C5: the scripted run's segments, one process per epoch or one resident process, against a stand-in forecast."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from woof.hex import moving_case, moving_members, moving_run, refine_prepare, refine_run
from woof.hex.refine_amr import AmrRefusal

#: resident-* modes follow the hand-off of woof.hex.mpasphys.moving_resident_v842: ready, stop, carrier, closed, go on
FORECAST = r'''
import json, os, sys, time
from pathlib import Path
mode, epoch, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
env = dict(os.environ)
while True:
    control = Path(env["WOOF_HEX_MOVING_CONTROL"]); seg = control.parent
    stop = json.loads((control / "stop-request.json").read_text())
    (seg / "ran.json").write_text(json.dumps(dict(epoch=epoch, pid=os.getpid(), operator=env.get("WOOF_HEX_MOVING_OPERATOR"),
                                                  begin=env.get("WOOF_HEX_MOVING_CHECKPOINT_IN") or (
                                                      extra[extra.index("--restart-from") + 1] if "--restart-from" in extra else None),
                                                  spacing=env.get("WOOF_HEX_LTS_REFERENCE_SPACING_M"),
                                                  mesh=env.get("WOOF_HEX_MESH_EPOCH"))))
    if mode == "hang": time.sleep(120)
    if mode in ("fail", "resident-fail") and epoch == "epoch-001": sys.exit(1)
    if epoch != "epoch-000":
        (seg / "fc").mkdir(); (seg / "fc" / "mpas-lts-receipt.json").write_text(json.dumps(dict(rates=[1, 2])))
        if mode != "uncarried":
            with (control / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(epoch_change=dict(state_hash_pre="pre " + epoch,
                                                               state_hash_post="post " + epoch))) + "\n")
    hours = extra[extra.index("--checkpoint-hours") + 1].split(",") if "--checkpoint-hours" in extra else []
    due = [3600 * float(h) for h in hours if 3600 * float(h) < stop["stop_at_seconds"]]
    if due:
        (seg / "fc").mkdir(exist_ok=True)
        path = seg / "fc" / f"checkpoint.t{int(due[-1]):08d}.pkl"; path.write_bytes(b"x")
        (seg / "fc" / (path.name + ".lts")).mkdir()
        Path(str(path) + ".json").write_text(json.dumps(dict(time_seconds=due[-1], checkpoint={})))
    if mode == "change-then-hang" and epoch == "epoch-001": time.sleep(120)
    if mode.endswith("die-later") and epoch == "epoch-001": sys.exit(1)
    spec, following = None, control / "resident-next.json"
    if env.get("WOOF_HEX_MOVING_RESIDENT") == "1" and mode.startswith("resident"):
        (control / "resident-ready.json").write_text("{}")
        for _ in range(500):
            if following.is_file() or "target" not in stop: break
            time.sleep(0.02)
        spec = json.loads(following.read_text()) if following.is_file() else None
    boundary = Path(env["WOOF_HEX_MOVING_CHECKPOINT_OUT"])
    handed = spec is not None and spec["member"] == stop.get("target")
    if mode != "unsealed":
        if not handed: boundary.write_bytes(b"x")
        at = stop["stop_at_seconds"] - (60 if mode == "early" else 0)
        Path(str(boundary) + ".json").write_text(json.dumps(dict(time_seconds=at, resident=handed)))
    if not handed: sys.exit(0)
    (seg / "resident-closed.json").write_text("{}")
    env.pop("WOOF_HEX_MOVING_OPERATOR", None)
    env.update(spec["env"]); epoch, extra = spec["argv"][1], spec["argv"][2:]
'''


def _case(tmp_path, **changes):
    patch = dict(id="r1", kind="refine", centre_lat=35, centre_lon=-98, dx_km=60, size_km=7200)
    case = dict(start_time="2025-05-19_12:00:00", dt_seconds=90, n_levels=55, vertical_spec="x.txt",
                amr=dict(base={"background_km": 120}, dx_min_km=60),
                schedule=[{"hours": 1, "add": patch}, {"hours": 2, "remove": "r1"}], **changes)
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    return refine_run.load_case(path)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    case, folder = _case(tmp_path), tmp_path / "case"
    folder.mkdir()
    epochs = [dict(name=f"epoch-{i:03d}", n_cells=10 + i, grid=f"g{i}.nc", record={"epoch_before": f"m{i - 1}", "epoch_after": f"m{i}"},
                   member=dict(mesh_rows=f"rows{i}.json"), **({"operator": f"op{i}.npz"} if i else {})) for i in range(3)]
    (folder / "epochs.json").write_text(json.dumps(dict(prepared=refine_run.prepared_identity(case, folder),
                                                       epochs=epochs)))
    monkeypatch.setattr(moving_case, "load_case", lambda path: {})
    monkeypatch.setattr(refine_run.rs, "adapt_row_from_patch", lambda record, **words: words)
    monkeypatch.setattr(refine_run.rs, "append", lambda path, row: path.open("a").write(json.dumps(row) + "\n"))
    monkeypatch.setattr(refine_run.rs, "dumps", json.dumps)
    monkeypatch.setattr(refine_run, "reference_spacing", lambda epochs: 50500.0)
    script = tmp_path / "forecast.py"
    script.write_text(FORECAST)

    def go(mode, case=case, hours=3, out=tmp_path / "out", **words):
        monkeypatch.setattr(moving_run, "segment_command", lambda *a, init_source, extra, **k: [
            sys.executable, "-u", str(script), mode, init_source.rsplit(" ", 1)[1], *extra])
        return refine_run.run(case, folder, out, hours=hours, poll_seconds=0.02, log=lambda line: None,
                              **words)

    return go, tmp_path / "out"


@pytest.mark.parametrize("mode, words, processes", [("plain", {}, 3), ("resident", {"resident": False}, 3),
                                                    ("resident", {}, 1)])
def test_each_epoch_resumes_the_one_before_it_and_the_schedule_holds_the_step_that_ran(prepared, mode, words, processes):
    go, out = prepared
    record = go(mode, **words)
    assert record["finished"]
    assert [s["continued_in_process"] for s in record["segments"]] == [False] + [processes == 1] * 2
    rows = [json.loads((out / f"segment-{i:03d}" / "ran.json").read_text()) for i in range(3)]
    assert [(r["epoch"], r["operator"]) for r in rows] == [
        ("epoch-000", None), ("epoch-001", "op1.npz"), ("epoch-002", "op2.npz")]
    assert len({r["pid"] for r in rows}) == processes
    assert {r["spacing"] for r in rows} == {"50500.0"} and [r["mesh"] for r in rows] == ["m0", "m1", "m2"]
    assert rows[0]["begin"] is None and rows[2]["begin"].endswith("segment-001/boundary.pkl")
    adapts = [json.loads(line) for line in (out / "amr-schedule.jsonl").read_text().splitlines()]
    assert [(a["state_hash_pre"], a["state_hash_post"]) for a in adapts] == [
        (f"pre epoch-00{i}", f"post epoch-00{i}") for i in (1, 2)]
    assert [(a["t_adapt_s"], a["macro_step_s"], a["macro_index"]) for a in adapts] == [(3600, 90, 40), (7200, 180, 40)]


@pytest.mark.parametrize("mode, why", [("unsealed", "without sealing"), ("uncarried", "without carrying"),
                                       ("early", "stopped at 3540 s"),
                                       ("fail", r"segment 1 \(epoch-001\): exit 1"),
                                       ("resident-fail", r"segment 1 \(epoch-001\): exit 1")])
def test_a_segment_that_did_not_carry_its_state_stops_the_run(prepared, mode, why):
    go, out = prepared
    with pytest.raises(AmrRefusal, match=why):
        go(mode)
    assert "finished" not in json.loads((out / "amr-run.json").read_text())
    with pytest.raises(AmrRefusal, match="already holds a run"):
        go("plain")


def test_an_epoch_change_stays_in_the_schedule_when_its_segment_dies(prepared):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="exit 1"):
        go("die-later")
    rows = [json.loads(line) for line in (out / "amr-schedule.jsonl").read_text().splitlines()]
    assert [r["state_hash_post"] for r in rows] == ["post epoch-001"]


def _ran(out):
    return [(s["epoch"], s["begin_seconds"], s.get("superseded_after_seconds"),
             str((json.loads((Path(s["path"]) / "ran.json").read_text())["begin"] or "")).split("out/")[-1],
             json.loads((Path(s["path"]) / "ran.json").read_text())["operator"])
            for s in json.loads((out / "amr-run.json").read_text())["segments"]]


@pytest.mark.parametrize("resident", [True, False])
def test_resume_goes_on_from_the_seal_inside_an_epoch_without_remapping_again(prepared, resident):
    go, out = prepared
    mode = "resident-" if resident else ""
    with pytest.raises(AmrRefusal, match="exit 1"):
        go(mode + "die-later", history_minutes=30, seal_hours=0.5, resident=resident)
    record = go(mode + "plain", history_minutes=30, seal_hours=0.5, resident=resident, resume=True)
    assert record["finished"]
    assert _ran(out)[1:] == [("epoch-001", 3600, 5400, "segment-000/boundary.pkl", "op1.npz"),
                             ("epoch-001", 5400, None, "segment-001/fc/checkpoint.t00005400.pkl", None),
                             ("epoch-002", 7200, None, "segment-002/boundary.pkl", "op2.npz")]
    rows = [json.loads(line) for line in (out / "amr-schedule.jsonl").read_text().splitlines()]
    assert [(r["t_adapt_s"], r["adapt_index"], r["state_hash_post"]) for r in rows] == [
        (3600, 0, "post epoch-001"), (7200, 1, "post epoch-002")]
    seals = sorted(p.name for p in out.glob("segment-*/fc/checkpoint.*"))   # with the last boundary, the two newest
    assert seals == ["checkpoint.t00009000.pkl", "checkpoint.t00009000.pkl.json", "checkpoint.t00009000.pkl.lts"]


def test_resume_makes_an_adapt_again_when_its_epoch_left_nothing_on_disk(prepared):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="exit 1"):
        go("die-later", resident=False)
    go("plain", resident=False, resume=True)
    assert [row[:4] for row in _ran(out)] == [
        ("epoch-000", 0, None, ""), ("epoch-001", 3600, 3600, "segment-000/boundary.pkl"),
        ("epoch-001", 3600, None, "segment-000/boundary.pkl"), ("epoch-002", 7200, None, "segment-002/boundary.pkl")]
    assert len((out / "amr-schedule.jsonl").read_text().splitlines()) == 2
    with pytest.raises(AmrRefusal, match="already reached 3 h"):
        go("plain", resident=False, resume=True)


def test_a_resume_that_is_not_this_run_is_refused(prepared, tmp_path):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="no run to resume"):
        go("plain", resume=True)
    with pytest.raises(AmrRefusal, match="exit 1"):
        go("resident-die-later")
    with pytest.raises(AmrRefusal, match="no state of this run is on disk"):
        go("plain", resume=True)
    with pytest.raises(AmrRefusal, match="history_minutes differ"):
        go("plain", resume=True, history_minutes=30)
    with pytest.raises(AmrRefusal, match="whole number of 60 min"):
        go("plain", seal_hours=0.5)


@pytest.mark.parametrize("receipt", ['{"time_seconds": 9000', '{"time_seconds": 9000}'])
def test_a_checkpoint_whose_receipt_is_not_finished_is_no_state(prepared, receipt):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="exit 1"):
        go("die-later", history_minutes=30, seal_hours=0.5)
    torn = out / "segment-001" / "fc" / "checkpoint.t00009000.pkl"
    torn.write_bytes(b"x")
    torn.with_suffix(".pkl.json").write_text(receipt)
    record = json.loads((out / "amr-run.json").read_text())
    assert refine_run._carriers(record)[0]["seconds"] == 5400
    refine_run._prune_seals(record)
    assert torn.is_file()


def test_resume_after_the_controller_alone_was_killed(prepared, monkeypatch):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="exit 1"):
        go("die-later", history_minutes=30, seal_hours=0.5)
    # killed before the poll that would have written the row of an adapt the forecast had made
    (out / "amr-schedule.jsonl").unlink()
    listed = json.loads((out / "amr-run.json").read_text())
    orphan = moving_run.start_child([sys.executable, "-c", "import time; time.sleep(60)", str(out)], stdout=subprocess.DEVNULL)
    try:
        listed["segments"][-1]["process_group"] = orphan.pid
        (out / "amr-run.json").write_text(json.dumps(listed))
        with pytest.raises(AmrRefusal, match=f"process group {orphan.pid} still runs"):
            go("plain", history_minutes=30, seal_hours=0.5, resume=True)
    finally:
        orphan.kill()
        orphan.wait()
    assert go("plain", history_minutes=30, seal_hours=0.5, resume=True)["finished"]
    rows = [json.loads(line) for line in (out / "amr-schedule.jsonl").read_text().splitlines()]
    assert [(r["adapt_index"], r["state_hash_post"]) for r in rows] == [(0, "post epoch-001"), (1, "post epoch-002")]


def test_seal_times_reach_the_forecast_as_whole_seconds(prepared):
    from fractions import Fraction
    from woof.hex.mpasphys.checkpoint_v842 import _seconds
    go, out = prepared
    record = go("plain", history_minutes=10, seal_hours=0.16666666666667)
    command = record["segments"][0]["command"]
    assert _seconds(command[command.index("--checkpoint-hours") + 1]) == tuple(Fraction(600 * k) for k in range(1, 18))


def test_resume_refuses_new_times_for_adapts_already_made(prepared):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="exit 1"):
        go("die-later", history_minutes=30, seal_hours=0.5)
    case = refine_run.load_case(out.parent / "case.json")
    case["schedule"][0]["hours"] = 0.5
    with pytest.raises(AmrRefusal, match="times cannot change"):
        go("plain", case=case, history_minutes=30, seal_hours=0.5, resume=True)


def test_a_change_made_after_the_last_poll_keeps_its_row(prepared, monkeypatch):
    go, out = prepared
    await_segment = refine_run._await

    def interrupted(proc, running, following, poll_seconds, look):
        if running["epoch"] != "epoch-001":
            return await_segment(proc, running, following, poll_seconds, look)
        while not (out / "segment-001" / "control" / "progress.jsonl").is_file():
            time.sleep(0.01)
        raise KeyboardInterrupt

    monkeypatch.setattr(refine_run, "_await", interrupted)
    with pytest.raises(KeyboardInterrupt):
        go("change-then-hang")
    assert len((out / "amr-schedule.jsonl").read_text().splitlines()) == 1


def test_a_process_that_exits_right_after_handing_over_ends_the_next_segment(tmp_path):
    (tmp_path / "control").mkdir()
    (tmp_path / "resident-closed.json").write_text("{}")
    proc = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    proc.wait()
    assert refine_run._await(proc, dict(path=str(tmp_path)), lambda: None, 0.01, lambda: None) == (0, proc)


def test_epochs_of_another_case_are_refused_and_new_adapt_times_are_not(prepared, tmp_path):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="prepared from another case"):
        go("plain", case=_case(tmp_path, preserve_lake_mask=True))
    later = _case(tmp_path)
    later["schedule"][1]["hours"] = 2.5
    assert go("plain", case=later, history_minutes=30)["finished"]


def test_the_identity_follows_the_vertical_spec_the_preparation_reads_from_any_folder(tmp_path, monkeypatch):
    folder = tmp_path / "runs" / "case"
    folder.mkdir(parents=True)
    (tmp_path / "x.txt").write_text("1")   # above the case folder, not beside the AMR case
    (tmp_path / "cases").mkdir()
    case = _case(tmp_path / "cases")
    first = refine_run.prepared_identity(case, folder)
    monkeypatch.chdir(folder)
    assert refine_run.prepared_identity(case, folder) == first
    (tmp_path / "x.txt").write_text("2")
    assert refine_run.prepared_identity(case, folder) != first


@pytest.mark.parametrize("args, mode", [
    ([], "correct"), (["--physics-mode", "exact"], "exact"), (["--physics-mode=exact"], "exact"),
    (["--physics-mo", "exact"], "exact"), (["--physics-mode-other", "exact"], "correct"),
    (["--physics-mode=exact", "--physics-mode", "correct"], "correct")])
def test_the_schedule_names_the_physics_mode_the_epochs_ran_in(prepared, tmp_path, monkeypatch, args, mode):
    go, out = prepared
    go("plain", forecast_args=args)
    listed = json.loads((tmp_path / "case" / "epochs.json").read_text())["prepared"]
    monkeypatch.setattr(refine_run, "prepared_identity", lambda *a: listed)   # the arguments are part of it
    go("plain", case=dict(_case(tmp_path), physics_args=args), out=tmp_path / "again")
    for folder in (out, tmp_path / "again"):
        adapts = [json.loads(line) for line in (folder / "amr-schedule.jsonl").read_text().splitlines()]
        assert [a["physics_mode"] for a in adapts] == [mode, mode]


@pytest.mark.parametrize("words, why", [
    (dict(forecast_args=["--local-timestep"]), "config_local_timestep"),
    (dict(history_minutes=0), "must be positive"), (dict(history_minutes=45), "history frame")])
def test_run_options_that_cannot_ride_an_epoch_change_are_refused(prepared, words, why):
    go, out = prepared
    with pytest.raises(AmrRefusal, match=why):
        go("plain", **words)
    assert not out.exists()


def test_a_second_preparation_rebuilds_the_init_and_a_broken_one_leaves_no_listing(tmp_path, monkeypatch):
    case, folder, built = _case(tmp_path), tmp_path / "case", []

    def epoch(*a, **k):
        grid = tmp_path / "grid.nc"
        grid.write_text("g")
        return dict(grid=grid, n_cells=1, record=None, folder=tmp_path)

    def member(path, folder, name, *a, **k):
        assert not (folder / f"{name}.init.nc").exists() and not (folder / f"{name}-init.json").exists()
        (folder / f"{name}.init.nc").write_text("i")
        (folder / f"{name}-init.json").write_text("{}")
        built.append(name)
        return dict(init=str(folder / f"{name}.init.nc"))

    monkeypatch.setattr(refine_prepare, "base_epoch", epoch)
    monkeypatch.setattr(refine_prepare, "patch_epoch", epoch)
    monkeypatch.setattr(refine_prepare, "epoch_static", lambda *a, **k: 0.0)
    monkeypatch.setattr(refine_prepare, "epoch_operator", lambda *a, **k: {})
    monkeypatch.setattr(refine_run, "_check_static", lambda *a: None)
    monkeypatch.setattr(moving_members, "prepare_member", member)
    for _ in range(2):
        refine_run.prepare(case, folder, log=lambda line: None)
    assert built == ["epoch-000", "epoch-001", "epoch-002"] * 2 and (folder / "epochs.json").is_file()

    def broken(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(refine_prepare, "patch_epoch", broken)
    with pytest.raises(RuntimeError):
        refine_run.prepare(case, folder, log=lambda line: None)
    assert not (folder / "epochs.json").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_signal_to_the_controller_stops_the_forecast_too(tmp_path, name):
    (tmp_path / "forecast.py").write_text(FORECAST)
    _case(tmp_path)
    driver = textwrap.dedent(f"""
        import json, signal, sys
        from pathlib import Path
        from types import SimpleNamespace
        from woof.hex import moving_case, moving_run, refine_run
        signal.signal(signal.SIGHUP, signal.SIG_DFL)   # a test run under nohup hands its ignored SIGHUP on
        root = Path({str(tmp_path)!r})
        case, folder = refine_run.load_case(root / "case.json"), root / "case"
        folder.mkdir()
        epochs = [dict(name=f"epoch-{{i:03d}}", n_cells=1, grid="g", member=dict(mesh_rows="r"), record=dict(epoch_before="b", epoch_after="a"))
                  for i in range(3)]
        (folder / "epochs.json").write_text(json.dumps(dict(prepared=refine_run.prepared_identity(case, folder), epochs=epochs)))
        moving_case.load_case = lambda path: {{}}
        moving_run.segment_command = lambda *a, **k: [sys.executable, str(root / "forecast.py"), "hang", "epoch-000"]
        refine_run.reference_spacing = lambda epochs: 50500.0
        refine_run._run(SimpleNamespace(case=root / "case.json", casedir=folder, out=root / "out", hours=3, device=None,
                                        history_every_minutes=60, forecast_arg=[], resident=True, seal_every_hours=0.0,
                                        resume=False, nest_triggers=None))
    """)
    proc = subprocess.Popen([sys.executable, "-c", driver])
    ran, deadline = tmp_path / "out" / "segment-000" / "ran.json", time.monotonic() + 60
    while not (ran.is_file() and ran.read_text().endswith("}")) and time.monotonic() < deadline:
        time.sleep(0.1)
    child = json.loads(ran.read_text())["pid"]
    number = getattr(signal, name)
    proc.send_signal(number)
    assert proc.wait(timeout=60) == 128 + number
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_the_class_ladder_is_measured_from_the_finest_cell_of_any_epoch(tmp_path, monkeypatch):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.mpasphys.lts_v842 import _reference_spacing

    epochs = []
    for name, lengths in (("base", [0.02, 0.018]), ("fine", [0.02, 0.008]), ("metres", [90000.0, 60000.0])):
        epochs.append(dict(grid=str(tmp_path / f"{name}.nc")))
        with netCDF4.Dataset(epochs[-1]["grid"], "w") as ds:
            ds.createDimension("nEdges", 2)
            ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = lengths
    assert refine_run.reference_spacing(epochs) == pytest.approx(0.008 * 6371229.0)
    monkeypatch.delenv("WOOF_HEX_LTS_REFERENCE_SPACING_M", raising=False)
    assert _reference_spacing() is None
    monkeypatch.setenv("WOOF_HEX_LTS_REFERENCE_SPACING_M", "50500.0")
    assert _reference_spacing() == 50500.0


def test_the_next_epoch_s_classes_are_predicted_on_the_run_s_ladder(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from woof.hex import fullstep_lts_admission
    from woof.hex.mpasphys.moving_lts_prepare_v842 import predict

    seen = {}

    def admit(*a, **words):
        seen.update(words)
        return np.ones(1, int), {}

    monkeypatch.setattr(fullstep_lts_admission, "admit_mesh_rates", admit)
    monkeypatch.setenv("WOOF_HEX_LTS_REFERENCE_SPACING_M", "50500.0")
    layout = NS(configs=dict(config_dt=90, config_number_of_sub_steps=2))
    mesh = NS(arrays={}, variable_dimensions={})
    assert predict(NS(fullstep_lts_mode="active"), layout, None, (mesh, NS(vertical_grid=None), None, None, None, None, None)) is None
    assert seen["reference_spacing_m"] == 50500.0


def test_an_adaptive_step_replaces_the_time_step_classes(prepared, monkeypatch):
    go, out = prepared
    with pytest.raises(AmrRefusal, match="adaptive clock"):
        go("plain", forecast_args=["--adaptive-timestep=on"], seal_hours=1)
    monkeypatch.undo()   # the real command
    member = dict(mesh="m", grid="g", static="s", init="i", dt_seconds=90.0)
    monkeypatch.setattr("woof.hex.moving_case.resolve_physics", lambda case, extra, source=None: list(extra))
    words = [moving_run.segment_command({"start_time": "t"}, member, out, 1.0, 30.0, init_source="x",
                                        extra=["--adaptive-timestep", "on"], lts=lts) for lts in (True, False)]
    words = [[str(w) for w in argv] for argv in words]
    assert [argv[argv.index("--dt") + 1] for argv in words] == ["90.0", "row"]
    assert ["--fullstep-local-timestep" in argv for argv in words] == [True, False]


@pytest.mark.parametrize("args, adaptive", [
    ([], False), (["--adaptive-timestep", "on"], True), (["--adaptive-timestep=tropical"], True),
    (["--adaptive-timestep=on", "--adaptive-timestep", "off"], False), (["--adaptive-target-cfl", "1"], False)])
def test_the_adaptive_step_is_read_from_the_forecast_options(args, adaptive):
    assert refine_run._adaptive(args) is adaptive


def test_an_adaptive_run_needs_one_nominal_step(tmp_path):
    case, namelist = dict(dt_seconds=90), tmp_path / "namelist.atmosphere"
    refine_run._check_adaptive(case, [], 1800.0)
    with pytest.raises(AmrRefusal, match="whole number"):
        refine_run._check_adaptive(case, [], 600.0)
    for step in (90.0, 120.0):
        namelist.write_text(f"&nhyd_model\n config_dt = {step}\n/\n")
        if step == 90.0:
            refine_run._check_adaptive(case, ["--physics-namelist", str(namelist)], 1800.0)
        else:
            with pytest.raises(AmrRefusal, match="two steps"):
                refine_run._check_adaptive(case, [f"--physics-namelist={namelist}"], 1800.0)
