"""AMR C4: the scripted run's segments against a stand-in forecast."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from woof.hex import moving_case, moving_members, moving_run, refine_prepare, refine_run
from woof.hex.refine_amr import AmrRefusal

FORECAST = r'''
import json, os, sys, time
from pathlib import Path
mode, epoch = sys.argv[1], sys.argv[2]
env = os.environ
control = Path(env["WOOF_HEX_MOVING_CONTROL"]); seg = control.parent
stop = json.loads((control / "stop-request.json").read_text())
(seg / "ran.json").write_text(json.dumps(dict(epoch=epoch, pid=os.getpid(), operator=env.get("WOOF_HEX_MOVING_OPERATOR"),
                                              begin=env.get("WOOF_HEX_MOVING_CHECKPOINT_IN"))))
if mode == "hang": time.sleep(120)
if mode == "fail" and epoch == "epoch-001": sys.exit(1)
if epoch != "epoch-000":
    (seg / "fc").mkdir(); (seg / "fc" / "mpas-lts-receipt.json").write_text(json.dumps(dict(rates=[1, 2])))
boundary = Path(env["WOOF_HEX_MOVING_CHECKPOINT_OUT"])
if mode != "unsealed":
    boundary.write_bytes(b"x")
    at = stop["stop_at_seconds"] - (60 if mode == "early" else 0)
    Path(str(boundary) + ".json").write_text(json.dumps(dict(time_seconds=at)))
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
    epochs = [dict(name=f"epoch-{i:03d}", n_cells=10 + i, grid=f"g{i}.nc", record={"epoch_before": "b"},
                   member=dict(mesh_rows=f"rows{i}.json"), **({"operator": f"op{i}.npz"} if i else {})) for i in range(3)]
    (folder / "epochs.json").write_text(json.dumps(dict(prepared=refine_run.prepared_identity(case, folder),
                                                       epochs=epochs)))
    monkeypatch.setattr(moving_case, "load_case", lambda path: {})
    monkeypatch.setattr(refine_run.rs, "adapt_row_from_patch", lambda record, **words: words)
    monkeypatch.setattr(refine_run.rs, "append", lambda path, row: path.open("a").write(json.dumps(row) + "\n"))
    script = tmp_path / "forecast.py"
    script.write_text(FORECAST)

    def go(mode, case=case, out=tmp_path / "out", **words):
        order = iter(epochs)
        monkeypatch.setattr(moving_run, "segment_command",
                            lambda *a, **k: [sys.executable, "-u", str(script), mode, next(order)["name"]])
        return refine_run.run(case, folder, out, hours=3, log=lambda line: None, **words)

    return go, tmp_path / "out"


def test_each_epoch_resumes_the_one_before_it_and_the_schedule_holds_the_step_that_ran(prepared):
    go, out = prepared
    assert go("plain")["finished"]
    rows = [json.loads((out / f"segment-{i:03d}" / "ran.json").read_text()) for i in range(3)]
    assert [(r["epoch"], r["operator"]) for r in rows] == [
        ("epoch-000", None), ("epoch-001", "op1.npz"), ("epoch-002", "op2.npz")]
    assert rows[0]["begin"] is None and rows[2]["begin"].endswith("segment-001/boundary.pkl")
    adapts = [json.loads(line) for line in (out / "amr-schedule.jsonl").read_text().splitlines()]
    assert [(a["t_adapt_s"], a["macro_step_s"], a["macro_index"]) for a in adapts] == [(3600, 90, 40), (7200, 180, 40)]


@pytest.mark.parametrize("mode, why", [("unsealed", "without sealing"), ("early", "stopped at 3540 s"),
                                       ("fail", r"segment 1 \(epoch-001\): exit 1")])
def test_a_segment_that_did_not_carry_its_state_stops_the_run(prepared, mode, why):
    go, out = prepared
    with pytest.raises(AmrRefusal, match=why):
        go(mode)
    assert "finished" not in json.loads((out / "amr-run.json").read_text())
    with pytest.raises(AmrRefusal, match="already holds a run"):
        go("plain")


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

    def member(path, casedir, name, *a, **k):
        assert not (casedir / f"{name}.init.nc").exists() and not (casedir / f"{name}-init.json").exists()
        (casedir / f"{name}.init.nc").write_text("i")
        (casedir / f"{name}-init.json").write_text("{}")
        built.append(name)
        return dict(init=str(casedir / f"{name}.init.nc"))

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
def test_sigterm_stops_the_forecast_too(tmp_path):
    (tmp_path / "forecast.py").write_text(FORECAST)
    _case(tmp_path)
    driver = textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        from types import SimpleNamespace
        from woof.hex import moving_case, moving_run, refine_run
        root = Path({str(tmp_path)!r})
        case, folder = refine_run.load_case(root / "case.json"), root / "case"
        folder.mkdir()
        epochs = [dict(name=f"epoch-{{i:03d}}", n_cells=1, grid="g", member=dict(mesh_rows="r")) for i in range(3)]
        (folder / "epochs.json").write_text(json.dumps(dict(prepared=refine_run.prepared_identity(case, folder), epochs=epochs)))
        moving_case.load_case = lambda path: {{}}
        moving_run.segment_command = lambda *a, **k: [sys.executable, str(root / "forecast.py"), "hang", "epoch-000"]
        refine_run._run(SimpleNamespace(case=root / "case.json", casedir=folder, out=root / "out", hours=3, device=None,
                                        history_every_minutes=60, forecast_arg=[]))
    """)
    proc = subprocess.Popen([sys.executable, "-c", driver])
    ran, deadline = tmp_path / "out" / "segment-000" / "ran.json", time.monotonic() + 60
    while not (ran.is_file() and ran.read_text().endswith("}")) and time.monotonic() < deadline:
        time.sleep(0.1)
    child = json.loads(ran.read_text())["pid"]
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == 143
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
