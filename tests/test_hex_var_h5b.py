"""woof.hex.var (H5b): ``woof hex var-cycle``, the forecast / 3D-Var / bundle loop.

CPU only, with a stand-in runner that writes what each step would (the leg's mpasout, history
and checkpoint; the var's receipt and bundle).  It checks each step's command line on both routes,
the per-cycle configuration, the refusals, --resume and --prune.  The forecast half of the gate (a
zero-observation cycle continues the free forecast word for word) needs a card and runs as a
forecast comparison, not here.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from woof.hex.var import cycle as vcy

T0 = datetime(2022, 9, 24, 0)


def _nc(path: Path, when: datetime) -> Path:
    from netCDF4 import Dataset

    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("StrLen", 64)
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.array(
            list(when.strftime(vcy.TIME).ljust(64)), dtype="S1")
    return path


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


class FakeRunner:
    """Writes each step's outputs; fails the step named in ``fail``."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def __call__(self, argv, log):
        self.calls.append(list(argv))
        name = log.stem
        if name == self.fail:
            return 1
        out = Path(_flag(argv, "--out"))
        if argv[0] == "forecast":
            hours = float(_flag(argv, "--hours"))
            if "--restart-from" in argv or "--analysis" not in argv:
                start = datetime.strptime(_flag(argv, "--start-time"), vcy.TIME)
            else:
                start = datetime.strptime(json.loads((Path(_flag(argv, "--analysis")) / "valid").read_text()), vcy.TIME)
            end = start + timedelta(hours=hours)
            lead = int((end - start).total_seconds() // 3600)
            _nc(out / f"mpasout.f{lead:03d}.nc", end)
            _nc(out / f"mpasout.f000.nc", start)
            _nc(out / f"history.{end.strftime('%Y-%m-%d_%H.%M.%S')}.nc", end)
            if "--checkpoint-hours" in argv:
                (out / f"checkpoint.f{int(float(_flag(argv, '--checkpoint-hours'))):03d}.pkl").write_bytes(b"c")
            if "--analysis" in argv:
                (out.with_name(out.name + ".analysis-work")).mkdir()
                (out.with_name(out.name + ".analysis-work") / "background.nc").write_bytes(b"b")
        else:
            cfg = yaml.safe_load(Path(argv[1]).read_text())
            out.mkdir(parents=True)
            (out / "receipt.json").write_text(json.dumps({"final": {"j": 1.5, "jo": 1.0, "nobs": 3}}))
            bundle = Path(_flag(argv, "--bundle"))
            bundle.mkdir()
            begin = datetime.fromisoformat(cfg["window"]["begin"].replace("Z", ""))
            end = datetime.fromisoformat(cfg["window"]["end"].replace("Z", ""))
            (bundle / "valid").write_text(json.dumps((begin + (end - begin) / 2).strftime(vcy.TIME)))
        return 0


STDDEV = {"air_temperature": 1.0, "water_vapor_mixing_ratio_wrt_moist_air": 0.001, "eastward_wind": 2.5, "northward_wind": 2.5, "air_pressure_at_surface": 100.0}


@pytest.fixture
def case(tmp_path):
    d = tmp_path / "case"
    d.mkdir()
    for name in ("init.nc", "grid.nc", "static.nc", "nicas.nc", "obs_2022092406.nc4"):
        (d / name).write_bytes(b"x")
    (d / "var.yaml").write_text(yaml.safe_dump({
        "window": {"begin": "2000-01-01T00:00:00Z", "end": "2000-01-01T01:00:00Z"},
        "geometry": "init.nc", "background": "nowhere.nc",
        "covariance": {"kind": "rda", "init": "init.nc", "stddev": STDDEV},
        "observations": [{"name": "Radiosonde", "file": "obs_%Y%m%d%H.nc4",
                          "simulated variables": ["airTemperature"], "obs operator": {"name": "VertInterp"}}]}))
    return d


def _args(case, out, **kw):
    a = dict(config=case / "var.yaml", out=out, route="restart", init=case / "init.nc",
             start_time="2022-09-24_00:00:00", cycles=2, cycle_hours=6.0, mesh="x1.40962", grid=case / "grid.nc",
             static=case / "static.nc", physics_suite=None, mode=None, window_hours=None, iau_window=None,
             history_every_minutes=None, first_leg_hours=None, forecast_args="--no-products", resume=False, prune=False)
    a.update(kw)
    return argparse.Namespace(**a)


def test_restart_route_continues_one_run_from_its_checkpoints(case, tmp_path):
    runner = FakeRunner()
    out = tmp_path / "cyc"
    assert vcy.run_var_cycle(_args(case, out), runner) == 0
    kinds = [c[0] for c in runner.calls]
    assert kinds == ["forecast", "var", "forecast", "var", "forecast"]
    f0, v1, f1, v2, f2 = runner.calls
    assert _flag(f0, "--init") == str(case / "init.nc") and "--restart-from" not in f0
    assert _flag(f0, "--hours") == "6" and _flag(f0, "--checkpoint-hours") == "6"
    assert "--jedi-background" in f0 and "--no-products" in f0
    assert _flag(f0, "--history-every-minutes") == "360"
    for k, f in ((1, f1), (2, f2)):
        assert _flag(f, "--init") == str(case / "init.nc")          # the original run's init and start
        assert _flag(f, "--start-time") == "2022-09-24_00:00:00"
        assert _flag(f, "--hours") == str(6 * (k + 1))              # --hours names the original run's end
        assert _flag(f, "--checkpoint-hours") == str(6 * (k + 1))
        assert _flag(f, "--restart-from") == str(out / f"fc{k - 1:02d}" / f"checkpoint.f{6 * k:03d}.pkl")
        assert _flag(f, "--analysis") == str(out / f"an{k:02d}")
    assert "--iau-window" not in v1 and _flag(v1, "--mesh-id") == "x1.40962" and "--physics-suite" not in v1
    cfg = yaml.safe_load((out / "var01.yaml").read_text())
    assert cfg["background"] == str(out / "fc00" / "mpasout.f006.nc")
    assert cfg["window"] == {"begin": "2022-09-24T03:00:00Z", "end": "2022-09-24T09:00:00Z"}
    receipt = json.loads((out / "var-cycle.json").read_text())
    assert receipt["status"] == "done"
    assert [s["name"] for s in receipt["steps"]] == ["fc00", "var01", "fc01", "var02", "fc02"]
    assert receipt["steps"][1]["final_j"] == 1.5 and receipt["steps"][1]["valid"] == "2022-09-24_06:00:00"


def test_iau_route_cold_starts_each_leg_from_the_bundle(case, tmp_path, monkeypatch):
    made = []

    def fake_init_form(*, init, history, grid, valid_time, out, receipt_path=None):
        made.append((Path(init), Path(history), valid_time))
        Path(out).write_bytes(b"i")
        return {"not_carried": [{"field": "tend"}]}

    from woof.hex.var import initform

    monkeypatch.setattr(initform, "init_form_background", fake_init_form)
    runner = FakeRunner()
    out = tmp_path / "cyc"
    assert vcy.run_var_cycle(_args(case, out, route="iau", iau_window=3600.0), runner) == 0
    f0, v1, f1, v2, f2 = runner.calls
    assert "--checkpoint-hours" not in f0 and _flag(f0, "--hours") == "6"
    for k, f in ((1, f1), (2, f2)):
        assert "--init" not in f and "--start-time" not in f and "--restart-from" not in f
        assert _flag(f, "--analysis") == str(out / f"an{k:02d}") and _flag(f, "--hours") == "6"
    for k, v in ((1, v1), (2, v2)):
        assert _flag(v, "--iau-window") == "3600.0"
        assert _flag(v, "--iau-background") == str(out / f"var{k:02d}.bg.init.nc")
    # each init-form background is built on the init its leg started from
    assert made[0] == (case / "init.nc", out / "fc00" / "history.2022-09-24_06.00.00.nc", T0 + timedelta(hours=6))
    assert made[1][0] == out / "fc01.analysis-work" / "background.nc"
    assert made[1][1] == out / "fc01" / "history.2022-09-24_12.00.00.nc"
    cfg = yaml.safe_load((out / "var02.yaml").read_text())
    assert cfg["background"] == str(out / "fc01" / "mpasout.f006.nc")
    steps = json.loads((out / "var-cycle.json").read_text())["steps"]
    assert [s["name"] for s in steps] == ["fc00", "init-form01", "var01", "fc01", "init-form02", "var02", "fc02"]
    assert steps[1]["not_carried"] == ["tend"]


def test_cycle_config_makes_paths_absolute_and_dates_the_observations(case, tmp_path):
    out = vcy.cycle_config(case / "var.yaml", background=tmp_path / "bg.nc", valid=T0 + timedelta(hours=6),
                           window_hours=2.0, out=tmp_path / "c.yaml")
    cfg = yaml.safe_load(out.read_text())
    assert cfg["geometry"] == str(case / "init.nc")
    assert cfg["covariance"]["init"] == str(case / "init.nc")
    assert cfg["covariance"]["stddev"] == STDDEV
    assert cfg["observations"][0]["file"] == str(case / "obs_2022092406.nc4")
    assert cfg["window"] == {"begin": "2022-09-24T05:00:00Z", "end": "2022-09-24T07:00:00Z"}
    assert cfg["background"] == str(tmp_path / "bg.nc")


def test_a_longer_first_leg_moves_every_lead(case, tmp_path):
    runner = FakeRunner()
    out = tmp_path / "cyc"
    assert vcy.run_var_cycle(_args(case, out, first_leg_hours=24.0, start_time="2022-09-23_06:00:00"), runner) == 0
    f0, v1, f1, v2, f2 = runner.calls
    assert _flag(f0, "--hours") == "24" and _flag(f1, "--hours") == "30" and _flag(f2, "--hours") == "36"
    assert _flag(f1, "--restart-from").endswith("fc00/checkpoint.f024.pkl")
    assert _flag(f2, "--restart-from").endswith("fc01/checkpoint.f030.pkl")
    cfg = yaml.safe_load((out / "var01.yaml").read_text())
    assert cfg["window"]["begin"] == "2022-09-24T03:00:00Z"   # cycle 1 at 2022-09-24_06


@pytest.mark.parametrize("kw, words", [
    (dict(forecast_args="--hours 3"), "--hours"),
    (dict(forecast_args="--hour=3"), "--hour"),            # argparse would expand the abbreviation
    (dict(route="iau", iau_window=600.0, forecast_args="--iau off"), "--iau"),
    (dict(route="iau"), "--iau-window"),
    (dict(route="iau", iau_window=7 * 3600.0), "--iau-window"),
    (dict(iau_window=600.0), "iau route"),
    (dict(cycle_hours=1.5), "whole hours"),
    (dict(first_leg_hours=-1.0), "--first-leg-hours"),
    (dict(history_every_minutes=100.0), "divide"),
    (dict(cycles=0), "at least one"),
    (dict(start_time="2022-09-24"), "--start-time"),
])
def test_refusals(case, tmp_path, kw, words, capsys):
    assert vcy.run_var_cycle(_args(case, tmp_path / "cyc", **kw), FakeRunner()) == 2
    assert words in capsys.readouterr().err


def test_a_used_out_is_refused_and_resume_continues_after_a_failure(case, tmp_path):
    out = tmp_path / "cyc"
    failing = FakeRunner(fail="var02")
    assert vcy.run_var_cycle(_args(case, out), failing) == 2
    assert json.loads((out / "var-cycle.json").read_text())["status"] == "failed"
    assert vcy.run_var_cycle(_args(case, out), FakeRunner()) == 2       # not empty, no --resume
    again = FakeRunner()
    assert vcy.run_var_cycle(_args(case, out, resume=True), again) == 0
    assert [c[0] for c in again.calls] == ["var", "forecast"]           # var02 and fc02 only
    receipt = json.loads((out / "var-cycle.json").read_text())
    assert [s["name"] for s in receipt["steps"] if s["rc"] == 0] == ["fc00", "var01", "fc01", "var02", "fc02"]
    assert vcy.run_var_cycle(_args(case, out, resume=True, cycles=3), FakeRunner()) == 2   # another request
    (case / "var.yaml").write_text((case / "var.yaml").read_text() + "\nmode: exact\n")
    assert vcy.run_var_cycle(_args(case, out, resume=True), FakeRunner()) == 2   # the template changed


def test_prune_keeps_what_the_next_cycle_reads(case, tmp_path):
    out = tmp_path / "cyc"
    assert vcy.run_var_cycle(_args(case, out, prune=True), FakeRunner()) == 0
    assert not list((out / "fc00").glob("checkpoint.*")) and not list((out / "fc01").glob("checkpoint.*"))
    assert (out / "fc02" / "checkpoint.f018.pkl").exists()
    assert not (out / "an01").exists() and not (out / "an02").exists()
    assert (out / "fc00" / "mpasout.f006.nc").exists() and (out / "var01" / "receipt.json").exists()


def test_valid_file_picks_by_valid_time(tmp_path):
    _nc(tmp_path / "mpasout.f000.nc", T0)
    _nc(tmp_path / "mpasout.f006.nc", T0 + timedelta(hours=6))
    assert vcy.valid_file(tmp_path, "mpasout.*.nc", T0 + timedelta(hours=6)).name == "mpasout.f006.nc"
    with pytest.raises(vcy.VarCycleRefusal, match="0 files"):
        vcy.valid_file(tmp_path, "mpasout.*.nc", T0 + timedelta(hours=3))


def test_the_door_is_registered():
    from woof.hex.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert sub.choices["var-cycle"].get_default("handler") is vcy.run_var_cycle
