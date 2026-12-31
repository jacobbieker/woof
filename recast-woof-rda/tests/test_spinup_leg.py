"""The 4dvar engine's spin-up leg (fork, ``--spinup-hours H``): a fork background's init valid H hours before the
window, a control forecast from there through the window into ``<out_dir>/spinup``, and the window's background
taken from it by the ``--ctrl-dir`` path.  H defaults to 12 for a fork background in correct mode (0 for upstream's
backgrounds, exact mode, or a background the caller supplies); ``--spinup-hours 0`` keeps the cold start."""
from __future__ import annotations

import datetime as dt
import json
import types
from pathlib import Path
from typing import Optional
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest

from woof_rda import backgrounds, cli
from woof_rda.configs import FORK_RECIPES
from woof_rda.engines.fast import cycle_driver
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import RefusedInputError

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 2, 9, 12, 0, tzinfo=UTC)
T_BEG = T0 - dt.timedelta(minutes=15)


def _write_xtime(p: Path, xt: str) -> None:
    with nc.Dataset(str(p), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("StrLen", 64)
        v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[0, :] = np.array(list(xt.ljust(64)), dtype="S1")


def _receipt(tmp_path: Path, init_xtime: str, **extra) -> Path:
    for n in ("g.nc", "s.nc"):
        (tmp_path / n).write_bytes(b"x")
    lbc = tmp_path / "lbc"
    lbc.mkdir(exist_ok=True)
    _write_xtime(tmp_path / "init.nc", init_xtime)
    with nc.Dataset(str(tmp_path / "init.nc"), "a") as ds:      # the window's step is planned on the mesh's edges
        ds.createDimension("nEdges", 4)
        ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = 3000.0
    rec = tmp_path / "mesh_receipt.json"
    rec.write_text(json.dumps({"mesh_row": "q3.test", "nCells": 1000, "grid_nc": str(tmp_path / "g.nc"),
                               "static_nc": str(tmp_path / "s.nc"), "init_nc": str(tmp_path / "init.nc"),
                               "lbc_dir": str(lbc), "background_source": "ifs", "lbc_source": "ifs", **extra}),
                   encoding="utf-8")
    return rec


def _plan(rec: Path, hours: float, **kw):
    return R.plan_spinup_leg(background=kw.pop("background", "ifs"), mesh_receipt_path=rec, t0_dt=T0,
                             window_minutes=15, spinup_hours=hours, **kw)


def test_check_spinup_start_time():
    start = T_BEG - dt.timedelta(hours=12)
    backgrounds.check_spinup_start_time("ifs", start, start, 12.0, Path("init.nc"))
    backgrounds.check_spinup_start_time("gfs", start + dt.timedelta(seconds=59), start, 12.0, Path("init.nc"))
    with pytest.raises(RefusedInputError, match="not --background rrfs"):
        backgrounds.check_spinup_start_time("rrfs", start, start, 12.0, Path("init.nc"))
    with pytest.raises(RefusedInputError, match="has no xtime"):
        backgrounds.check_spinup_start_time("ifs", None, start, 12.0, Path("init.nc"))
    with pytest.raises(RefusedInputError, match=r"XTIME MISMATCH on spin-up start.*woof hex regional --cycle C"):
        backgrounds.check_spinup_start_time("ifs", T_BEG, start, 12.0, Path("init.nc"))


def test_h0_is_no_plan(tmp_path):
    rec = _receipt(tmp_path, "2026-02-09_11:45:00")
    assert _plan(rec, 0.0) is None and _plan(rec, None) is None
    # H = 0 never reads the receipt, so upstream's backgrounds and the warm path are untouched
    assert _plan(tmp_path / "missing.json", 0.0, background="rrfs", ctrl_dir=tmp_path) is None


def test_the_plan(tmp_path):
    rec = _receipt(tmp_path, "2026-02-08_23:45:00")
    p = _plan(rec, 12.0)
    assert p["start_dt"] == dt.datetime(2026, 2, 8, 23, 45, tzinfo=UTC)
    assert p["hours"] == pytest.approx(12.25) and p["history_every_minutes"] == 15
    assert p["init_nc"] == tmp_path / "init.nc" and p["init_xtime"] == p["start_dt"]


def test_the_refusals(tmp_path):
    rec = _receipt(tmp_path, "2026-02-08_23:45:00")
    with pytest.raises(RefusedInputError, match="not --background hrrr"):
        _plan(rec, 12.0, background="hrrr")
    for kw, flag in (({"ctrl_dir": tmp_path}, "--ctrl-dir"), ({"bg_beg_nc": tmp_path / "b.nc"}, "--bg-beg"),
                     ({"bg_end_nc": tmp_path / "e.nc"}, "--bg-end"),
                     ({"restart_from": tmp_path / "r.pkl"}, "--restart-from")):
        with pytest.raises(RefusedInputError, match=f"drop {flag}"):
            _plan(rec, 12.0, **kw)
    with pytest.raises(RefusedInputError, match="whole number of windows"):
        _plan(rec, 0.1)                                   # 6 minutes: no history lands on the window start
    with pytest.raises(RefusedInputError, match="INVALID --spinup-hours"):
        _plan(rec, -1.0)
    # the init must be valid at t_beg - H: an init in the window is a cold start, not a spin-up
    rec = _receipt(tmp_path, "2026-02-09_11:45:00")
    with pytest.raises(RefusedInputError, match="XTIME MISMATCH on spin-up start"):
        _plan(rec, 12.0)


class _NoopMon:
    def __init__(self, *a, **kw): pass
    def start(self, *a, **kw): pass
    def stop(self): return {"overall_peak_gib": 1.0}


class _Lock:
    events: list = []

    def __init__(self, out_dir, cycle_id): pass
    def acquire(self): _Lock.events.append("acquire")
    def release(self): _Lock.events.append("release")


def _run(tmp_path: Path, rec: Path, spinup_hours: Optional[float], **kw):
    obs = tmp_path / "obs"
    obs.mkdir(exist_ok=True)
    out = tmp_path / "out"
    calls = {"fc": [], "da": []}

    def fake_fc(**k):
        calls["fc"].append(k)
        _Lock.events.append("forecast")
        if "spinup" in k["case_label"]:
            k["out_dir"].mkdir(parents=True, exist_ok=True)
            for t in (T_BEG, T0):
                _write_xtime(k["out_dir"] / f"history.{t:%Y-%m-%d_%H.%M.%S}.nc", t.strftime("%Y-%m-%d_%H:%M:%S"))
        return 42.0

    def fake_da(cmd, **k):
        calls["da"].append(cmd)
        an = out / "an_1200.nc"
        an.write_bytes(b"an")
        (out / "da_receipt.json").write_text(json.dumps({
            "dt_s": 25.0, "n_steps": 36, "n_acoustic_sub_steps": 4, "smooth_switches": True, "write_mode": "direct",
            "update_surface_diagnostics": True, "inner_window_differentiated_physics": [],
            "inner_window_omitted_physics": [], "inner_vs_forecast_physics_note": "", "ptx_verification": {},
            "wengert_hits": 0, "host_snap_spills": 0,
            "stage_times_s": {"obs_load_s": 1.0, "stage1_synoptic_s": 1.0, "stage2_storm_s": 1.0},
            "stage1_summary": None, "stage2_summary": None, "incremental_writeback_stats": {},
            "out_an_nc": str(an), "lbc_dir": str(tmp_path / "lbc")}), encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    _Lock.events = []
    with mock.patch.object(R, "check_fourdvar_vram_upfront", return_value=95.0), \
         mock.patch.object(R, "NvidiaSmiPeakMonitor", _NoopMon), \
         mock.patch.object(R.subprocess, "run", side_effect=fake_da), \
         mock.patch.object(R, "run_gpuwm_hex_forecast", side_effect=fake_fc), \
         mock.patch.object(cycle_driver, "CycleOverlapLock", _Lock):
        receipt = R.run_full_cycle(background="ifs", config_path=FORK_RECIPES[("4dvar", "europe")],
                                   mesh_receipt_path=rec, obs_win_dir=obs, t0_dt=T0, gpu_id=0, out_dir=out,
                                   spinup_hours=spinup_hours, **kw)
    return receipt, calls, out


def _arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_the_spinup_leg_runs_the_control_forecast_and_routes_through_it(tmp_path):
    rec = _receipt(tmp_path, "2026-02-08_23:45:00")
    receipt, calls, out = _run(tmp_path, rec, 12.0, physics_mode="exact")
    spin, free = calls["fc"]
    # the control run: from t_beg - 12 h through the window, a history every window, the free forecast's physics
    assert spin["init_nc"] == tmp_path / "init.nc" and spin["lbc_dir"] == tmp_path / "lbc"
    assert spin["grid_nc"] == tmp_path / "g.nc" and spin["static_nc"] == tmp_path / "s.nc"
    assert spin["start_time_mpas"] == "2026-02-08_23:45:00"
    assert spin["hours"] == pytest.approx(12.25) and spin["history_every_min"] == 15
    assert spin["out_dir"] == out / "spinup"
    assert spin.get("restart_from") is None and spin.get("da_analysis") is None
    for key in ("physics_suite", "physics_mode", "dt_s", "radiation_seconds", "history_codec", "mesh_row",
                "mesh_rows_json"):
        assert spin[key] == free[key], key
    assert free["physics_mode"] == "exact"
    # it runs under the cycle lock, before the analysis
    assert _Lock.events == ["acquire", "forecast", "forecast", "release"]
    # and the window's background is the control run's (the --ctrl-dir path)
    da = calls["da"][0]
    assert _arg(da, "--bg-beg") == str(out / "spinup" / "history.2026-02-09_11.45.00.nc")
    assert _arg(da, "--bg-end") == str(out / "spinup" / "history.2026-02-09_12.00.00.nc")
    assert receipt["spinup_hours"] == 12.0 and receipt["spinup_source"] == "explicit"
    assert receipt["spinup"] == {
        "spinup_hours": 12.0, "spinup_source": "explicit", "init_nc": str(tmp_path / "init.nc"), "init_xtime_utc": "2026-02-08T23:45:00Z",
        "start_utc": "2026-02-08T23:45:00Z", "hours": 12.25, "history_every_minutes": 15,
        "ctrl_dir": str(out / "spinup"), "wall_s": 42.0}
    assert receipt["stage_wall_times_s"]["spinup_forecast_s"] == 42.0


def test_h0_keeps_the_cold_start_routing(tmp_path):
    rec = _receipt(tmp_path, "2026-02-09_11:45:00")
    receipt, calls, out = _run(tmp_path, rec, 0.0)
    assert len(calls["fc"]) == 1 and "spinup" not in calls["fc"][0]["case_label"]
    da = calls["da"][0]
    assert _arg(da, "--bg-beg") == _arg(da, "--bg-end") == str(tmp_path / "init.nc")
    assert "spinup" not in receipt
    assert receipt["spinup_hours"] == 0.0 and receipt["spinup_source"] == "explicit"
    assert "spinup_forecast_s" not in receipt["stage_wall_times_s"]
    assert not (out / "spinup").exists()


def test_a_refused_spinup_takes_no_lock(tmp_path):
    rec = _receipt(tmp_path, "2026-02-09_11:45:00")      # valid in the window, not 12 h before it
    with pytest.raises(RefusedInputError, match="XTIME MISMATCH on spin-up start"):
        _run(tmp_path, rec, 12.0)
    assert _Lock.events == []


def test_the_cli_forwards_spinup_hours(tmp_path):
    kw = {}
    rec = _receipt(tmp_path, "2026-02-08_23:45:00")
    obs = tmp_path / "obs"
    obs.mkdir()
    with mock.patch.object(R, "run_full_cycle", side_effect=lambda **k: kw.update(k) or {}), \
         mock.patch.object(cli, "_refuse_empty_window", lambda *a, **k: None):
        rc = cli.main(["run", "--engine", "4dvar", "--background", "ifs", "--config",
                       FORK_RECIPES[("4dvar", "europe")], "--mesh-receipt", str(rec), "--obs-dir", str(obs),
                       "--start", "2026-02-09T12:00:00Z", "--out-dir", str(tmp_path / "o"), "--skip-forecast",
                       "--spinup-hours", "12"])
    assert rc == 0 and kw["spinup_hours"] == 12.0
    kw.clear()
    with mock.patch.object(R, "run_full_cycle", side_effect=lambda **k: kw.update(k) or {}), \
         mock.patch.object(cli, "_refuse_empty_window", lambda *a, **k: None):
        cli.main(["run", "--engine", "4dvar", "--background", "ifs", "--config", FORK_RECIPES[("4dvar", "europe")],
                  "--mesh-receipt", str(rec), "--obs-dir", str(obs), "--start", "2026-02-09T12:00:00Z",
                  "--out-dir", str(tmp_path / "o"), "--skip-forecast"])
    assert kw["spinup_hours"] is None                     # resolved in run_full_cycle (resolve_spinup_hours)


def test_the_fast_engine_refuses_spinup_hours(capsys):
    assert cli.main(["run", "--engine", "fast", "--spinup-hours", "12", "--out-dir", "o"]) == 3
    assert "UNSUPPORTED FLAG FOR --engine fast: --spinup-hours" in capsys.readouterr().err


def test_the_runner_main_forwards_and_refuses_in_the_da_phase(tmp_path):
    kw = {}
    base = ["--background", "ifs", "--mesh-receipt", str(tmp_path / "r.json"), "--obs-dir", str(tmp_path),
            "--start", "2026-02-09T12:00:00Z", "--out-dir", str(tmp_path / "o")]
    with mock.patch.object(R, "run_full_cycle", side_effect=lambda **k: kw.update(k) or {}):
        assert R.main(base + ["--spinup-hours", "6"]) == 0
    assert kw["spinup_hours"] == 6.0
    with pytest.raises(RefusedInputError, match="--phase full"):
        R.main(base + ["--phase", "da", "--spinup-hours", "6"])


def test_default_spinup_hours():
    assert backgrounds.DEFAULT_SPINUP_HOURS == 12.0
    for bg in backgrounds.FORK_BACKGROUNDS:
        assert backgrounds.default_spinup_hours(bg, "correct") == 12.0
        assert backgrounds.default_spinup_hours(bg, None) == 12.0          # None is correct mode
        assert backgrounds.default_spinup_hours(bg, "exact") == 0.0        # exact reproduces upstream's legs
    for bg in backgrounds.UPSTREAM_BACKGROUNDS:
        assert backgrounds.default_spinup_hours(bg, "correct") == 0.0


def test_resolve_spinup_hours():
    rs = R.resolve_spinup_hours
    assert rs(None, background="ifs", physics_mode="correct") == (12.0, "default")
    assert rs(None, background="gfs", physics_mode="exact") == (0.0, "default")
    assert rs(None, background="rrfs", physics_mode="correct") == (0.0, "default")
    assert rs(0.0, background="ifs", physics_mode="correct") == (0.0, "explicit")        # the opt-out
    assert rs(6.0, background="ifs", physics_mode="exact") == (6.0, "explicit")          # explicit H in exact mode
    # a background the caller supplies suppresses the default (an explicit H still conflicts, plan_spinup_leg)
    for kw in ({"ctrl_dir": Path("c")}, {"bg_beg_nc": Path("b.nc")}, {"bg_end_nc": Path("e.nc")},
               {"restart_from": Path("r.pkl")}):
        assert rs(None, background="ifs", physics_mode="correct", **kw) == (0.0, "default")
        assert rs(12.0, background="ifs", physics_mode="correct", **kw) == (12.0, "explicit")


def test_the_default_spins_up_12_hours(tmp_path):
    rec = _receipt(tmp_path, "2026-02-08_23:45:00")
    receipt, calls, out = _run(tmp_path, rec, None)
    spin = calls["fc"][0]
    assert spin["start_time_mpas"] == "2026-02-08_23:45:00" and spin["hours"] == pytest.approx(12.25)
    assert receipt["spinup_hours"] == 12.0 and receipt["spinup_source"] == "default"
    assert receipt["spinup"]["spinup_source"] == "default"


def test_the_default_refusal_names_the_opt_out(tmp_path):
    rec = _receipt(tmp_path, "2026-02-09_11:45:00")      # an in-window init: yesterday's cold start
    with pytest.raises(RefusedInputError, match=r"by default.*woof hex regional --cycle C.*--spinup-hours 0"):
        _run(tmp_path, rec, None)
    assert _Lock.events == []
    # an explicit H names no opt-out
    with pytest.raises(RefusedInputError) as e:
        _run(tmp_path, rec, 12.0)
    assert "--spinup-hours 0" not in str(e.value)


def test_the_default_is_a_cold_start_in_exact_mode_and_for_upstream(tmp_path):
    rec = _receipt(tmp_path, "2026-02-09_11:45:00")
    receipt, calls, _ = _run(tmp_path, rec, None, physics_mode="exact")
    assert len(calls["fc"]) == 1 and "spinup" not in receipt
    assert receipt["spinup_hours"] == 0.0 and receipt["spinup_source"] == "default"
    da = calls["da"][0]
    assert _arg(da, "--bg-beg") == _arg(da, "--bg-end") == str(tmp_path / "init.nc")
    # explicit H in exact mode is allowed
    rec = _receipt(tmp_path, "2026-02-08_23:45:00")
    receipt, calls, _ = _run(tmp_path, rec, 12.0, physics_mode="exact")
    assert calls["fc"][0]["physics_mode"] == "exact" and receipt["spinup"]["spinup_hours"] == 12.0


def test_a_supplied_background_suppresses_the_default(tmp_path):
    rec = _receipt(tmp_path, "2026-02-09_11:45:00")
    ctrl = tmp_path / "ctrl"
    ctrl.mkdir()
    for t in (T_BEG, T0):
        _write_xtime(ctrl / f"history.{t:%Y-%m-%d_%H.%M.%S}.nc", t.strftime("%Y-%m-%d_%H:%M:%S"))
    receipt, calls, _ = _run(tmp_path, rec, None, ctrl_dir=ctrl)
    assert len(calls["fc"]) == 1 and "spinup" not in receipt and receipt["spinup_hours"] == 0.0
    assert _arg(calls["da"][0], "--bg-beg") == str(ctrl / "history.2026-02-09_11.45.00.nc")
    with pytest.raises(RefusedInputError, match="drop --ctrl-dir"):
        _run(tmp_path, rec, 12.0, ctrl_dir=ctrl)


def test_the_runner_da_phase_and_the_fast_engine_ignore_the_default(tmp_path, capsys):
    # --phase da: the default is 0 there (no refusal reaches the analysis); only an explicit H > 0 is refused
    with pytest.raises(RefusedInputError, match="--phase full"):
        R.main(["--phase", "da", "--mesh-receipt", "r.json", "--obs-dir", str(tmp_path), "--start",
                "2026-02-09T12:00:00Z", "--out-dir", str(tmp_path / "o"), "--spinup-hours", "12"])
    with pytest.raises(Exception) as e:               # no default refusal: it gets as far as the missing --config
        R.main(["--phase", "da", "--mesh-receipt", "r.json", "--obs-dir", str(tmp_path), "--start",
                "2026-02-09T12:00:00Z", "--out-dir", str(tmp_path / "o")])
    assert "spinup" not in str(e.value) and "--config" in str(e.value)
    # the fast engine refuses an explicit value only (0 included), never the default
    assert cli.main(["run", "--engine", "fast", "--spinup-hours", "0", "--out-dir", "o"]) == 3
    assert "--spinup-hours" in capsys.readouterr().err
