"""``woof var --4dvar`` (PR 4D.4): the door's 4D-Var flags and refusals.

Breakage this prevents:

- 3D-Var's (and FGAT's) defaults changing because the 4D-Var flags exist;
- ``--var4d-lbc`` without its end-of-window first guess or output directory, a ``multi_inc``
  stage missing its ``--omb-dir`` or given an outer loop, a window WRFDA refuses (``var4d_bin`` not dividing it, the
  time step not dividing the bin), a first guess off the window's start,
  outer loops (the door has no nonlinear model to rerun) or a device tier
  running instead of being refused by name, before any field is read;
- the bin and time step not reaching ``analyse`` (``Var4D``) or the bundle's
  recipe.

On the tutorial (``WOOF_WRFDA471_FGAT_DIR``) the door runs end to end and its
bundle records the 4D-Var settings.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from woof.cli import build_parser, main

W = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")


def _wrf_file(path: Path, stamp: str, dt: float | None = 360.0) -> Path:
    import netCDF4

    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("DateStrLen", 19)
        nc.START_DATE = stamp
        if dt is not None:
            nc.DT = np.float32(dt)
        t = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        t[0] = np.array(list(stamp), dtype="S1")
    return path


def _files(tmp_path, dt=360.0):
    fgs = [_wrf_file(tmp_path / f"fg0{n}", f"2008-02-05_{11 + n}:00:00", dt) for n in range(1, 8)]
    obs = []
    for n in range(1, 8):
        (tmp_path / f"ob0{n}.ascii").write_text(f"slot {n}\n")
        obs.append(tmp_path / f"ob0{n}.ascii")
    (tmp_path / "be.dat").write_bytes(b"")
    return obs, fgs


def _argv(tmp_path, obs, fgs, *extra, first=None):
    argv = ["var", "--be", str(tmp_path / "be.dat"), "--first-guess", str(first or fgs[0]),
            "--out", str(tmp_path / "out"), *extra]
    for o, f in zip(obs, fgs):
        argv += ["--fgat-obs", str(o), "--fgat-first-guess", str(f)]
    return argv


def test_parser_defaults_leave_3dvar_alone(tmp_path):
    args = build_parser().parse_args(["var", "--be", "be.dat", "--obs", "ob.ascii", "--first-guess", "fg",
                                      "--out", str(tmp_path / "b")])
    assert (args.var4d, args.var4d_bin, args.time_step, args.time_window_min, args.time_window_max,
            args.var4d_press, args.var4d_ph, args.var4d_lbc, args.jcdfi_use, args.multi_inc) == (
        False, None, None, None, None, "wrfda", "zero", False, False, 0)
    from woof.var_cli import _var4d_kwargs

    assert _var4d_kwargs(args) == ({}, None)


def test_var4d_kwargs_from_the_flags(tmp_path):
    from woof.da.var.fourd import IdentityModel
    from woof.var_cli import _var4d_kwargs

    obs, fgs = _files(tmp_path)
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_argv(tmp_path, obs, fgs, "--4dvar", "--tl", "identity")))
    v = kw["var4d"]
    assert kw["time_window"] == W
    assert (v.var4d_bin, v.time_step, v.press, v.ph, v.nl_model) == (3600, 360, "wrfda", "zero", None)
    assert isinstance(v.model, IdentityModel)
    assert recipe == {"time_window": list(W), "var4d_bin": 3600, "time_step": 360, "num_fgat_time": 7,
                      "model": "identity", "press": "wrfda", "ph": "zero"}
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_argv(
        tmp_path, obs, fgs, "--4dvar", "--tl", "identity", "--var4d-bin", "3600", "--time-step", "300",
        "--var4d-press", "dnw",
        "--var4d-ph", "hydrostatic", "--time-window-max", W[1])))
    assert (kw["var4d"].time_step, kw["var4d"].press, kw["var4d"].ph) == (300, "dnw", "hydrostatic")
    assert kw["var4d"].jcdfi is None


def test_var4d_kwargs_jcdfi(tmp_path):
    from woof.da.var.jcdfi import JcDFI
    from woof.var_cli import _var4d_kwargs

    obs, fgs = _files(tmp_path)
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_argv(
        tmp_path, obs, fgs, "--4dvar", "--tl", "identity", "--jcdfi-use", "--jcdfi-penalty", "1000")))
    assert kw["var4d"].jcdfi == JcDFI(use=True, diag=1, penalty=1000.0)
    assert recipe["jcdfi"] == {"use": True, "diag": 1, "penalty": 1000.0, "dfi_nfilter": 7,
                               "dfi_cutoff_seconds": 3600.0, "region": "wrfda"}
    kw, _ = _var4d_kwargs(build_parser().parse_args(_argv(
        tmp_path, obs, fgs, "--4dvar", "--tl", "identity", "--jcdfi-diag", "--dfi-nfilter", "2", "--dfi-cutoff-seconds", "1800")))
    assert kw["var4d"].jcdfi == JcDFI(use=False, diag=1, nfilter=2, cutoff_seconds=1800.0)


@pytest.mark.parametrize("extra, match", [
    (("--4dvar", "--tl", "identity", "--var4d-lbc"), "--var4d-lbc needs --var4d-lbc-first-guess"),
    (("--var4d-lbc",), "--var4d-lbc need --4dvar"),
    (("--var4d-multi-interval",), "--var4d-multi-interval need --4dvar"),
    (("--var4d-adaptive-step",), "--var4d-adaptive-step need --4dvar"),
    (("--4dvar", "--tl", "identity", "--var4d-lbc-end", "wrfda"), "--var4d-lbc-end need --var4d-lbc"),
    (("--jcdfi-use",), "--jcdfi-use need --4dvar"),
    (("--4dvar", "--jcdfi-penalty", "1000"), "--jcdfi-penalty need --jcdfi-use or --jcdfi-diag"),
    (("--4dvar", "--dfi-nfilter", "2", "--dfi-cutoff-seconds", "1800"),
     "--dfi-nfilter, --dfi-cutoff-seconds need --jcdfi-use or --jcdfi-diag"),
    (("--4dvar", "--multi-inc", "2"), "--multi-inc 2 needs --omb-dir"),
    (("--4dvar", "--omb-dir", "omb"), "--omb-dir needs --multi-inc 1 or 2"),
    (("--4dvar", "--multi-inc", "2", "--omb-dir", "/nonexistent-omb"), "is not a directory"),
    (("--4dvar", "--multi-inc", "1", "--omb-dir", "omb"), "drop --be"),
    (("--4dvar", "--multi-inc", "2", "--omb-dir", ".", "--4denvar"), "--multi-inc 2 with --4denvar"),
    (("--var4d-bin", "3600"), "--var4d-bin need --4dvar"),
    (("--time-step", "60", "--var4d-ph", "hydrostatic"), "--time-step, --var4d-ph need --4dvar"),
    (("--4dvar", "--var4d-bin", "5000"), "4DVAR assimilation window must be evenly divisible by var4d_bin"),
    (("--4dvar", "--time-step", "7"), "var4d_bin must be evenly divisible by time_step"),
    (("--4dvar", "--var4d-bin", "1800"), "makes 13 slots"),
    (("--4dvar", "--time-window-min", "2008-02-05_11:00:00"), "not at the window's start"),
    (("--4dvar", "--time-window-max", "2008-02-05 18"), "not YYYY-MM-DD_hh:mm:ss"),
    (("--4dvar", "--max-ext-its", "2"), "--4dvar needs --boundary and --namelist"),
    (("--4dvar",), "--4dvar needs --boundary and --namelist"),
    (("--4dvar", "--tl", "identity", "--nl-model", "window"), "--nl-model window"),
    (("--4dvar", "--nl-model", "window", "--radar-use", "rqv", *("--fgat-radar-obs", "ob.radar") * 7),
     "--radar-cloud-base level1"),
    (("--4dvar", "--trajectory", "forecast"), "drop --fgat-first-guess"),
    (("--tl", "identity"), "--tl need --4dvar"),
    (("--wrfvar-output", "x.nc"), "--wrfvar-output need --4dvar"),
    (("--4dvar", "--tl", "identity", "--scheme", "mu_relax_generation=wrf_471"), "this run has no forecast"),
    (("--4dvar", "--tier", "oracle"), "use --tier reference"),
    (("--4dvar", "--tl", "identity", "--var4d-adaptive-step"), "loop 1 runs no forecast to choose the steps"),
    (("--4dvar", "--var4d-adaptive-step", "--jcdfi-use"), "weights are for equal steps"),
])
def test_door_refuses_by_name_before_reading_fields(tmp_path, capsys, extra, match):
    obs, fgs = _files(tmp_path)
    assert main(_argv(tmp_path, obs, fgs, *extra)) == 2
    assert match in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_var4d_lbc_kwargs_and_refusals(tmp_path, capsys):
    from woof.var_cli import _var4d_kwargs

    obs, fgs = _files(tmp_path)
    lbc = ("--4dvar", "--tl", "identity", "--var4d-lbc", "--var4d-lbc-first-guess", str(fgs[-1]),
           "--var4d-lbc-out", str(tmp_path / "lbc"))
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_argv(tmp_path, obs, fgs, *lbc)))
    assert (kw["var4d"].lbc, kw["var4d"].lbc_first_guess) == (True, fgs[-1])
    assert recipe["var4d_lbc"] == {"first_guess": fgs[-1].name, "end": "total", "wrfbdy": None}
    kw, _ = _var4d_kwargs(build_parser().parse_args(_argv(tmp_path, obs, fgs, *lbc, "--var4d-lbc-end", "wrfda")))
    assert kw["var4d"].lbc_end_increment == "wrfda"
    # fg02 off the window's end, a missing --boundary, an existing output directory
    off = (*lbc[:5], str(fgs[-2]), *lbc[6:])
    assert main(_argv(tmp_path, obs, fgs, *off)) == 2
    assert "not at the window's end" in capsys.readouterr().err
    assert main(_argv(tmp_path, obs, fgs, *lbc, "--boundary", str(tmp_path / "nope"))) == 2
    assert "--boundary" in capsys.readouterr().err
    (tmp_path / "lbc").mkdir()
    assert main(_argv(tmp_path, obs, fgs, *lbc)) == 2
    assert "--var4d-lbc-out" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_door_refusals_that_need_other_inputs(tmp_path, capsys):
    obs, fgs = _files(tmp_path, dt=None)
    assert main(_argv(tmp_path, obs, fgs, "--4dvar")) == 2
    assert "has no DT attribute; give --time-step" in capsys.readouterr().err
    obs, fgs = _files(tmp_path, dt=37.5)
    assert main(_argv(tmp_path, obs, fgs, "--4dvar")) == 2
    assert "give --time-step" in capsys.readouterr().err
    obs, fgs = _files(tmp_path)
    assert main(_argv(tmp_path, [], [], "--4dvar", "--obs", str(obs[0]), first=fgs[0])) == 2
    assert "--4dvar needs the observations per time slot" in capsys.readouterr().err
    # the analysis at the window's start: a mid-window --first-guess is refused
    assert main(_argv(tmp_path, obs, fgs, "--4dvar", "--time-window-min", "2008-02-05_12:00:00",
                      first=fgs[3])) == 2
    assert "not at the window's start" in capsys.readouterr().err


def _forecast_argv(tmp_path, obs, *extra, first):
    (tmp_path / "wrfbdy_d01").write_bytes(b"")
    (tmp_path / "namelist.input").write_text("&domains\n time_step = 360,\n/\n")
    argv = ["var", "--be", str(tmp_path / "be.dat"), "--first-guess", str(first), "--out", str(tmp_path / "out"),
            "--4dvar", "--boundary", str(tmp_path / "wrfbdy_d01"), "--namelist", str(tmp_path / "namelist.input"),
            *extra]
    for o in obs:
        argv += ["--fgat-obs", str(o)]
    return argv


def test_forecast_plan_and_its_refusals(tmp_path, capsys, monkeypatch):
    """The forecast's trajectory (no --fgat-first-guess): the slots' times from the bin, the
    forecast's plan, and what it refuses (no window end, Metal) before anything runs."""
    from woof import backend
    from woof.var_cli import _var4d_kwargs

    from woof import wrf_exact

    monkeypatch.setattr(backend, "active", lambda: "host")
    monkeypatch.setattr(wrf_exact, "DIAGNOSTICS_ENABLED", True)
    obs, fgs = _files(tmp_path)
    assert main(_forecast_argv(tmp_path, obs, first=fgs[0])) == 2
    assert "give --time-window-max or --var4d-bin" in capsys.readouterr().err
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_forecast_argv(
        tmp_path, obs, "--var4d-bin", "3600", "--max-ext-its", "2", "--scheme", "mu_relax_generation=wrf_471",
        first=fgs[0])))
    plan = kw["_forecast"]
    assert kw["time_window"] == W
    assert plan["trajectory"] == "forecast" and plan["steps_per_slot"] == 10
    assert plan["schemes"] == {"mu_relax_generation": "wrf_471"}
    assert plan["slot_times"] == [f"2008-02-05_{12 + n}:00:00" for n in range(7)]
    assert recipe["model"] == "window" and recipe["nonlinear_model"] == "forecast"
    assert recipe["boundary"]["name"] == "wrfbdy_d01" and len(recipe["namelist"]["sha256"]) == 64
    # the FGAT files stay the slots with --trajectory fgat; the forecast is the TL's base
    kw, _ = _var4d_kwargs(build_parser().parse_args(_forecast_argv(
        tmp_path, obs, *[a for f in fgs for a in ("--fgat-first-guess", str(f))], first=fgs[0])))
    assert kw["_forecast"]["trajectory"] == "fgat" and kw["_forecast"]["slot_times"] is None
    for extra, match in ((("--scheme", "nope=1"), "not a scheme generation selector"),
                         (("--scheme", "x"), "give KEY=VALUE")):
        assert main(_forecast_argv(tmp_path, obs, "--var4d-bin", "3600", *extra, first=fgs[0])) == 2
        assert match in capsys.readouterr().err
    assert main(_forecast_argv(tmp_path, obs, "--var4d-bin", "3600", "--ntmax", "50,75", first=fgs[0])) == 2
    assert "--ntmax gives 2 counts for 1 outer loop(s)" in capsys.readouterr().err
    # the window runs in exact mode whole or in the default (fast) mode; a strict run with
    # the diagnosis control off keeps no p' and is refused
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    monkeypatch.setattr(wrf_exact, "DIAGNOSTICS_ENABLED", False)
    assert main(_forecast_argv(tmp_path, obs, "--var4d-bin", "3600", first=fgs[0])) == 2
    assert "WOOF_WRF_EXACT_DIAGNOSTICS=0 keeps no p'" in capsys.readouterr().err
    monkeypatch.setattr(backend, "active", lambda: "mlx")
    assert main(_forecast_argv(tmp_path, obs, "--var4d-bin", "3600", first=fgs[0])) == 2
    assert "WOOF_WRF_EXACT_DIAGNOSTICS=0 keeps no p'" in capsys.readouterr().err   # checked before the rerun
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    # Metal (4D.6.M4 step 1): the whole command reruns in a host-backend child, its status this one's
    import subprocess
    import sys
    import types

    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, env: calls.append((argv, env)) or types.SimpleNamespace(
        returncode=7))
    argv = _forecast_argv(tmp_path, obs, "--var4d-bin", "3600", first=fgs[0])
    assert main(argv) == 7
    assert "rerunning this command in a host-backend child" in capsys.readouterr().out
    assert len(calls) == 1 and calls[0][0] == [sys.executable, "-m", "woof", *argv]
    assert calls[0][1]["WOOF_BACKEND"] == "host"
    kw, _ = _var4d_kwargs(build_parser().parse_args(argv))
    assert kw["_forecast"]["host_child"]
    from woof.var_cli import main as var_main
    assert var_main(build_parser().parse_args(argv)) == 2   # no command line to rerun
    assert "called without one" in capsys.readouterr().err
    assert len(calls) == 1
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("multi", (False, True))
def test_door_hands_the_forecast_to_analyse(tmp_path, capsys, monkeypatch, multi):
    """The door's wiring (fakes for the forecast and the analysis): the forecast's slots are
    ``fgat``, its window model ``var4d.model``, its rerun ``var4d.nl_model`` with outer
    loops; the analysis is written as WRFDA's wrfvar_output and the bundle's notes carry
    each loop's J; the temporary work directory is removed.  ``--var4d-multi-interval``
    reaches the forecast model, the recipe and ``--var4d-lbc-out``'s boundary."""
    import types

    from woof import backend
    from woof.da.var import analysis as A
    from woof.da.var import nlmodel4d as N
    from woof import wrf_exact
    from woof.da.var.minimise import CGResult

    monkeypatch.setattr(backend, "active", lambda: "host")
    monkeypatch.setattr(wrf_exact, "DIAGNOSTICS_ENABLED", True)
    obs, fgs = _files(tmp_path)
    made = {}

    class FakeModel:
        def __init__(self, first_guess, boundary, namelist_text, work, **kw):
            made.update(kw, work=Path(work), namelist=namelist_text)
            Path(work).mkdir(parents=True, exist_ok=True)

        def first(self):
            return types.SimpleNamespace(slots=["s%d" % n for n in range(7)], states=None)

        def window_model(self):
            return "the-window-model"

        def nl_model(self, it, state):
            return None

    seen = {}

    def fake_analyse(be, obs_, fg, **kw):
        seen.update(kw, obs=obs_)
        cg = [CGResult(it=i, xhat=None, j=[10.0 / i, 5.0 / i], g=[2.0, 1.0], iterations=1, j_final=5.0 / i,
                       g_final=1.0, lines=[f" minimize_cg {i:4d}"]) for i in (1, 2)]
        return types.SimpleNamespace(cg=cg, wrf={"T": 1}, nobs=3, timings={"minimise_s": 0.0}, radiance=None,
                                     lbc={"wrf": {}})

    written = {}
    monkeypatch.setattr(N, "ForecastModel", FakeModel)
    monkeypatch.setattr(A, "write_var4d_lbc", lambda *a, **kw: written.update(lbc=kw) or {})
    monkeypatch.setattr(A, "analyse", fake_analyse)
    monkeypatch.setattr(A, "write_analysis_file", lambda fg, wrf, out: written.setdefault("wrfvar", Path(out)))

    def fake_bundle(out, fg, wrf, **kw):
        written["notes"] = kw["notes"]
        written["recipe"] = kw["recipe"]
        return types.SimpleNamespace(manifest={"valid_time": "2008-02-05T12:00:00"}), {}

    monkeypatch.setattr(A, "write_bundle", fake_bundle)
    argv = _forecast_argv(tmp_path, obs, "--var4d-bin", "3600", "--max-ext-its", "2", "--ntmax", "50,75",
                          "--wrfvar-output", str(tmp_path / "wrfvar_output"), "--var4d-lbc",
                          "--var4d-lbc-first-guess", str(fgs[6]), "--var4d-lbc-out", str(tmp_path / "lbc"),
                          *(("--var4d-multi-interval",) if multi else ()), first=fgs[0])
    assert main(argv) == 0, capsys.readouterr().err
    assert made["multi_interval"] is multi and written["lbc"]["end_record"] == ("any" if multi else "first")
    assert written["recipe"]["var4d"].get("multi_interval", False) is multi
    assert seen["fgat"] == ["s%d" % n for n in range(7)] and seen["max_ext_its"] == 2
    assert seen["ntmax"] == [50, 75]
    v = seen["var4d"]
    assert v.model == "the-window-model" and v.nl_model.__func__ is FakeModel.nl_model
    assert (made["nslots"], made["steps_per_slot"], made["time_step"], made["window"], made["nonlinear"]) == (
        7, 10, 360, True, "forecast")
    assert written["wrfvar"] == tmp_path / "wrfvar_output"
    loops = written["notes"]["var"]["var4d"]["outer_loops"]
    assert [(x["it"], x["j_start"], x["j_final"]) for x in loops] == [(1, 10.0, 5.0), (2, 5.0, 2.5)]
    assert "outer_loops" not in written["recipe"]["var4d"]
    assert not made["work"].exists()


def test_door_runs_4dvar_on_the_tutorial(tmp_path, capsys):
    """``woof var --4dvar`` with the FGAT lane's slots as the trajectory (identity TL):
    WRFDA's first CG lines, and the bundle records the 4D-Var settings."""
    d = os.environ.get("WOOF_WRFDA471_FGAT_DIR")
    if not d:
        pytest.skip("WOOF_WRFDA471_FGAT_DIR is not set")
    from conftest import cpu_preprocess_gap, netcdf_bridge_gap, netcdf_writer_gap

    for gap in (netcdf_bridge_gap(), netcdf_writer_gap(), cpu_preprocess_gap("gpuwm_analysis_binary_f64")):
        if gap:
            pytest.skip(gap)
    d = Path(d)
    out = tmp_path / "bundle"
    argv = ["var", "--be", str(d / "be.dat"), "--first-guess", str(d / "fg01"), "--out", str(out), "--ntmax", "2",
            "--4dvar", "--tl", "identity"]
    for n in range(1, 8):
        argv += ["--fgat-obs", str(d / f"ob0{n}.ascii"), "--fgat-first-guess", str(d / f"fg0{n}")]
    assert main(argv) == 0
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith(" minimize_cg ")]
    assert len(lines) == 3
    manifest = json.loads((out / "manifest.json").read_text())
    v4 = manifest["notes"]["var"]["var4d"]
    assert (v4["var4d_bin"], v4["time_step"], v4["num_fgat_time"], v4["model"]) == (3600, 360, 7, "identity")
    assert manifest["valid_time"].startswith("2008-02-05T12") or "12:00" in manifest["valid_time"]


# ------------------------------------------------- the CLI against WRFDA (L1, L0; pb)

STRICT = dict(GPUWM_WRF_EXACT="1", WOOF_WRF_EXACT_DIAGNOSTICS="1", WOOF_WRF_EXACT_ADVECTION="1",
              GPUWM_WRF_EXACT_DIFFUSION="1", GPUWM_WRF_EXACT_BIGSTEP="1")


def _lane_loops(lane: Path) -> int:
    import re

    m = re.search(r"max_ext_its\s*=\s*(\d+)", (lane / "namelist.input").read_text(), re.I)
    return int(m.group(1)) if m else 1


def _cli_lane(lane: Path, tmp_path: Path, loops: int, *extra) -> dict:
    """``woof var --4dvar`` on a ``tools/wrfda_oracle/run_4dvar.sh`` run directory, as a
    child process, from the lane's first guess, boundary file, namelist and per-slot
    observations only: its CG lines, WRFDA's, and the analysis increment against
    WRFDA's ``wrfvar_output`` (tests/_var4d_l1.py's measures)."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import re

    from tests._var4d_l1 import boundary_agreement, cg_lines, increment_agreement
    from woof.da.var.analysis import read_first_guess

    out = tmp_path / "out"
    argv = [sys.executable, "-m", "woof", "var", "--4dvar", "--be", str(lane / "be.dat"),
            "--first-guess", str(lane / "fg"), "--boundary", str(lane / "wrfbdy_d01"),
            "--namelist", str(lane / "namelist.input"), "--out", str(out / "bundle"),
            "--ntmax", "50" if loops == 1 else ",".join(["50"] + ["75"] * (loops - 1)),
            "--max-ext-its", str(loops), "--var4d-bin", "3600", "--check-rh", "0",
            "--log", str(out / "cg.log"), "--wrfvar-output", str(out / "wrfvar_output"),
            "--increment", str(out / "increment.nc"), "--work", str(tmp_path / "work"), *extra]
    for n in range(1, 8):
        argv += ["--fgat-obs", str(lane / f"ob{n:02d}.ascii")]
    # a var4d_lbc lane (run_4dvar.sh VAR4D_LBC=1 UPDATE_BC=...): WRFDA's ana02 is fg02 ("wrfda")
    lbc = re.search(r"var4d_lbc\s*=\s*\.true\.", (lane / "namelist.input").read_text(), re.I) is not None
    if lbc:
        argv += ["--var4d-lbc", "--var4d-lbc-first-guess", str(lane / "fg02"), "--var4d-lbc-out",
                 str(out / "lbc"), "--var4d-lbc-end", "wrfda"]
    backend = os.environ.get("WOOF_TEST_VAR4D_BACKEND", "cuda")
    env = dict(os.environ, WOOF_BACKEND=backend, PYTHONPATH=str(root), **STRICT)
    out.mkdir(parents=True)
    done = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=6 * 3600)
    assert done.returncode == 0, done.stderr[-4000:]
    if backend == "mlx":   # the binary64 window in a host-backend child (plan 4D.6.M4 step 1)
        assert "rerunning this command in a host-backend child" in done.stdout
    fg = read_first_guess(lane / "fg")
    manifest = json.loads((out / "bundle" / "manifest.json").read_text())
    res = {"woof_cg": cg_lines((out / "cg.log").read_text().splitlines()),
           "wrfda_cg": cg_lines((lane / "wrfda.out").read_text(errors="replace").splitlines()),
           "final": increment_agreement(fg, read_first_guess(out / "wrfvar_output").fields,
                                        lane / "wrfvar_output"),
           "notes": manifest["notes"]["var"]["var4d"], "increment": (out / "increment.nc").is_file()}
    if lbc:
        res["boundary"] = boundary_agreement(lane / "wrfbdy_d01", out / "lbc" / "wrfbdy_d01",
                                             lane / "wrfbdy_d01_updated")
    for it in range(1, loops + 1):   # the gate's numbers, for the record (pytest -s)
        w = [r for r in res["woof_cg"] if r[0] == it]
        f = [r for r in res["wrfda_cg"] if r[0] == it]
        if w and f:
            print(f"{lane.name} loop {it}: J0 {w[0][2]:.2f}/{f[0][2]:.2f} |g0| {w[0][3]:.2f}/{f[0][3]:.2f} "
                  f"J {w[-1][2]:.2f}/{f[-1][2]:.2f} lines {len(w)}/{len(f)} (woof/WRFDA)")
    print(f"{lane.name} increment vs WRFDA: " + ", ".join(
        f"{k} corr {v['corr']:.4f} rms {v['rms_ratio']:.3f}" for k, v in res["final"].items() if "corr" in v))
    return res


@pytest.mark.parametrize("kind", ["", "lbc", "ens"])
def test_cli_multi_inc_against_wrfda(tmp_path, kind):
    """``woof var --4dvar --multi-inc 1`` then ``2`` and ``multi_inc bilin`` against WRFDA's
    three stages (``tools/wrfda_oracle/run_multi_inc.sh NAME``, ``WOOF_WRFDA_MULTI_INC_RUN`` =
    ``$W/run/NAME``), to test_var_outer4d.test_multi_inc_against_wrfda's tolerances: here stage 2
    reads woof's own stage-1 files, not WRFDA's.  ``lbc`` / ``ens``: stage 2 with ``var4d_lbc`` /
    the hybrid (``NAME-s2lbc``, ``NAME-s2ens``, the same script)."""
    import re
    import subprocess
    import sys

    import test_var_outer4d as T
    from tests._var4d_l1 import cg_lines, increment_agreement
    from woof.da.var.analysis import read_first_guess

    d = os.environ.get("WOOF_WRFDA_MULTI_INC_RUN")
    if not d:
        pytest.skip("WOOF_WRFDA_MULTI_INC_RUN is not set")
    if os.environ.get("WOOF_TEST_VAR4D_BACKEND") not in ("cuda", "host", "mlx"):
        pytest.skip("the CLI's multi_inc gate runs on CUDA, the host or Metal (WOOF_TEST_VAR4D_BACKEND)")
    prep, s1, s2 = (Path(f"{d}-{x}") for x in ("prep", "s1", f"s2{kind}"))
    if not s2.is_dir():
        pytest.skip(f"no {s2.name} lane (run_multi_inc.sh STAGE2)")
    gen = os.environ.get("WOOF_VAR4D_GENERATION", "wrf_471")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, WOOF_BACKEND=os.environ["WOOF_TEST_VAR4D_BACKEND"], PYTHONPATH=str(root), **STRICT)

    def run(*argv):
        done = subprocess.run([sys.executable, "-m", *argv], capture_output=True, text=True, env=env, timeout=6 * 3600)
        assert done.returncode == 0, done.stderr[-4000:]

    def door(stage, lane, *extra):
        obs = [a for n in range(1, 8) for a in ("--fgat-obs", str(lane / f"ob{n:02d}.ascii"))]
        run("woof", "var", "--4dvar", "--multi-inc", str(stage), "--omb-dir", str(tmp_path / "omb"),
            "--first-guess", str(lane / "fg"), "--boundary", str(lane / "wrfbdy_d01"), "--namelist",
            str(lane / "namelist.input"), "--var4d-bin", "3600", "--time-step",   # the crop keeps the parent's DT
            re.search(r"\btime_step\s*=\s*(\d+)", (lane / "namelist.input").read_text(), re.I).group(1),
            "--nl-model", "window", "--work",
            str(tmp_path / f"work{stage}"), *_generation(gen), *obs, *extra)

    door(1, s1)
    assert sorted(p.name for p in (tmp_path / "omb").iterdir()) == sorted(p.name for p in s1.glob("gts_omb.*"))
    extra = []
    if kind == "lbc":
        extra = ["--var4d-lbc", "--var4d-lbc-first-guess", str(s2 / "fg02"), "--var4d-lbc-out", str(tmp_path / "lbc")]
    elif kind == "ens":
        nml = (s2 / "namelist.input").read_text()
        value = {k: re.search(rf"\b{k}\s*=\s*([\d.]+)", nml, re.I).group(1)
                 for k in ("ensdim_alpha", "je_factor", "alpha_corr_scale", "alpha_vertloc_opt")}
        extra = ["--ep-dir", str(s2 / "ep"), "--ensdim-alpha", value["ensdim_alpha"], "--je-factor",
                 value["je_factor"], "--alpha-corr-scale", value["alpha_corr_scale"], "--alpha-vertloc-opt",
                 value["alpha_vertloc_opt"], "--var4d-hybrid-increment", "wrfda"]
    an = tmp_path / "an_lores"
    door(2, s2, "--be", str(s2 / "be.dat"), "--out", str(tmp_path / "bundle"), "--ntmax", "50", "--check-rh", "0",
         "--log", str(tmp_path / "cg.log"), "--wrfvar-output", str(an), *extra)
    w = cg_lines((tmp_path / "cg.log").read_text().splitlines())
    f = cg_lines((s2 / "wrfda.out").read_text(errors="replace").splitlines())
    fg = read_first_guess(s2 / "fg")
    incs = {"stage2": increment_agreement(fg, read_first_guess(an).fields, s2 / "wrfvar_output")}
    if not kind:
        run("woof.da.var.multi_inc", "bilin", "-fg_lores", str(s2 / "fg"), "-an_lores", str(an), "-fg_hires",
            str(prep / "fg_hires"), "-ns", "3", "-o", str(tmp_path / "an_hires"))
        incs["stage3"] = increment_agreement(read_first_guess(prep / "fg_hires"),
                                             read_first_guess(tmp_path / "an_hires").fields,
                                             prep / "wrfvar_output_hires")
    print(f"multi_inc {kind or 'plain'} {gen}: J0 {w[0][2]:.2f}/{f[0][2]:.2f} |g0| {w[0][3]:.2f}/{f[0][3]:.2f} "
          f"J {w[-1][2]:.2f}/{f[-1][2]:.2f} lines {len(w)}/{len(f)} " + json.dumps(incs))
    assert w[0][2] == pytest.approx(f[0][2], rel=T.MI_J0_RTOL)
    assert w[0][3] == pytest.approx(f[0][3], rel=T.MI_G0_RTOL)
    assert w[-1][2] == pytest.approx(f[-1][2], rel=T.MI_JF_RTOL)
    assert abs(len(w) - len(f)) <= T.MI_ITER_SLACK
    for stage, inc in incs.items():
        for k, r in inc.items():
            bound = T.MI_MASS_CORR[gen] if k in ("MU", "PH", "PSFC") else T.MI_INC_CORR
            assert r["corr"] > bound and abs(r["rms_ratio"] - 1.0) < T.MI_INC_RMS, (stage, k, r)


def _check_cg(res: dict, loops: int, j0, g0, jf, slack) -> None:
    for it in range(1, loops + 1):
        w = [r for r in res["woof_cg"] if r[0] == it]
        f = [r for r in res["wrfda_cg"] if r[0] == it]
        assert w and f, f"loop {it}: no minimize_cg lines"
        assert w[0][2] == pytest.approx(f[0][2], rel=j0[it - 1])
        assert w[0][3] == pytest.approx(f[0][3], rel=g0[it - 1])
        assert w[-1][2] == pytest.approx(f[-1][2], rel=jf[it - 1])
        assert abs(len(w) - len(f)) <= slack
    loops_noted = res["notes"]["outer_loops"]
    assert [x["it"] for x in loops_noted] == list(range(1, loops + 1))
    assert res["increment"]


def _cli_lane_dir(lane: str, oracle: str) -> Path:
    """The lane's run directory for ``oracle`` (``WOOF_WRFDA481_4DVAR_<LANE>_DIR`` /
    ``WOOF_WRFDA471_4DVAR_<LANE>_DIR``), as test_var_outer4d's lanes; CUDA, the host, or Metal
    (``mlx``: the door reruns the command in a host-backend child, plan 4D.6.M4 step 1)."""
    env = f"WOOF_WRFDA{oracle.replace('.', '')}_4DVAR_{lane}_DIR"
    d = os.environ.get(env)
    if not d:
        pytest.skip(f"{env} is not set")
    if os.environ.get("WOOF_TEST_VAR4D_BACKEND") not in ("cuda", "host", "mlx"):
        pytest.skip(f"the CLI's {lane} gate runs on CUDA, the host or Metal (WOOF_TEST_VAR4D_BACKEND)")
    return Path(d)


def _generation(gen: str) -> tuple:
    return ("--scheme", f"mu_relax_generation={gen}", "--scheme", f"diffusion_generation={gen}")


@pytest.mark.parametrize(("oracle", "generation"), [("4.8.1", "wrf_481"), ("4.7.1", "wrf_471")])
def test_cli_l1_against_wrfda(tmp_path, oracle, generation):
    """The L1 gate through the door: ``woof var --4dvar --nl-model window`` (the lane's
    adiabatic ``diff_opt 0``, which woof's forecast refuses, runs on the window's own
    binary64 model, as tests/_var4d_l1.py) on ``WOOF_WRFDA481_4DVAR_L1_DIR``
    (``WOOF_WRFDA471_4DVAR_L1_DIR``) with the lane's ``max_ext_its`` (1 or 2), to
    test_l1_two_outer_loops_against_wrfda's tolerances for that oracle
    (test_var_outer4d.L1_*), the window at ``generation`` (``--scheme``)."""
    from test_var_outer4d import L1_G0_RTOL, L1_INC_CORR, L1_ITER_SLACK, L1_J0_RTOL, L1_JF_RTOL

    lane = _cli_lane_dir("L1", oracle)
    loops = _lane_loops(lane)
    res = _cli_lane(lane, tmp_path, loops, "--nl-model", "window", *_generation(generation))
    _check_cg(res, loops, L1_J0_RTOL[oracle], L1_G0_RTOL[oracle], L1_JF_RTOL[oracle], L1_ITER_SLACK)
    for k in ("U", "V", "T", "QVAPOR", "MU", "PH"):
        assert res["final"][k]["corr"] > L1_INC_CORR, (k, res["final"][k])
        assert abs(res["final"][k]["rms_ratio"] - 1.0) < 0.01, (k, res["final"][k])
    for table, stats in res.get("boundary", {}).items():   # a var4d_lbc lane's updated wrfbdy_d01
        assert stats["corr"] > L1_INC_CORR, (table, stats)
        assert abs(stats["rms_ratio"] - 1.0) < 0.01, (table, stats)


@pytest.mark.parametrize(("oracle", "generation"), [("4.8.1", "wrf_481"), ("4.7.1", "wrf_471")])
def test_cli_l0_against_wrfda(tmp_path, oracle, generation):
    """The L0 gate through the door: ``woof var --4dvar`` with woof's full-physics forecast as
    the nonlinear model and the window (WRFPLUS's simplified physics) as the TL/AD, on
    ``WOOF_WRFDA481_4DVAR_L0_DIR`` (``WOOF_WRFDA471_4DVAR_L0_DIR``), forecast and window at
    ``generation``.  Loop 1 to test_l0_tutorial_against_wrfda's tolerances for that oracle;
    a ``max_ext_its 2`` lane (``MAX_EXT_ITS=2 run_4dvar.sh l0``) checks loop 2 to
    L0_LOOP2_* below and the two-loop analysis's increment."""
    from test_var_outer4d import (L0_G0_RTOL, L0_INC_CORR, L0_INC_RMS, L0_ITER_SLACK, L0_J0_RTOL, L0_JF_RTOL,
                                  L0_QV_CORR)

    lane = _cli_lane_dir("L0", oracle)
    loops = _lane_loops(lane)
    if loops > 2:
        pytest.skip("the L0 gate has tolerances for one and two outer loops")
    res = _cli_lane(lane, tmp_path, loops, *_generation(generation))
    j0, g0, jf = (L0_J0_RTOL[oracle],), (L0_G0_RTOL[oracle],), (L0_JF_RTOL[oracle],)
    if loops == 2:
        j0, g0, jf = j0 + (L0_LOOP2_J0_RTOL[oracle],), g0 + (L0_LOOP2_G0_RTOL[oracle],), jf + (L0_LOOP2_JF_RTOL[oracle],)
    _check_cg(res, loops, j0, g0, jf, L0_ITER_SLACK)
    for k in ("U", "V", "T", "MU", "PH"):
        assert res["final"][k]["corr"] > L0_INC_CORR, (k, res["final"][k])
        assert abs(res["final"][k]["rms_ratio"] - 1.0) < L0_INC_RMS, (k, res["final"][k])
    assert res["final"]["QVAPOR"]["corr"] > L0_QV_CORR, res["final"]["QVAPOR"]


#: L0 loop 2 (``max_ext_its 2``; loop 2 starts from woof's own loop-1 analysis, so it
#: inherits loop 1's gap).  Measured on pb CUDA after A0-J0gap (2026-12-10,
#: docs/dev/WRFDA-4DVAR-PLAN.md "4D.6.J0gap"): against WRFDA 4.8.1 (``l0x2-481``, wrf_481)
#: loop 2 J0 4.3e-3, |grad J0| 7.6e-2, final J 3.5e-5, 40 CG lines against 35; against
#: WRFDA 4.7.1 (``a4-l0x2``, wrf_471) 3.4e-3, 5.6e-1, 9.6e-4, 37 against 36.  4.7.1's loop-2
#: |grad J0| (1187.6 against 762.1; 818.0 before the fix) is open (4D.6.J0gap): loop 2's
#: first CG step barely lowers J, yet loop 2 ends 9.6e-4 from WRFDA.  Each bound is about
#: twice its measurement.
L0_LOOP2_J0_RTOL = {"4.7.1": 1e-2, "4.8.1": 1e-2}
L0_LOOP2_G0_RTOL = {"4.7.1": 1.2, "4.8.1": 1.5e-1}
L0_LOOP2_JF_RTOL = {"4.7.1": 2e-3, "4.8.1": 1e-3}


def test_metal_rerun_carries_the_radiances(tmp_path, capsys, monkeypatch):
    """4D-Var radiances on Metal (4D.6.R-d): a missing ``--fgat-radiance-scene`` is refused by the
    Metal parent before anything reruns; with the scenes the whole command line, radiance flags
    included, reruns in the host-backend child (M4 step 1), which reads the scenes and runs CRTM."""
    import subprocess
    import sys
    import types

    from woof import backend, var_cli
    from woof import wrf_exact

    monkeypatch.setattr(backend, "active", lambda: "mlx")
    monkeypatch.setattr(wrf_exact, "DIAGNOSTICS_ENABLED", True)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, env: calls.append((argv, env)) or types.SimpleNamespace(
        returncode=0))
    obs, fgs = _files(tmp_path)
    rad = ("--fgat-radiance-scene", str(tmp_path / "scene"), "--radiance-bands", "6200,7330")
    assert main(_forecast_argv(tmp_path, obs, "--var4d-bin", "3600", *rad, first=fgs[0])) == 2
    assert "does not exist" in capsys.readouterr().err
    assert not calls
    seen = []
    monkeypatch.setattr(var_cli, "_radiance_kwargs", lambda args: seen.append(args.fgat_radiance_scene) or {})
    argv = _forecast_argv(tmp_path, obs, "--var4d-bin", "3600", *rad, first=fgs[0])
    assert main(argv) == 0
    assert "rerunning this command in a host-backend child" in capsys.readouterr().out
    assert seen == [[tmp_path / "scene"]]
    assert len(calls) == 1 and calls[0][0] == [sys.executable, "-m", "woof", *argv]
    assert calls[0][1]["WOOF_BACKEND"] == "host"
