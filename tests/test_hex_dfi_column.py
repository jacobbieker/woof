"""Hex digital filter initialisation on the column route (--physics-suite arwen_*), host side.

The column route runs the same legs as the MPAS suite route (woof.hex.dfi) on its own driver, which the door runs in
this process once per leg: the door hands each leg its pieces through ``dfi.column_leg`` and the legs write beside
--out.  These tests hold the leg shapes, the init copy whose start is the forward filter leg's clock, the swaps the
driver makes, the refusals, and that a run without the filter sees no leg.  No card.
"""
from __future__ import annotations

import json
import pickle
from argparse import Namespace
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from woof.hex import dfi


def _dfi_runtime_or_skip():
    from woof.core import dfi_runtime
    try:
        dfi_runtime.load()
    except (FileNotFoundError, OSError) as error:
        pytest.skip(f"Rust DFI runtime not built: {error}")


def _cuda(monkeypatch):
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "cuda")


def _init(path: Path, start: str = "2026-12-20_00:00:00") -> Path:
    import netCDF4
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as dataset:
        dataset.createDimension("Time", None)
        dataset.createDimension("StrLen", 64)
        dataset.setncattr("config_start_time", start)
        xtime = dataset.createVariable("xtime", "S1", ("Time", "StrLen"))
        row = np.zeros(64, dtype="S1")
        row[:len(start)] = np.frombuffer(start.encode(), dtype="S1")
        xtime[0] = row
        dataset.createDimension("nCells", 3)
        dataset.createVariable("theta", "f4", ("Time", "nCells"))[0] = np.arange(3, dtype=np.float32)
    return path


def _in_process(run):
    """The legs in this process, for the host tests (the door runs each in a child process: run_leg_process)."""
    def run_leg(leg, pieces):
        with dfi.column_leg_scope(pieces):
            return run(leg)
    return run_leg


def _arguments(tmp_path, **extra):
    values = dict(dfi_opt=1, dfi_nfilter=None, dfi_cutoff_seconds=None, dfi_fwdstop_seconds=None,
                  dfi_bckstop_seconds=None, dfi_savehydmeteors=None, dfi_namelist=None, out=tmp_path / "run",
                  scratch=tmp_path / "scratch", hours=6.0, checkpoint_hours=None, restart_from=None,
                  receipt="r.json", adaptive_timestep="off", no_products=False, _door_argv=["--hours", "6"],
                  init=None, start_time=None, physics_suite="arwen_mpas_column")
    values.update(extra)
    return Namespace(**values)


def test_no_run_without_the_filter_sees_a_leg():
    assert dfi.column_leg() is None
    from woof.hex.forecast_door import _writes_frames
    assert _writes_frames()
    leg = dfi.ColumnLeg(backward=object())
    with dfi.column_leg_scope(leg):
        assert dfi.column_leg() is leg and not _writes_frames()
        with pytest.raises(RuntimeError, match="already running"):
            with dfi.column_leg_scope(dfi.ColumnLeg()):
                pass
    assert dfi.column_leg() is None


def test_column_dfl_two_legs(monkeypatch, tmp_path):
    """The window with a midpoint checkpoint beside --out, then the forecast resumes it with the filtered state."""
    _dfi_runtime_or_skip()
    _cuda(monkeypatch)
    calls = []

    def run(arguments):
        leg = dfi.column_leg()
        calls.append((arguments, leg))
        out = Path(arguments.out)
        out.mkdir(parents=True)
        if len(calls) == 1:
            (out / "checkpoint.2026-12-20_00.30.00.pkl").write_bytes(b"carrier at the midpoint")
            payload = dict(schema=dfi.SCHEMA, options=dfi.DfiOptions(dfi_opt=1).receipt(), scalar_names=["qv"],
                           valid_seconds="1800", fields={}, filter=dict(samples=13), checkpoint=None)
            dfi._write(out / dfi.FILTERED_NAME, payload)
        return 0

    arguments = _arguments(tmp_path, checkpoint_hours="3")
    assert dfi.run_column_dfi(arguments, run, _in_process(run)) == 0
    (leg, leg_pieces), (forecast, forecast_pieces) = calls
    legs = Path(str((tmp_path / "run").absolute()) + dfi.COLUMN_LEGS_SUFFIX)
    assert Path(leg.out) == legs / dfi.FILTER_LEG and leg.scratch is None and leg.no_products
    assert leg.hours == 1.0 and float(leg.checkpoint_hours) == 0.5 and leg.receipt is None
    assert leg._door_argv is None and leg.dfi_opt is None and leg.restart_from is None
    assert isinstance(leg_pieces.filter, dfi.DflFilter) and leg_pieces.insert is None and leg_pieces.writes_frames
    assert forecast.out == arguments.out and forecast.scratch == arguments.scratch and forecast.hours == 6.0
    assert forecast.checkpoint_hours == "3" and forecast.receipt == "r.json" and forecast.dfi_opt is None
    assert Path(forecast.restart_from).name == "checkpoint.2026-12-20_00.30.00.pkl"
    assert isinstance(forecast_pieces.insert, dfi.FilteredInsert) and forecast_pieces.filter is None
    bound = forecast_pieces.insert.payload["checkpoint"]
    assert bound["sha256"] == dfi._sha256(Path(forecast.restart_from))
    receipt = json.loads((tmp_path / "run" / dfi.RECEIPT_NAME).read_text())
    assert receipt["route"] == "column" and receipt["forecast_start_seconds"] == 1800
    assert receipt["legs"] == str(legs) and any("surface reset" in d for d in receipt["differences_from_wrf"])
    assert dfi.column_leg() is None
    # A second run into the same --out finds its legs' folder taken.
    with pytest.raises(ValueError, match="exists: the column route's digital-filter legs write there"):
        dfi.run_column_dfi(_arguments(tmp_path), run, _in_process(run))


def test_column_run_without_the_selector_is_the_plain_run(tmp_path):
    calls = []
    arguments = _arguments(tmp_path, dfi_opt=None)
    assert dfi.run_column_dfi(arguments, lambda a: calls.append((a, dfi.column_leg())) or 0) == 0
    (plain, leg), = calls
    assert leg is None and plain.out == arguments.out and plain.hours == 6.0
    assert not Path(str((tmp_path / "run").absolute()) + dfi.COLUMN_LEGS_SUFFIX).exists()


@pytest.mark.parametrize("selector", [2, 3])
def test_column_three_legs(monkeypatch, tmp_path, selector):
    """Backward (no frames) from the analysis, forward from an init copy started at the backward result, then the
    forecast from the analysis."""
    _dfi_runtime_or_skip()
    _cuda(monkeypatch)
    init_file = _init(tmp_path / "x.init.nc")
    calls = []

    def run(arguments):
        leg = dfi.column_leg()
        calls.append((arguments, leg))
        out = Path(arguments.out)
        out.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            dfi._write(out / dfi.BACKWARD_NAME, dict(schema=dfi.SCHEMA, options={}, scalar_names=["qv"],
                                                    valid_seconds=str(leg.backward.valid_seconds), fields={},
                                                    filter={}))
        elif len(calls) == 2:
            dfi._write(out / dfi.FILTERED_NAME, dict(schema=dfi.SCHEMA, options={}, scalar_names=["qv"],
                                                    valid_seconds="0", fields={}, filter=dict(samples=13)))
        return 0

    arguments = _arguments(tmp_path, dfi_opt=selector, dfi_bckstop_seconds=-3600, init=init_file)
    assert dfi.run_column_dfi(arguments, run, _in_process(run)) == 0
    (back, back_leg), (filt, filt_leg), (forecast, forecast_leg) = calls
    start = -3600 if selector == 2 else -1800
    legs = Path(str((tmp_path / "run").absolute()) + dfi.COLUMN_LEGS_SUFFIX)
    assert Path(back.out) == legs / dfi.BACKWARD_LEG and back.hours == 1.0 and back.init == init_file
    assert isinstance(back_leg.backward, dfi.BackwardLeg) and not back_leg.writes_frames
    assert (back_leg.backward.filter is not None) == (selector == 3) and back_leg.backward.valid_seconds == start
    assert Path(filt.out) == legs / dfi.FILTER_LEG and filt.start_time is None
    assert filt.hours == -2 * start / 3600 and filt_leg.filter.window_seconds == -2 * start
    assert filt_leg.filter.valid_seconds == 0 and filt_leg.insert.offset_seconds == start
    # The forward leg's clock: the init copy starts at the backward result's valid time; nothing else changes.
    shifted = Path(filt.init)
    assert shifted.parent == legs and shifted != init_file
    expected = "2026-12-19_23:00:00" if selector == 2 else "2026-12-19_23:30:00"
    assert dfi.column_analysis_start(shifted).strftime("%Y-%m-%d_%H:%M:%S") == expected
    import netCDF4
    with netCDF4.Dataset(shifted) as a, netCDF4.Dataset(init_file) as b:
        assert str(netCDF4.chartostring(a["xtime"][0])).strip() == expected
        np.testing.assert_array_equal(a["theta"][:], b["theta"][:])
    assert forecast.out == arguments.out and forecast.init == init_file and forecast.dfi_opt is None
    assert isinstance(forecast_leg.insert, dfi.StartInsert) and forecast_leg.insert.offset_seconds == 0
    assert forecast_leg.insert.payload["init"] == dict(path=str(init_file.resolve()), sha256=dfi._sha256(init_file))
    receipt = json.loads((tmp_path / "run" / dfi.RECEIPT_NAME).read_text())
    assert receipt["route"] == "column" and receipt["analysis"] == "2026-12-20_00:00:00"
    assert receipt["options"]["name"] == dfi.SELECTOR_NAMES[selector]


@pytest.mark.parametrize("key,value,flag", [
    ("analysis", Path("bundle"), "--analysis"), ("nudging", Path("n.toml"), "--nudging"),
    ("obs_nudging", Path("o.toml"), "--obs-nudging"), ("jedi_background", True, "--jedi-background"),
    ("tc_climate", Path("tc.toml"), "--tc-climate"),
])
def test_column_refuses_run_shapes_its_legs_do_not_take(monkeypatch, tmp_path, key, value, flag):
    _cuda(monkeypatch)
    arguments = _arguments(tmp_path)
    options = dfi.DfiOptions(dfi_opt=1)
    assert dfi.column_refusal(arguments, options) is None
    setattr(arguments, key, value)
    assert flag in dfi.column_refusal(arguments, options)
    with pytest.raises(ValueError, match=flag):
        dfi.run_column_dfi(arguments, lambda a: 0)


def test_column_takes_the_route_wide_refusals(monkeypatch, tmp_path):
    _cuda(monkeypatch)
    with pytest.raises(ValueError, match="runs on one card: --samehost-devices splits the mesh"):
        dfi.run_column_dfi(_arguments(tmp_path, samehost_devices="0,1"), lambda a: 0)
    with pytest.raises(ValueError, match="limited-area run"):
        dfi.run_column_dfi(_arguments(tmp_path, dfi_opt=2, lbc_dir=tmp_path), lambda a: 0)


def test_column_namelist_reads_its_dates_against_the_init(monkeypatch, tmp_path):
    _dfi_runtime_or_skip()
    _cuda(monkeypatch)
    init_file = _init(tmp_path / "x.init.nc")
    namelist = tmp_path / "namelist.input"
    namelist.write_text("&dfi_control\n dfi_opt = 1\n dfi_fwdstop_year = 2026, dfi_fwdstop_month = 12,\n"
                        " dfi_fwdstop_day = 20, dfi_fwdstop_hour = 0, dfi_fwdstop_minute = 40,\n"
                        " dfi_fwdstop_second = 0\n/\n")
    seen = []
    arguments = _arguments(tmp_path, dfi_opt=None, dfi_namelist=namelist, init=init_file)

    def run(leg):
        seen.append(dfi.column_leg())
        raise RuntimeError("stop after the first leg")

    with pytest.raises(RuntimeError, match="stop after the first leg"):
        dfi.run_column_dfi(arguments, run, _in_process(run))
    assert seen[0].filter.options == dfi.DfiOptions(dfi_opt=1, dfi_fwdstop_seconds=2400)
    assert dfi.column_leg() is None
    with pytest.raises(ValueError, match="one source, not two"):
        dfi.run_column_dfi(_arguments(tmp_path, dfi_opt=1, dfi_namelist=namelist, init=init_file), run, _in_process(run))


def _host_state(n=3, time_seconds=1800.0):
    from woof.hex.driver import DrySavedDiagnostics
    from woof.hex.state import PrognosticState
    rng = np.random.default_rng(n)
    cells, edges, levels = n, 3 * n, 2
    state = PrognosticState(rho=rng.random((levels, cells), dtype=np.float32),
                            rho_theta=rng.random((levels, cells), dtype=np.float32),
                            rho_u=rng.random((levels, edges), dtype=np.float32),
                            rho_w=rng.random((levels + 1, cells), dtype=np.float32),
                            scalars=rng.random((1, levels, cells), dtype=np.float32), time_seconds=time_seconds)
    saved = DrySavedDiagnostics(**{name: rng.random((levels + 1 if name == "vertical_velocity" else levels,
                                                     edges if name == "normal_velocity" else cells),
                                                    dtype=np.float32) for name in dfi.SAVED_FIELDS})
    return state, saved


def _payload(state, saved, **extra):
    fields_ = {name: getattr(state, name) + 1 for name in dfi.STATE_FIELDS}
    fields_.update({name: getattr(saved, name) + 2 for name in dfi.SAVED_FIELDS})
    return dict(schema=dfi.SCHEMA, options={}, scalar_names=["qv"], fields=fields_, filter={}, **extra)


def test_column_resume_swaps_the_checkpoint_state_for_the_filtered_one(tmp_path):
    state, saved = _host_state()
    carrier = tmp_path / "checkpoint.pkl"
    carrier.write_bytes(b"midpoint")
    path = tmp_path / dfi.FILTERED_NAME
    dfi._write(path, _payload(state, saved, valid_seconds="1800",
                              checkpoint=dict(path=str(carrier), sha256=dfi._sha256(carrier))))
    leg = dfi.ColumnLeg(insert=dfi.FilteredInsert(path))
    new_state, new_saved = dfi.column_resume(leg, state, saved, checkpoint_path=carrier, names=["qv"])
    np.testing.assert_array_equal(new_state.rho_u, state.rho_u + 1)
    np.testing.assert_array_equal(new_saved.exner, saved.exner + 2)
    assert new_state.time_seconds == 1800.0
    other = tmp_path / "other.pkl"
    other.write_bytes(b"another checkpoint")
    with pytest.raises(ValueError, match="was not filtered for the checkpoint"):
        dfi.column_resume(leg, state, saved, checkpoint_path=other, names=["qv"])
    with pytest.raises(ValueError, match="goes into a fresh start"):
        dfi.column_resume(dfi.ColumnLeg(insert=object()), state, saved, checkpoint_path=carrier, names=["qv"])


def test_column_fresh_start_swaps_the_prepared_state(tmp_path):
    from types import SimpleNamespace
    state, saved = _host_state(time_seconds=0.0)
    init_file = tmp_path / "x.init.nc"
    init_file.write_bytes(b"analysis")
    init = dict(path=str(init_file.resolve()), sha256=dfi._sha256(init_file))
    path = tmp_path / dfi.BACKWARD_NAME
    dfi._write(path, _payload(state, saved, valid_seconds="-1800", init=init))
    prepared = SimpleNamespace(state=state, saved_diagnostics=saved)
    leg = dfi.ColumnLeg(insert=dfi.StartInsert(path, init=init, offset_seconds=-1800))
    new_state, new_saved = dfi.column_fresh_start(leg, prepared, names=["qv"])
    np.testing.assert_array_equal(new_state.rho, state.rho + 1)
    np.testing.assert_array_equal(new_saved.theta_m, saved.theta_m + 2)
    with pytest.raises(ValueError, match="valid at -1800 s from the analysis, this leg starts at 0 s"):
        dfi.column_fresh_start(dfi.ColumnLeg(insert=dfi.StartInsert(path, init=init, offset_seconds=0)), prepared,
                               names=["qv"])
    with pytest.raises(ValueError, match="was not formed from the init"):
        dfi.column_fresh_start(dfi.ColumnLeg(insert=dfi.StartInsert(path, init=dict(init, sha256="0"),
                                                                    offset_seconds=-1800)), prepared, names=["qv"])
    with pytest.raises(ValueError, match="goes into the forecast leg's resume"):
        dfi.column_fresh_start(dfi.ColumnLeg(insert=object()), prepared, names=["qv"])


def test_column_backward_dycore_is_the_column_runs_dycore_settings():
    from woof.hex.config_v841 import V841DryDycoreConfig, V841MpasColumnPhysicsConfig
    from woof.hex.mpasphys.config_v842 import NativeMpasDycoreConfigV842
    column = V841MpasColumnPhysicsConfig(config_dt=300.0, config_number_of_sub_steps=6,
                                         config_time_integration_order=3, config_horiz_mixing="2d_smagorinsky")
    plain = dfi.column_dycore_config(column)
    assert type(plain) is NativeMpasDycoreConfigV842
    for field in fields(V841DryDycoreConfig):
        assert getattr(plain, field.name) == getattr(column, field.name), field.name
    backward, switched = dfi.backward_dycore_config(plain)
    assert backward.config_horiz_mixing == "off" and backward.config_dt == 300.0
    assert switched["config_horiz_mixing"] == ["2d_smagorinsky", "off"] and switched["config_xnutr"] == [0.2, 0.0]


def test_column_driver_hooks_are_read_once_and_add_nothing_without_a_leg():
    """The column driver reads the leg once; every hook is guarded on it (None on every run without the filter)."""
    import inspect
    from woof.hex.drivers import run_cuda_v841_forecast as driver
    source = inspect.getsource(driver.execute_forecast)
    assert source.count("column_leg()") == 1
    for hook in ("column_resume(", "column_fresh_start(", "backward.run_column(", "dfi_filter.bind(",
                 "dfi_filter.sample(step", "dfi_filter.finish("):
        assert source.count(hook) == 1, hook
    assert "if dfi_leg is not None and dfi_leg.insert is not None" in source
    assert "if dfi_leg is not None and dfi_leg.backward is not None" in source


def test_forecast_door_hands_the_column_route_to_the_legs():
    import inspect
    from woof.hex import forecast_door
    source = inspect.getsource(forecast_door._run_forecast)
    assert "run_column_dfi(arguments, _run_column_route)" in source
    assert "runs on the MPAS suite route (the hex default physics) only; drop --dfi-opt" not in source


@pytest.mark.parametrize("key,value,message", [
    ("samehost_devices", "0,1", "runs on one card: --samehost-devices splits the mesh into ranks"),
    ("hosts", ["a", "b"], "runs on one card: --hosts splits the mesh"),
    ("fullstep_local_timestep", True, "one state per step on one clock.*--fullstep-local-timestep advances each"),
    ("local_timestep", True, "one state per step on one clock.*--local-timestep"),
])
def test_ranks_and_local_steps_stay_refused_with_the_reason(monkeypatch, key, value, message):
    _cuda(monkeypatch)
    for selector in (1, 2, 3):
        refusal = dfi.door_refusal(Namespace(**{key: value}), dfi.DfiOptions(dfi_opt=selector))
        assert refusal is not None and __import__("re").search(message, refusal), refusal


def test_moving_region_stays_refused_with_the_reason(monkeypatch):
    _cuda(monkeypatch)
    from woof.hex import fullstep_lts_admission
    monkeypatch.setattr(fullstep_lts_admission, "moving_region_requested", lambda: True)
    assert "a moving region remaps the run onto another mesh" in dfi.door_refusal(Namespace(), dfi.DfiOptions(1))


def test_adaptive_step_composes_with_the_backward_selectors_only(monkeypatch):
    """WRF's DFI holds a fixed step over its window: DDFI's and TDFI's forecast (a fresh start) takes the adaptive
    step; DFL's forecast resumes a fixed-step checkpoint, which no adaptive run resumes, so it is refused."""
    _cuda(monkeypatch)
    adaptive = Namespace(adaptive_timestep="on", init=Path("x.init.nc"))
    assert "--adaptive-timestep with dfi_opt = 1 (DFL)" in dfi.door_refusal(adaptive, dfi.DfiOptions(dfi_opt=1))
    for selector in (2, 3):
        assert dfi.door_refusal(adaptive, dfi.DfiOptions(dfi_opt=selector)) is None
    leg = dfi.fixed_step(Namespace(adaptive_timestep="on", dt=None, adaptive_starting_dt="300"))
    assert leg.adaptive_timestep == "off" and leg.dt == "300"
    leg = dfi.fixed_step(Namespace(adaptive_timestep="on", dt=None, adaptive_starting_dt=None))
    assert leg.adaptive_timestep == "off" and leg.dt is None
    assert not hasattr(dfi.fixed_step(Namespace()), "adaptive_timestep")


@pytest.mark.parametrize("selector", [2, 3])
def test_adaptive_forecast_after_fixed_step_legs_on_both_routes(monkeypatch, tmp_path, selector):
    _dfi_runtime_or_skip()
    _cuda(monkeypatch)
    init_file = _init(tmp_path / "x.init.nc")

    def leg_run(calls):
        def run(arguments, *rest):
            calls.append(arguments)
            out = Path(arguments.out)
            out.mkdir(parents=True, exist_ok=True)
            if len(calls) == 1:
                dfi._write(out / dfi.BACKWARD_NAME, dict(schema=dfi.SCHEMA, options={}, scalar_names=["qv"],
                                                        valid_seconds="0", fields={}, filter={}))
            elif len(calls) == 2:
                dfi._write(out / dfi.FILTERED_NAME, dict(schema=dfi.SCHEMA, options={}, scalar_names=["qv"],
                                                        valid_seconds="0", fields={}, filter=dict(samples=13)))
            return 0
        return run

    column = []
    arguments = _arguments(tmp_path, dfi_opt=selector, dfi_bckstop_seconds=-3600, init=init_file,
                           adaptive_timestep="on", dt=None, adaptive_starting_dt="300")
    assert dfi.run_column_dfi(arguments, leg_run(column), _in_process(leg_run(column))) == 0
    assert [(a.adaptive_timestep, a.dt) for a in column] == [("off", "300"), ("off", "300"), ("on", None)]
    suite = []
    arguments = _arguments(tmp_path / "suite", dfi_opt=selector, dfi_bckstop_seconds=-3600, init=init_file,
                           adaptive_timestep="on", dt=None, adaptive_starting_dt="300")
    (tmp_path / "suite").mkdir()
    text = "&nhyd_model\nconfig_start_time='2026-12-20_00:00:00'\n/\n"
    assert dfi.run_dfi(arguments, None, text, leg_run(suite)) == 0
    assert [(a.adaptive_timestep, a.dt) for a in suite] == [("off", "300"), ("off", "300"), ("on", None)]


def test_a_leg_is_its_own_door_process_with_its_own_flags(tmp_path):
    argv = ["forecast", "--mesh", "x1.2562", "--init", "a.nc", "--dt", "300", "--hours", "6", "--dfi-opt", "2",
            "--dfi-bckstop-seconds=-3600", "--receipt", "r.json", "--scratch", "s", "--out", "run",
            "--checkpoint-hours", "3", "--no-products", "--physics-suite", "arwen_mpas_column",
            "--history-every-minutes", "180", "--history-from-minutes=120"]
    leg = Namespace(out=tmp_path / "run.dfi" / dfi.FILTER_LEG, hours=1.0, checkpoint_hours="0.5",
                    history_every_minutes=30.0, init=tmp_path / "init.start-1800s.nc", dt="300",
                    adaptive_timestep="off", start_time=None)
    built = dfi.leg_argv(argv, leg)
    assert built[:5] == ["forecast", "--mesh", "x1.2562", "--physics-suite", "arwen_mpas_column"]
    assert built[5:] == ["--out", str(leg.out), "--hours", "1.0", "--no-products", "--history-every-minutes",
                         "30.0", "--checkpoint-hours", "0.5", "--init", str(leg.init), "--dt", "300",
                         "--adaptive-timestep", "off"]
    # argparse abbreviations name the same options, so the leg drops them too (a kept "--dfi-op 2" would start
    # the filter again in the child).
    abbreviated = ["forecast", "--mesh", "x1.2562", "--dfi-op", "2", "--hou", "6", "--ou", "run", "--dfi-bck=-600"]
    assert dfi.leg_argv(abbreviated, leg)[:3] == ["forecast", "--mesh", "x1.2562"]
    assert "--dfi-op" not in dfi.leg_argv(abbreviated, leg) and "2" not in dfi.leg_argv(abbreviated, leg)[:4]
    with pytest.raises(ValueError, match="child processes of the door's command line"):
        dfi.leg_argv(None, leg)


def test_legs_take_their_own_history_cadence(tmp_path):
    leg = dfi._leg_arguments(_arguments(tmp_path, history_every_minutes=180.0, history_from_minutes=120.0),
                             tmp_path / "leg", hours=1.0, checkpoint_hours="0.5")
    assert leg.history_every_minutes == 30.0 and leg.history_from_minutes == 0.0
    leg = dfi._leg_arguments(_arguments(tmp_path), tmp_path / "leg", hours=0.5, checkpoint_hours=None)
    assert leg.history_every_minutes == 30.0


def test_column_refuses_what_its_adaptive_forecast_would_refuse_before_the_legs(monkeypatch, tmp_path):
    _cuda(monkeypatch)
    arguments = _arguments(tmp_path, dfi_opt=2, init=_init(tmp_path / "x.init.nc"), adaptive_timestep="on", dt="300")
    ran = []
    with pytest.raises(ValueError, match="explicit --dt"):
        dfi.run_column_dfi(arguments, ran.append, _in_process(ran.append))
    assert not ran


def test_a_child_process_reads_its_leg_from_the_environment(tmp_path, monkeypatch):
    leg = dfi.ColumnLeg(filter=dfi.DflFilter(dfi.DfiOptions(dfi_opt=1), tmp_path))
    path = tmp_path / "leg.pkl"
    path.write_bytes(pickle.dumps(leg))
    monkeypatch.setattr(dfi, "_COLUMN_LEG", None)
    monkeypatch.setenv(dfi.COLUMN_LEG_ENV, str(path))
    got = dfi.column_leg()
    assert isinstance(got.filter, dfi.DflFilter) and got.filter.options == dfi.DfiOptions(dfi_opt=1)
    assert dfi.column_leg() is got
