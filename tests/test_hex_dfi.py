"""Hex digital filter initialisation (woof.hex.dfi), host side: controls, schedule, legs and the insert.

The filter coefficients and the pass schedule are the WRF route's own (the Rust DFI runtime, word-checked against
compiled WRF share/dfi.F, which is byte-identical in WRF 4.6.1, 4.7.1 and 4.8.1); these tests hold that hex takes
them from there rather than a copy, that WRF's limits on the controls apply, and that the two legs hand the
filtered state to the forecast only for the checkpoint it was filtered for.  No card.
"""
from __future__ import annotations

import pickle
from argparse import Namespace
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
    return dfi_runtime


def test_default_off_and_controls_need_the_selector():
    assert dfi.DfiOptions.from_arguments(Namespace()) is None
    assert dfi.DfiOptions.from_arguments(Namespace(dfi_opt=0)) is None
    with pytest.raises(ValueError, match="--dfi-nfilter"):
        dfi.DfiOptions.from_arguments(Namespace(dfi_opt=None, dfi_nfilter=4))
    options = dfi.DfiOptions.from_arguments(Namespace(dfi_opt=1, dfi_cutoff_seconds=1800))
    assert options == dfi.DfiOptions(dfi_opt=1, dfi_nfilter=7, dfi_cutoff_seconds=1800, dfi_fwdstop_seconds=3600)


@pytest.mark.parametrize("selector", [2, 3])
def test_backward_selectors_are_refused_by_name(selector):
    with pytest.raises(ValueError, match=f"dfi_opt = {selector} .*backward integration"):
        dfi.validate(dfi.DfiOptions(dfi_opt=selector))


@pytest.mark.parametrize("change, message", [
    (dict(dfi_savehydmeteors=1), "dfi_savehydmeteors = 1"),
    (dict(dfi_nfilter=9), "dfi_nfilter must be 0..8"),
    (dict(dfi_cutoff_seconds=0), "dfi_cutoff_seconds must be a positive integer"),
    (dict(dfi_fwdstop_seconds=0), "forward stop must follow the analysis"),
    (dict(dfi_fwdstop_seconds=90), "whole number of configured model steps"),
])
def test_wrf_limits_and_whole_step_midpoint(change, message):
    options = dfi.DfiOptions(dfi_opt=1, **change)
    with pytest.raises(ValueError, match=message):
        dfi.validate(options, dt=60, run_seconds=7200)


def test_the_forecast_start_is_a_whole_step():
    with pytest.raises(ValueError, match="60 s, which is not a whole number of 40 s steps"):
        dfi.validate(dfi.DfiOptions(dfi_opt=1, dfi_fwdstop_seconds=120), dt=40, run_seconds=7200)


def test_window_must_fit_in_the_forecast():
    options = dfi.DfiOptions(dfi_opt=1, dfi_fwdstop_seconds=3600)
    dfi.validate(options, dt=60, run_seconds=3600)
    with pytest.raises(ValueError, match="model end time"):
        dfi.validate(options, dt=60, run_seconds=1800)


def test_schedule_is_the_wrf_routes_lifecycle():
    _dfi_runtime_or_skip()
    passes, start = dfi.schedule(dfi.DfiOptions(dfi_opt=1, dfi_fwdstop_seconds=2400))
    assert passes == [dict(start=0, stop=2400, backward=False, filter=True)]
    assert start == 1200


@pytest.mark.parametrize("nfilter", range(9))
def test_filter_leg_takes_the_wrf_routes_coefficients(monkeypatch, nfilter):
    runtime = _dfi_runtime_or_skip()
    from types import SimpleNamespace
    monkeypatch.setattr(dfi, "_module", lambda strict: SimpleNamespace(get_function=lambda name: name))
    leg = dfi.DflFilter(dfi.DfiOptions(dfi_opt=1, dfi_nfilter=nfilter, dfi_cutoff_seconds=3600), Path("."))
    with pytest.warns() if nfilter == 8 else _no_warning():
        leg.bind(dt=60, steps=60, cp=np)
    expected = runtime.weights(3600, 60.0, 3600, nfilter)
    assert leg.host_weights.dtype == np.float32 and leg.host_weights.size == 61
    np.testing.assert_array_equal(leg.host_weights.view(np.uint32), expected.view(np.uint32))
    assert leg.receipt()["samples_expected"] == 61


class _no_warning:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_bind_refuses_other_step_shapes():
    leg = dfi.DflFilter(dfi.DfiOptions(dfi_opt=1), Path("."))
    with pytest.raises(ValueError, match="one card at a fixed step"):
        leg.bind(dt=60, steps=60, cp=None, adaptive=object())
    with pytest.raises(ValueError, match="one card at a fixed step"):
        leg.bind(dt=60, steps=60, cp=None, execution=object())
    from types import SimpleNamespace
    # a one-card checkpointing run's CyclingExecution divides nothing: it passes the guard
    with pytest.raises(ValueError, match="runs 30 steps"):
        leg.bind(dt=60, steps=30, cp=None, execution=SimpleNamespace(single_card=True))
    with pytest.raises(ValueError, match="runs 30 steps, but its window is 60 steps"):
        leg.bind(dt=60, steps=30, cp=None)


def test_solve_extent_drops_the_garbage_column():
    host = dict(rho=np.zeros((3, 11), np.float32), rho_u=np.zeros((3, 21), np.float32),
                scalars=np.zeros((2, 3, 11), np.float32))
    kept = dfi.solve_extent(host, n_cells=10, n_edges=20)
    assert kept["rho"].shape == (3, 10) and kept["rho_u"].shape == (3, 20) and kept["scalars"].shape == (2, 3, 10)
    with pytest.raises(ValueError, match="padded solve extent"):
        dfi.solve_extent(dict(rho=np.zeros((3, 10), np.float32)), n_cells=10, n_edges=20)


def _host_state(seed, time_seconds=1800.0):
    from woof.hex.driver import DrySavedDiagnostics
    from woof.hex.state import PrognosticState
    rng = np.random.default_rng(seed)
    levels, cells, edges, scalars = 4, 10, 30, 3
    cell = lambda: rng.standard_normal((levels, cells)).astype(np.float32)
    state = PrognosticState(cell(), cell(), rng.standard_normal((levels, edges)).astype(np.float32),
                            rng.standard_normal((levels + 1, cells)).astype(np.float32),
                            rng.random((scalars, levels, cells)).astype(np.float32), time_seconds=time_seconds)
    saved = DrySavedDiagnostics(theta_m=cell(), exner=cell(), density_perturbation=cell(),
                                rho_theta_perturbation=cell(), pressure_perturbation=cell(),
                                normal_velocity=rng.standard_normal((levels, edges)).astype(np.float32),
                                vertical_velocity=rng.standard_normal((levels + 1, cells)).astype(np.float32))
    return state, saved


def _filtered_file(tmp_path, state, saved, *, checkpoint, names=("qv", "qc", "qr")):
    fields = {name: getattr(state, name) + 1 for name in dfi.STATE_FIELDS}
    fields.update({name: getattr(saved, name) + 2 for name in dfi.SAVED_FIELDS})
    payload = dict(schema=dfi.SCHEMA, options=dfi.DfiOptions(dfi_opt=1).receipt(), scalar_names=list(names),
                   valid_seconds="1800", fields=fields, filter={},
                   checkpoint=dict(path=str(checkpoint), sha256=dfi._sha256(checkpoint)))
    path = tmp_path / dfi.FILTERED_NAME
    dfi._write(path, payload)
    return path, fields


def test_insert_replaces_state_for_its_checkpoint_only(tmp_path):
    state, saved = _host_state(1)
    checkpoint = tmp_path / "checkpoint.t00001800.pkl"
    checkpoint.write_bytes(b"carrier")
    path, fields = _filtered_file(tmp_path, state, saved, checkpoint=checkpoint)
    carrier = dict(time_seconds=1800.0)
    names = ["qv", "qc", "qr"]
    new_state, new_saved = dfi.FilteredInsert(path).apply(state, saved, carrier_path=checkpoint, carrier=carrier,
                                                          names=names)
    for name in dfi.STATE_FIELDS:
        np.testing.assert_array_equal(getattr(new_state, name), fields[name])
    for name in dfi.SAVED_FIELDS:
        np.testing.assert_array_equal(getattr(new_saved, name), fields[name])
    assert new_state.time_seconds == state.time_seconds

    other = tmp_path / "other.pkl"
    other.write_bytes(b"another carrier")
    with pytest.raises(ValueError, match="was not filtered for the checkpoint"):
        dfi.FilteredInsert(path).apply(state, saved, carrier_path=other, carrier=carrier, names=names)
    with pytest.raises(ValueError, match="valid at 1800 s, the checkpoint at 3600"):
        dfi.FilteredInsert(path).apply(state, saved, carrier_path=checkpoint, carrier=dict(time_seconds=3600.0),
                                       names=names)
    with pytest.raises(ValueError, match="scalars differ"):
        dfi.FilteredInsert(path).apply(state, saved, carrier_path=checkpoint, carrier=carrier, names=["qv"])
    small, _ = _host_state(2)
    from woof.hex.state import PrognosticState
    small = PrognosticState(small.rho[:, :5], small.rho_theta, small.rho_u, small.rho_w, small.scalars,
                            time_seconds=1800.0)
    with pytest.raises(ValueError, match="filtered rho has shape"):
        dfi.FilteredInsert(path).apply(small, saved, carrier_path=checkpoint, carrier=carrier, names=names)
    (tmp_path / "junk.pkl").write_bytes(pickle.dumps(dict(schema="other")))
    with pytest.raises(ValueError, match="not a hex digital-filter state"):
        dfi.FilteredInsert(tmp_path / "junk.pkl")


@pytest.mark.parametrize("key, value, flag", [
    ("restart_from", Path("x.pkl"), "--restart-from"),
    ("da_analysis", Path("a.nc"), "--da-analysis"),
    ("adaptive_timestep", "wrf", "--adaptive-timestep"),
    ("iau_window_seconds", 3600.0, "--iau-window-seconds"),
    ("samehost_devices", "0,1", "--samehost-devices"),
    ("fullstep_local_timestep", True, "--fullstep-local-timestep"),
])
def test_door_refuses_run_shapes_the_legs_do_not_cover(monkeypatch, key, value, flag):
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "cuda")
    arguments = Namespace(dfi_opt=1, adaptive_timestep="off")
    assert dfi.door_refusal(arguments) is None
    setattr(arguments, key, value)
    assert flag in dfi.door_refusal(arguments)


def test_door_refuses_other_backends(monkeypatch):
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "mlx")
    assert "runs on CUDA" in dfi.door_refusal(Namespace(dfi_opt=1))


def test_two_legs(monkeypatch, tmp_path):
    """The filter leg runs the window with a midpoint checkpoint; the forecast resumes it with the insert."""
    _dfi_runtime_or_skip()
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "cuda")
    state, saved = _host_state(3)
    calls = []

    def run(arguments, config, text):
        calls.append(arguments)
        if len(calls) == 1:
            out = Path(arguments.out)
            out.mkdir(parents=True)
            (out / "checkpoint.t00001800.pkl").write_bytes(b"carrier at the midpoint")
            payload = dict(schema=dfi.SCHEMA, options=dfi.DfiOptions(dfi_opt=1).receipt(), scalar_names=["qv"],
                           valid_seconds="1800", fields={}, filter=dict(samples=61), checkpoint=None)
            dfi._write(out / dfi.FILTERED_NAME, payload)
        return 0

    arguments = Namespace(dfi_opt=1, dfi_nfilter=None, dfi_cutoff_seconds=None, dfi_fwdstop_seconds=None,
                          dfi_savehydmeteors=None, out=tmp_path / "run", hours=6.0, checkpoint_hours=None,
                          restart_from=None, receipt="r.json", adaptive_timestep="off")
    assert dfi.run_dfl(arguments, None, "", run) == 0
    leg, forecast = calls
    assert Path(leg.out) == tmp_path / "run" / dfi.FILTER_LEG
    assert leg.hours == 1.0 and float(leg.checkpoint_hours) == 0.5 and leg.receipt is None
    assert isinstance(leg._hex_dfi_filter, dfi.DflFilter) and not leg.dfi_opt
    assert forecast.out == arguments.out and forecast.hours == 6.0 and forecast.receipt == "r.json"
    assert Path(forecast.restart_from).name == "checkpoint.t00001800.pkl" and not forecast.dfi_opt
    bound = forecast._hex_dfi_insert.payload["checkpoint"]
    assert bound["sha256"] == dfi._sha256(Path(forecast.restart_from))
    import json
    receipt = json.loads((tmp_path / "run" / dfi.RECEIPT_NAME).read_text())
    assert receipt["forecast_start_seconds"] == 1800 and receipt["options"]["name"] == "DFL"
    # The plain run is untouched: no legs, the caller's arguments as given.
    calls.clear()
    plain = Namespace(out=tmp_path / "plain", hours=6.0)
    assert dfi.run_dfl(plain, None, "", run) == 0
    assert calls == [plain]


def test_filter_leg_without_its_checkpoint_stops(monkeypatch, tmp_path):
    _dfi_runtime_or_skip()
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "cuda")
    arguments = Namespace(dfi_opt=1, out=tmp_path, hours=3.0, adaptive_timestep="off")
    with pytest.raises(RuntimeError, match="left 0 checkpoints"):
        dfi.run_dfl(arguments, None, "", lambda *a: 0)


def test_forecast_door_has_the_flags_off_by_default():
    import argparse
    from woof.hex.forecast_door import add_forecast_arguments
    parser = argparse.ArgumentParser()
    add_forecast_arguments(parser)
    defaults = parser.parse_args([])
    for key in ("dfi_opt", "dfi_nfilter", "dfi_cutoff_seconds", "dfi_fwdstop_seconds", "dfi_savehydmeteors"):
        assert getattr(defaults, key) is None
    chosen = parser.parse_args(["--dfi-opt", "1", "--dfi-nfilter", "4", "--dfi-fwdstop-seconds", "1200"])
    assert dfi.DfiOptions.from_arguments(chosen) == dfi.DfiOptions(dfi_opt=1, dfi_nfilter=4,
                                                                    dfi_fwdstop_seconds=1200)


def test_runtime_hooks_do_not_shadow_module_names():
    """The runtime's DFI hooks add no local binding of a module-level name the function reads elsewhere."""
    from woof.hex.mpasphys import runtime_v842 as runtime
    local = set(runtime._run_native_dynamics.__code__.co_varnames)
    assert "splits_mesh" not in local
    assert {"dfi_filter", "dfi_insert"} <= local
