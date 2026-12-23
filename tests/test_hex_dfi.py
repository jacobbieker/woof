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


def test_backward_selectors_default_to_a_window_centred_on_the_analysis():
    assert dfi.DfiOptions(dfi_opt=2) == dfi.DfiOptions(dfi_opt=2, dfi_bckstop_seconds=-3600, dfi_fwdstop_seconds=3600)
    # TDFI's forward pass starts at the backward window's midpoint (bckstop - bckstop/2)
    assert dfi.DfiOptions(dfi_opt=3) == dfi.DfiOptions(dfi_opt=3, dfi_bckstop_seconds=-3600, dfi_fwdstop_seconds=1800)
    assert dfi.DfiOptions(dfi_opt=3, dfi_bckstop_seconds=-2400).dfi_fwdstop_seconds == 1200
    assert dfi.DfiOptions(dfi_opt=1).dfi_bckstop_seconds == 0
    for selector in (2, 3):
        dfi.validate(dfi.DfiOptions(dfi_opt=selector), dt=300, run_seconds=7200)


@pytest.mark.parametrize("bckstop", [-3600, -3601, -3500, -1200, -60])
def test_forward_start_is_the_rust_lifecycles(bckstop):
    _dfi_runtime_or_skip()
    for selector in (2, 3):
        options = dfi.DfiOptions(dfi_opt=selector, dfi_bckstop_seconds=bckstop, dfi_fwdstop_seconds=3600)
        passes, start = dfi.schedule(options)
        assert start == 0 and passes[1]["start"] == dfi.forward_start(selector, bckstop)
        assert passes[0] == dict(start=0, stop=bckstop, backward=True, filter=True)


@pytest.mark.parametrize("options, message", [
    (dict(dfi_opt=2, dfi_bckstop_seconds=600), "backward stop must precede"),
    (dict(dfi_opt=2, dfi_bckstop_seconds=0), "backward stop must precede"),
    (dict(dfi_opt=3, dfi_bckstop_seconds=-900), "starts at -450 s, which is not a whole number of 300 s steps; "
                                                "TDFI starts it at the backward window's midpoint"),
    (dict(dfi_opt=2, dfi_bckstop_seconds=-1000), "whole number of configured model steps"),
    (dict(dfi_opt=1, dfi_bckstop_seconds=-600), "DFL\\) integrates forward only"),
    (dict(dfi_opt=4), "dfi_opt must be 0"),
])
def test_backward_windows_are_held_to_wrfs_limits_and_whole_steps(options, message):
    with pytest.raises(ValueError, match=message):
        dfi.validate(dfi.DfiOptions(**options), dt=300, run_seconds=7200)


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
    passes, start = dfi.schedule(dfi.DfiOptions(dfi_opt=3, dfi_bckstop_seconds=-2400))
    assert passes == [dict(start=0, stop=-2400, backward=True, filter=True),
                      dict(start=-1200, stop=1200, backward=False, filter=True)]
    assert start == 0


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
    monkeypatch.setattr(backend, "active", lambda: "host")
    assert "runs on CUDA or Metal" in dfi.door_refusal(Namespace(dfi_opt=1))
    monkeypatch.setattr(backend, "active", lambda: "mlx")
    assert dfi.door_refusal(Namespace(dfi_opt=1)) is None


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
    for key in ("dfi_opt", *dfi.CONTROL_KEYS):
        assert getattr(defaults, key) is None
    chosen = parser.parse_args(["--dfi-opt", "1", "--dfi-nfilter", "4", "--dfi-fwdstop-seconds", "1200"])
    assert dfi.DfiOptions.from_arguments(chosen) == dfi.DfiOptions(dfi_opt=1, dfi_nfilter=4,
                                                                    dfi_fwdstop_seconds=1200)
    chosen = parser.parse_args(["--dfi-opt", "3", "--dfi-bckstop-seconds", "-2400"])
    assert dfi.DfiOptions.from_arguments(chosen) == dfi.DfiOptions(dfi_opt=3, dfi_bckstop_seconds=-2400,
                                                                    dfi_fwdstop_seconds=1200)
    with pytest.raises(ValueError, match="--dfi-bckstop-seconds sets a digital-filter control"):
        dfi.DfiOptions.from_arguments(parser.parse_args(["--dfi-bckstop-seconds", "-600"]))


def test_runtime_hooks_do_not_shadow_module_names():
    """The runtime's DFI hooks add no local binding of a module-level name the function reads elsewhere."""
    from woof.hex.mpasphys import runtime_v842 as runtime
    local = set(runtime._run_native_dynamics.__code__.co_varnames)
    assert "splits_mesh" not in local
    assert {"dfi_filter", "dfi_insert", "dfi_backward"} <= local


def test_reversed_inputs_reverse_velocities_coriolis_and_reference_winds_only():
    from types import SimpleNamespace
    from woof.hex.dynamics_v841 import V841ReferenceWindProfiles
    from woof.hex.mesh import Mesh
    state, saved = _host_state(4, time_seconds=0.0)
    rng = np.random.default_rng(4)
    arrays = dict(fEdge=rng.standard_normal(30).astype(np.float32), fVertex=rng.standard_normal(20).astype(np.float32),
                  dcEdge=rng.random(30).astype(np.float32))
    mesh = Mesh.__new__(Mesh)
    mesh.arrays = mesh.variables = dict(arrays)
    profiles = V841ReferenceWindProfiles(u_init=np.arange(4, dtype=np.float32), v_init=np.ones(4, np.float32))
    twin, r_state, r_saved, r_profiles = dfi.reversed_inputs(mesh=mesh, state=state, saved=saved, profiles=profiles)
    for name in ("fEdge", "fVertex"):
        np.testing.assert_array_equal(twin.arrays[name], -arrays[name])
        np.testing.assert_array_equal(mesh.arrays[name], arrays[name])  # the run's own mesh is left as it was
    assert twin.variables is twin.arrays and twin.arrays["dcEdge"] is mesh.arrays["dcEdge"]
    for name in dfi.STATE_FIELDS:
        sign = -1 if name in dfi.REVERSED_STATE else 1
        np.testing.assert_array_equal(getattr(r_state, name), sign * getattr(state, name))
    for name in dfi.SAVED_FIELDS:
        sign = -1 if name in dfi.REVERSED_SAVED else 1
        np.testing.assert_array_equal(getattr(r_saved, name), sign * getattr(saved, name))
    np.testing.assert_array_equal(r_profiles.u_init, -profiles.u_init)
    np.testing.assert_array_equal(r_profiles.v_init, -profiles.v_init)
    # Reversing twice is the identity, word for word.
    back = dfi.reversed_inputs(mesh=twin, state=r_state, saved=r_saved, profiles=r_profiles)
    assert all(np.array_equal(getattr(back[1], n).view(np.uint32), getattr(state, n).view(np.uint32))
               for n in ("rho_u", "rho_w"))
    no_f = Mesh.__new__(Mesh)
    no_f.arrays = no_f.variables = dict(dcEdge=arrays["dcEdge"])
    with pytest.raises(ValueError, match="lacks fEdge or fVertex"):
        dfi.reversed_mesh(no_f)
    leg = dfi.BackwardLeg(dfi.DfiOptions(dfi_opt=2), Path("."))
    with pytest.raises(ValueError, match="global mesh"):
        leg.reverse(mesh=mesh, state=state, saved=saved, profiles=profiles, limited_area=True, resumed=False,
                    execution=None)
    with pytest.raises(ValueError, match="fresh analysis"):
        leg.reverse(mesh=mesh, state=state, saved=saved, profiles=profiles, limited_area=False, resumed=True,
                    execution=None)
    with pytest.raises(ValueError, match="runs dfi_opt = 2"):
        dfi.BackwardLeg(dfi.DfiOptions(dfi_opt=1), Path("."))
    assert SimpleNamespace  # keeps the import used


class _HostCp:
    """NumPy standing in for CuPy in the host tests of the leg drivers."""
    isfinite = staticmethod(np.isfinite)
    asnumpy = staticmethod(np.asarray)


def test_ddfi_backward_leg_steps_the_dycore_alone_and_writes_the_reversed_back_state(tmp_path):
    from dataclasses import dataclass, replace as dc_replace
    from types import SimpleNamespace
    state, saved = _host_state(6, time_seconds=0.0)

    @dataclass
    class _Atmosphere:
        state: object
        saved: object

    calls = []

    class _Dycore:
        cp = _HostCp
        regional_v841 = None
        atmosphere = _Atmosphere(state, saved)

        def _step_device_v841(self, **kwargs):
            calls.append(kwargs)
            s = self.atmosphere.state
            # one "step": the reversed winds grow by one, so the written winds are the analysis's minus the steps
            return SimpleNamespace(atmosphere=_Atmosphere(dc_replace(s, rho_u=s.rho_u + 1, time_seconds=s.time_seconds + 300),
                                                          self.atmosphere.saved))

        def _rebuild_saved_diagnostics(self, candidate):
            return SimpleNamespace(**{n: candidate.state.rho * 0 + k for k, n in enumerate(dfi.SAVED_FIELDS)})

    options = dfi.DfiOptions(dfi_opt=2, dfi_bckstop_seconds=-1200)
    leg = dfi.BackwardLeg(options, tmp_path)
    with pytest.raises(ValueError, match="runs 3 steps, but its window is 4 steps"):
        leg.run(_Dycore(), dt=300, steps=3, scalar_names=["qv"], mesh=None, mass_loading=1)
    dycore = _Dycore()
    assert leg.run(dycore, dt=300, steps=4, scalar_names=["qv"], mesh=None, mass_loading=1) == 0
    assert len(calls) == 4 and all(c == dict(physics_stage_callback=None, physics_post_transport_callback=None,
                                             physics_mass_loading_count=1) for c in calls)
    payload = pickle.loads((tmp_path / dfi.BACKWARD_NAME).read_bytes())
    assert payload["valid_seconds"] == "-1200" and payload["options"]["name"] == "DDFI"
    stepped = state.rho_u
    for _ in range(4):
        stepped = stepped + 1
    np.testing.assert_array_equal(payload["fields"]["rho_u"], -stepped)
    np.testing.assert_array_equal(payload["fields"]["rho_w"], -state.rho_w)
    np.testing.assert_array_equal(payload["fields"]["rho"], state.rho)
    assert leg.receipt()["steps"] == 4

    class _Unstable(_Dycore):
        def _step_device_v841(self, **kwargs):
            s = self.atmosphere.state
            return SimpleNamespace(atmosphere=_Atmosphere(dc_replace(s, rho_theta=s.rho_theta * np.nan), saved))

    with pytest.raises(FloatingPointError, match="backward pass .* non-finite state \\(rho_theta\\) at -300 s"):
        dfi.BackwardLeg(options, tmp_path).run(_Unstable(), dt=300, steps=4, scalar_names=["qv"], mesh=None,
                                               mass_loading=1)


def test_start_insert_replaces_a_fresh_start_from_its_init_at_its_offset_only(tmp_path):
    state, saved = _host_state(7, time_seconds=0.0)
    init_file = tmp_path / "x.init.nc"
    init_file.write_bytes(b"analysis")
    init = dict(path=str(init_file.resolve()), sha256=dfi._sha256(init_file))
    fields = {name: getattr(state, name) + 1 for name in dfi.STATE_FIELDS}
    fields.update({name: getattr(saved, name) + 2 for name in dfi.SAVED_FIELDS})
    path = tmp_path / dfi.BACKWARD_NAME
    dfi._write(path, dict(schema=dfi.SCHEMA, options=dfi.DfiOptions(dfi_opt=3).receipt(), scalar_names=["qv", "qc", "qr"],
                          valid_seconds="-1800", fields=fields, filter={}, checkpoint=None))
    names = ["qv", "qc", "qr"]
    with pytest.raises(ValueError, match="was not formed from the init"):
        dfi.StartInsert(path, init=init, offset_seconds=-1800).apply(state, saved, names=names, init_path=init_file)
    dfi._bind_init(path, init)
    insert = dfi.StartInsert(path, init=init, offset_seconds=-1800)
    new_state, new_saved = insert.apply(state, saved, names=names, init_path=init_file)
    for name in dfi.STATE_FIELDS:
        np.testing.assert_array_equal(getattr(new_state, name), fields[name])
    for name in dfi.SAVED_FIELDS:
        np.testing.assert_array_equal(getattr(new_saved, name), fields[name])
    assert new_state.time_seconds == 0.0 and insert.receipt()["valid_seconds"] == "-1800"
    with pytest.raises(ValueError, match="valid at -1800 s from the analysis, this leg starts at 0 s"):
        dfi.StartInsert(path, init=init, offset_seconds=0).apply(state, saved, names=names, init_path=init_file)
    other = tmp_path / "other.init.nc"
    other.write_bytes(b"analysis")
    with pytest.raises(ValueError, match="starts a run from"):
        insert.apply(state, saved, names=names, init_path=other)
    with pytest.raises(ValueError, match="scalars differ"):
        insert.apply(state, saved, names=["qv"], init_path=init_file)


@pytest.mark.parametrize("key, value, message", [
    ("lbc_dir", Path("lbc"), "no boundary values before it"),
    ("chemistry_config", Path("c.json"), "--chemistry-config"),
    ("init", None, "names none"),
])
def test_door_refuses_backward_selectors_off_a_global_fresh_start(monkeypatch, key, value, message):
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "cuda")
    arguments = Namespace(dfi_opt=2, init=Path("x.init.nc"))
    assert dfi.door_refusal(arguments, dfi.DfiOptions(dfi_opt=2)) is None
    setattr(arguments, key, value)
    assert message in dfi.door_refusal(arguments, dfi.DfiOptions(dfi_opt=2))
    assert dfi.door_refusal(arguments, dfi.DfiOptions(dfi_opt=1)) is None or key == "init"


@pytest.mark.parametrize("selector", [2, 3])
def test_three_legs(monkeypatch, tmp_path, selector):
    """Backward from the analysis, forward over the filter window from the backward result, then the forecast."""
    _dfi_runtime_or_skip()
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "cuda")
    init_file = tmp_path / "x.init.nc"
    init_file.write_bytes(b"analysis")
    calls = []

    def run(arguments, config, text):
        calls.append((arguments, text))
        out = Path(arguments.out)
        out.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            leg = arguments._hex_dfi_backward
            dfi._write(out / dfi.BACKWARD_NAME, dict(schema=dfi.SCHEMA, options={}, scalar_names=["qv"],
                                                    valid_seconds=str(leg.valid_seconds), fields={}, filter={}))
        elif len(calls) == 2:
            dfi._write(out / dfi.FILTERED_NAME, dict(schema=dfi.SCHEMA, options={}, scalar_names=["qv"],
                                                    valid_seconds="0", fields={}, filter=dict(samples=13)))
        return 0

    text = "&nhyd_model\nconfig_start_time='2026-12-20_00:00:00'\n/\n"
    arguments = Namespace(dfi_opt=selector, dfi_bckstop_seconds=-3600, out=tmp_path / "run", hours=6.0, dt="300",
                          checkpoint_hours="3", restart_from=None, receipt="r.json", adaptive_timestep="off",
                          init=init_file, start_time=None)
    assert dfi.run_dfi(arguments, None, text, run) == 0
    (back, back_text), (filt, filt_text), (forecast, forecast_text) = calls
    start = -3600 if selector == 2 else -1800
    assert Path(back.out) == tmp_path / "run" / dfi.BACKWARD_LEG and back.hours == 1.0 and back_text == text
    assert isinstance(back._hex_dfi_backward, dfi.BackwardLeg) and back.checkpoint_hours is None
    assert (back._hex_dfi_backward.filter is not None) == (selector == 3)
    assert back._hex_dfi_backward.valid_seconds == start
    assert Path(filt.out) == tmp_path / "run" / dfi.FILTER_LEG and filt.start_time is None
    from woof.hex.mpasphys.forecast_v842 import namelist_option
    assert namelist_option(filt_text, "nhyd_model", "config_start_time") == (
        "2026-12-19_23:00:00" if selector == 2 else "2026-12-19_23:30:00")
    assert filt.hours == -2 * start / 3600 and filt._hex_dfi_filter.window_seconds == -2 * start
    assert filt._hex_dfi_filter.valid_seconds == 0 and filt._hex_dfi_insert.offset_seconds == start
    assert forecast.out == arguments.out and forecast.hours == 6.0 and forecast.checkpoint_hours == "3"
    assert forecast_text == text and not forecast.dfi_opt and forecast._hex_dfi_insert.offset_seconds == 0
    assert forecast.restart_from is None
    bound = forecast._hex_dfi_insert.payload["init"]
    assert bound == dict(path=str(init_file.resolve()), sha256=dfi._sha256(init_file))
    import json
    receipt = json.loads((tmp_path / "run" / dfi.RECEIPT_NAME).read_text())
    assert receipt["forecast_start_seconds"] == 0 and receipt["options"]["name"] == dfi.SELECTOR_NAMES[selector]
    assert receipt["analysis"] == "2026-12-20_00:00:00"
