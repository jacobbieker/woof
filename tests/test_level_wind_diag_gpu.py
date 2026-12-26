"""Per-level interval-mean wind, GPU tier: the inline kernel and real
dycore steps.  The CPU reference these grade against is
tests/test_level_wind_diag.py.  Tiny domains only (<= 40 x 40 x 30,
<= 60 model seconds).  Runs on CUDA and on the Metal facade.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import interval_diagnostics
from woof.core import level_wind_diag as lw
from woof.io.history_selection import HistorySelection
from woof.io.wrf_output_schema import LEVEL_WIND_MEAN_OUTPUT_FIELDS

pytestmark = pytest.mark.gpu

VOLUMES = LEVEL_WIND_MEAN_OUTPUT_FIELDS[1:]


def _on_cuda() -> bool:
    from woof import backend
    return backend.active() == "cuda"


def _assert_kernel_words(got, want, name):
    """Bit-identical on CUDA (no FMA, IEEE sqrtf, the same operation
    order); the Metal translation's sqrt is not guaranteed correctly
    rounded, so it is graded at a few ulp there."""
    if _on_cuda():
        np.testing.assert_array_equal(got, want, err_msg=name)
    else:
        np.testing.assert_allclose(got, want, rtol=4e-7, atol=1e-6,
                                   err_msg=name)


@requires_gpu
def test_gpu_kernel_matches_the_reference_over_windows_with_a_reset():
    import cupy as cp

    rng = np.random.default_rng(11)
    nz, ny, nx = 30, 40, 37
    host = SimpleNamespace(
        u=np.zeros((nz, ny, nx + 1), np.float32),
        v=np.zeros((nz, ny + 1, nx), np.float32),
        w=np.zeros((nz + 1, ny, nx), np.float32))
    device = SimpleNamespace(u=cp.asarray(host.u), v=cp.asarray(host.v),
                             w=cp.asarray(host.w))
    host_diag = lw.LevelWindMeanDiagnostic(nz=nz, ny=ny, nx=nx)
    dev_diag = lw.LevelWindMeanDiagnostic(
        nz=nz, ny=ny, nx=nx, xp=cp, device_id=int(device.u.device.id))
    # Cold frame: both report the instant.
    for name in VOLUMES:
        _assert_kernel_words(
            cp.asnumpy(dev_diag.history_fields(device)[name]),
            host_diag.history_fields(host)[name], name)
    for window, dts in enumerate(((10.0, 7.5, 12.5, 10.0, 3.0),
                                  (10.0,), (4.0, 4.0, 6.0))):
        for dt in dts:
            for label, mean, sd in (("u", 6.0, 4.0), ("v", -2.0, 4.0),
                                    ("w", 0.0, 1.0)):
                value = rng.normal(mean, sd, getattr(host, label).shape
                                   ).astype(np.float32)
                getattr(host, label)[...] = value
                getattr(device, label)[...] = cp.asarray(value)
            host_diag.on_step(host, dt)
            dev_diag.on_step(device, dt)
        want = host_diag.history_fields(host)
        got = dev_diag.history_fields(device)
        assert float(got["LEVMEAN_WINDOW_S"]) == float(
            want["LEVMEAN_WINDOW_S"]) == sum(dts)
        for name in VOLUMES:
            _assert_kernel_words(cp.asnumpy(got[name]), want[name],
                                 f"window {window}: {name}")
        if len(dts) == 1:
            # A one-step window is that step's instantaneous field.
            u, v, w, s = lw.level_wind_np(host.u, host.v, host.w)
            _assert_kernel_words(cp.asnumpy(got["WSPD_LEVMEAN"]), s, "1-step")
        for diag, state in ((host_diag, host), (dev_diag, device)):
            diag.close_interval(state, valid_time=None, output_dir=None,
                                grid_id=1)


@requires_gpu
def test_gpu_dycore_steps_are_inert_and_the_window_restarts(tmp_path):
    """Real dycore steps on a tiny moist domain: the attached window moves
    no model byte, its means are sane against the stepped states, the
    real writer puts them on bottom_top, and it restarts at each frame."""
    import cupy as cp
    import netCDF4
    from woof.core.dycore import step
    from woof.io.wrfout import WrfoutWriter, state_frame
    from test_mp_spec_zone_ring import _square_moist_state

    def make():
        state, cfg = _square_moist_state(ny=12, nx=14, nz=30, dt=10.0,
                                         open_x=True, open_y=True)
        z = state.height_half()
        shear = (6.0 + 0.004 * z).astype(np.float32)
        state.u[...] = cp.asarray(np.broadcast_to(shear[:, None, None],
                                                  state.u.shape))
        state.v[...] = cp.float32(-1.5)
        return state, cfg

    s_off, cfg = make()
    s_on, _ = make()
    selection = HistorySelection.from_mapping({"level_wind_mean": True})
    diag = lw.attach_level_wind_mean(s_on, selection, nx=cfg.nx, ny=cfg.ny,
                                     grid_id=1)
    assert diag is not None and diag.xp is not np
    instants = []
    for _ in range(3):
        step(s_off, cfg)
        step(s_on, cfg)
        instants.append(lw.level_wind_np(cp.asnumpy(s_on.u),
                                         cp.asnumpy(s_on.v),
                                         cp.asnumpy(s_on.w)))
    fields = interval_diagnostics.history_fields(s_on)
    assert float(fields["LEVMEAN_WINDOW_S"]) == 30.0
    host = {name: cp.asnumpy(fields[name]) for name in VOLUMES}
    for index, name in enumerate(VOLUMES):
        want = np.mean([inst[index].astype(np.float64) for inst in instants],
                       axis=0)
        np.testing.assert_allclose(host[name], want, rtol=1e-5, atol=1e-5,
                                   err_msg=name)
    vector = np.hypot(host["U_LEVMEAN"], host["V_LEVMEAN"])
    assert (host["WSPD_LEVMEAN"] >= vector - 1e-5).all()
    assert float(host["WSPD_LEVMEAN"].min()) > 1.0
    assert np.isfinite(host["W_LEVMEAN"]).all()

    # The frame through the real writer.
    frame = state_frame(s_on, include_diagnostic_pressure=True)
    assert set(LEVEL_WIND_MEAN_OUTPUT_FIELDS) <= set(frame)
    path = tmp_path / "wrfout_d01_levmean"
    with WrfoutWriter(path, nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx,
                      dy=cfg.dy, field_schema=frame, engine="python") as w:
        w.write_frame("2025-01-01_00:00:30", frame)
    with netCDF4.Dataset(path) as ds:
        for name in VOLUMES:
            var = ds.variables[name]
            assert var.dimensions == ("Time", "bottom_top", "south_north",
                                      "west_east")
            np.testing.assert_array_equal(var[0], host[name])
        assert float(ds.variables["LEVMEAN_WINDOW_S"][0]) == 30.0

    interval_diagnostics.close_interval(
        s_on, valid_time=datetime(2025, 1, 1, 0, 0, 30),
        output_dir=tmp_path, grid_id=1)
    step(s_off, cfg)
    step(s_on, cfg)
    one = interval_diagnostics.history_fields(s_on)
    assert float(one["LEVMEAN_WINDOW_S"]) == 10.0
    now = lw.level_wind_np(cp.asnumpy(s_on.u), cp.asnumpy(s_on.v),
                           cp.asnumpy(s_on.w))
    for name, value in zip(VOLUMES, now):
        _assert_kernel_words(cp.asnumpy(one[name]), value, f"1-step {name}")
    for _ in range(2):
        step(s_off, cfg)
        step(s_on, cfg)
    assert float(interval_diagnostics.history_fields(s_on)[
        "LEVMEAN_WINDOW_S"]) == 30.0
    # Inertness, the essential gate: six steps with and without the window.
    for name in ("u", "v", "w", "thp", "php", "mup", "p", "qv", "qc", "qr"):
        np.testing.assert_array_equal(
            cp.asnumpy(getattr(s_on, name)), cp.asnumpy(getattr(s_off, name)),
            err_msg=f"the level_wind_mean window moved model field {name}")
