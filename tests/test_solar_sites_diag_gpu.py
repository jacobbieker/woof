"""PV power at listed solar sites, device tier: the gather on CuPy (CUDA)
or the MLX facade (Metal) records the host road's words, and the sidecar
the two write is the same.  Tiny domain, synthetic sites.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import solar_sites_diag as sd

from test_solar_sites_diag import _attach, _refresh, _state

pytestmark = pytest.mark.gpu


def _device(host):
    import cupy as cp

    p = host.physics
    physics = SimpleNamespace(
        fields={k: cp.asarray(v) for k, v in p.fields.items()},
        radiation_active=True, swint=None,
        surface_dni=cp.asarray(p.surface_dni),
        surface_dif=cp.asarray(p.surface_dif),
        radiation_coszen=cp.asarray(p.radiation_coszen),
        microphysics=SimpleNamespace(
            snownc=cp.asarray(p.microphysics.snownc)))
    return SimpleNamespace(u=cp.asarray(host.u), ht=cp.asarray(host.ht),
                           physics=physics)


def _upload(host, device):
    import cupy as cp

    for k, v in host.physics.fields.items():
        device.physics.fields[k] = cp.asarray(v)
    device.physics.surface_dni = cp.asarray(host.physics.surface_dni)
    device.physics.surface_dif = cp.asarray(host.physics.surface_dif)
    device.physics.microphysics.snownc = cp.asarray(
        host.physics.microphysics.snownc)


@requires_gpu
@pytest.mark.parametrize("farms", [False, True])
def test_device_gather_and_sidecar_equal_the_host_road(tmp_path, farms):
    netCDF4 = pytest.importorskip("netCDF4")
    host = _state(farms=farms)
    device = _device(host)
    (tmp_path / "h").mkdir()
    (tmp_path / "d").mkdir()
    host_diag = _attach(tmp_path / "h", host)
    dev_diag = _attach(tmp_path / "d", device)
    assert dev_diag.xp is not np
    for step in range(6):
        _refresh(host, 300 + step)
        _upload(host, device)
        host_diag.on_step(host, 12.0)
        dev_diag.on_step(device, 12.0)
    valid = datetime(2023, 6, 21, 18, 1, 12)
    want = host_diag.window_samples(valid)
    got = dev_diag.window_samples(valid)
    assert dev_diag.names == host_diag.names
    for name in host_diag.names:
        assert got["fields"][name].dtype == np.float32
        assert np.array_equal(got["fields"][name].view(np.uint32),
                              want["fields"][name].view(np.uint32)), name
    paths = [d.close_interval(s, valid_time=valid, output_dir=tmp_path / sub,
                              grid_id=2)
             for d, s, sub in ((host_diag, host, "h"), (dev_diag, device, "d"))]
    with netCDF4.Dataset(paths[0]) as a, netCDF4.Dataset(paths[1]) as b:
        assert set(a.variables) == set(b.variables)
        for name in a.variables:
            x, y = a[name][:], b[name][:]
            if x.dtype.kind == "f":
                assert np.array_equal(np.asarray(x), np.asarray(y),
                                      equal_nan=True), name
            else:
                assert np.array_equal(np.asarray(x), np.asarray(y)), name
