"""WRF's lightning on the WOOF-ArWen route (woof.hex.arwen_lightning) on the card: the module's fold of a driver's
committed state is woof.core.lightning.launch_lightning on the same columns, word for word, and its clock and
accumulation are WRF's."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

NL, N = 30, 96


def _state(cp, seed=7):
    """A driver's committed atmosphere (level-major, one garbage column past the mesh's N), deep convection in a
    third of the cells."""

    rng = np.random.default_rng(seed)
    cells = N + 1
    terrain = rng.uniform(0.0, 400.0, cells).astype(np.float32)
    levels = np.linspace(0.0, 18000.0, NL + 1, dtype=np.float32)
    zgrid = (levels[:, None] + terrain[None, :] * (1.0 - levels[:, None] / 18000.0)).astype(np.float32)
    zmid = 0.5 * (zgrid[1:] + zgrid[:-1])
    theta = (300.0 + 0.004 * zmid).astype(np.float32)
    exner = np.exp(-zmid / 29000.0).astype(np.float32)
    convective = np.arange(cells) % 3 == 0
    core = np.exp(-((zgrid - 6000.0) / 3500.0) ** 2)
    w = np.where(convective[None, :], 25.0 * core, 0.3 * core).astype(np.float32)
    names = ("qv", "qc", "qr", "qi", "qs", "qg")
    scalars = np.zeros((len(names), NL, cells), dtype=np.float32)
    scalars[0] = 0.012 * np.exp(-zmid / 2500.0)
    upper = np.exp(-((zmid - 7000.0) / 2500.0) ** 2) * convective[None, :]
    scalars[1] = 1e-3 * np.exp(-((zmid - 3000.0) / 2000.0) ** 2) * convective[None, :]
    scalars[2] = 2e-3 * np.exp(-((zmid - 2000.0) / 2000.0) ** 2) * convective[None, :]
    scalars[3] = 5e-4 * upper
    scalars[4] = 1e-3 * upper
    scalars[5] = 3e-3 * upper
    refl = np.where(convective[None, :], 50.0 * np.exp(-((zmid - 5000.0) / 5000.0) ** 2), -20.0).astype(np.float32)
    rvord = np.float32(np.float32(461.6) / np.float32(287.0))
    theta_m = theta * (np.float32(1.0) + rvord * scalars[0])
    rho = np.ones((NL, cells), dtype=np.float32)
    host = dict(theta=theta, theta_m=theta_m, exner=exner, w=w, zgrid=zgrid, scalars=scalars, refl=refl,
                names=names)
    atmosphere = SimpleNamespace(
        state=SimpleNamespace(rho=cp.asarray(rho), rho_theta=cp.asarray(theta_m * rho), scalars=cp.asarray(scalars)),
        saved=SimpleNamespace(exner=cp.asarray(exner), vertical_velocity=cp.asarray(w)),
        vertical=SimpleNamespace(zgrid=cp.asarray(zgrid)))
    return SimpleNamespace(atmosphere=atmosphere), host


def _geography():
    lat = np.radians(np.linspace(25.0, 45.0, N + 1))
    lon = np.radians(np.linspace(250.0, 280.0, N + 1))
    return lat, lon, np.full(N + 1, 9.0e6), np.where(np.arange(N + 1) % 2 == 0, 1.0, 2.0).astype(np.float32)


def _reference(cp, host, option, dt, interval, method=0, cellcount=0):
    """launch_lightning on the columns built here the way woof.core.lightning.update_lightning builds WRF's."""

    from woof.core.lightning import launch_lightning

    def extend(value, top=None):
        value = np.asarray(value[:, :N], dtype=np.float32)
        last = value[-1:] if top is None else np.full((1, N), top, dtype=np.float32)
        return cp.asarray(np.ascontiguousarray(np.concatenate((value, last))[:, None, :]))

    rvord = np.float32(np.float32(461.6) / np.float32(287.0))
    theta = host["theta_m"][:, :N] / (np.float32(1.0) + rvord * host["scalars"][0][:, :N])
    zgrid = host["zgrid"][:, :N]
    lat, lon, area, xland = _geography()
    fields = {"t": extend(theta * host["exner"][:, :N]), "theta": extend(theta), "pi": extend(host["exner"]),
              "z": extend(np.float32(0.5) * (zgrid[:-1] + zgrid[1:])), "dz": extend(zgrid[1:] - zgrid[:-1], 0.0),
              "w": cp.asarray(np.ascontiguousarray(host["w"][:, :N])[:, None, :]),
              "ht": cp.asarray(np.ascontiguousarray(zgrid[0][None, :])),
              "land": cp.asarray(xland[None, :N]),
              "lat": cp.asarray(np.degrees(lat[:N]).astype(np.float32)[None, :]),
              "lon": cp.asarray(np.where(np.degrees(lon[:N]) > 180.0, np.degrees(lon[:N]) - 360.0,
                                         np.degrees(lon[:N])).astype(np.float32)[None, :]),
              "top": cp.ones((1, N), dtype=cp.int32),
              "inputnum": cp.zeros((12, 1, N), dtype=cp.float32), "inputden": cp.zeros((12, 1, N), dtype=cp.float32)}
    for index, name in enumerate(host["names"][1:], start=1):
        fields[name] = extend(host["scalars"][index], 0.0)
    fields["refl"] = extend(host["refl"], -35.0) if option in (1, 2) else cp.zeros((NL + 1, 1, N), cp.float32)
    out = {name: cp.zeros((1, N), dtype=cp.float32)
           for name in ("ic_flashrate", "cg_flashrate", "ic_flashcount", "cg_flashcount", "lpi")}
    spacing = 3000.0
    launch_lightning(fields, out, option=option, method=method, cellcount_method=cellcount, dx=spacing, dy=spacing,
                     interval=interval, factor=1.0, num=0.0, den=1.0, adjust=0.0, month=1)
    return {name: cp.asnumpy(value).reshape(-1) for name, value in out.items()}


@pytest.mark.parametrize("option", [1, 2, 3])
def test_fold_is_the_wrf_launcher_on_the_same_columns(option):
    import cupy as cp
    from woof.hex import arwen_lightning as al
    driver, host = _state(cp)
    lat, lon, area, xland = _geography()
    dt = 20.0
    config = al.request_from({"lightning_option": option, "lightning_dt": 60})
    module = al.ArwenLightning(cp, config, n_cells=N, dt=dt, scalar_names=host["names"], xland=xland,
                               lat_cell=lat, lon_cell=lon, area_cell=area[:N])
    refl = cp.asarray(host["refl"])
    due = []
    for step in range(1, 8):
        if module.due(step):
            due.append(step)
        module.update(step, driver, refl=refl)
    # WRF's inclusive window: 60 s ends step 3 ([40, 60]), 120 s ends step 6
    assert due == [1, 3, 6] and module.activations == 3
    once = _reference(cp, host, option, dt, 60.0)
    arrays = module.history_arrays()
    assert set(arrays) == set(config.names)
    for name in config.names:
        assert arrays[name].shape == (N,) and np.isfinite(arrays[name]).all()
        expected = once[name]
        if "count" in name:
            # three activations on the same state: the count is the activation's increment three times, in order
            expected = np.zeros(N, dtype=np.float32)
            for _ in range(3):
                expected = (expected + once[name]).astype(np.float32)
        np.testing.assert_array_equal(arrays[name].view(np.uint32), expected.view(np.uint32), err_msg=name)
    if option in (1, 2):
        assert arrays["ic_flashrate"].max() > 0 and arrays["cg_flashrate"].max() > 0
    else:
        assert arrays["lpi"].max() > 0 and not arrays["ic_flashcount"].any()


def test_pr92_without_reflectivity_is_refused():
    import cupy as cp
    from woof.hex import arwen_lightning as al
    driver, host = _state(cp)
    lat, lon, area, xland = _geography()
    module = al.ArwenLightning(cp, al.request_from({"lightning_option": 1}), n_cells=N, dt=20.0,
                               scalar_names=host["names"], xland=xland, lat_cell=lat, lon_cell=lon,
                               area_cell=area[:N])
    with pytest.raises(ValueError, match="no reflectivity"):
        module.update(1, driver, refl=None)
