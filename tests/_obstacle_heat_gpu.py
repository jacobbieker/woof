"""Child-process bodies of tests/test_obstacle_heat.py (GPU).

Kept out of the test module so its host tests stay outside ``gpu``
(tests/conftest.py marks a whole module whose helpers import cupy).
"""
import json
from pathlib import Path

import numpy as np

from woof.config import RunConfig

ORACLE = Path(__file__).resolve().parent / "data" / "obstacle_heat_bep_oracle.json"

_HEAT = dict(obstacle_opt=1, obstacle_file="unused.nc", obstacle_heat_opt=1,
             obstacle_wall_temperature=305.0, obstacle_roof_temperature=315.0)


def _les(**overrides):
    values = dict(nx=20, ny=4, nz=20, dx=2.0, dy=2.0, ztop=40.0, dt=0.1,
                  run_seconds=0.0, km_opt=3, bl_pbl_physics=0,
                  sf_sfclay_physics=0, moist=False, mp_physics=0, isfflx=0)
    values.update(overrides)
    return RunConfig(**values)


def _oracle():
    """Child-process body: the device flux laws against the Fortran words."""
    from woof.core.obstacles import heat_flux_probe

    doc = json.loads(ORACLE.read_text())
    inputs = {name: np.asarray(words, np.uint32).view(np.float32)
              for name, words in doc["inputs"].items()}
    got = heat_flux_probe(np.asarray(doc["kind"], np.int32), inputs["dz"],
                          inputs["z0"], inputs["ua"], inputs["va"],
                          inputs["pt"], inputs["ps"], inputs["da"],
                          inputs["dt"])
    want = np.asarray(doc["expected"], np.uint32)
    differ = np.flatnonzero(got.view(np.uint32) != want)
    assert differ.size == 0, (differ[:10], got[differ[:10]],
                              want[differ[:10]].view(np.float32))
    kind = np.asarray(doc["kind"])
    flux = want.view(np.float32)
    # The sweep reaches both McAdams branches, the cap and both stabilities.
    speed = np.hypot(inputs["ua"], inputs["va"])
    wall = kind == 0
    assert (speed[wall] < 4.88).any() and (speed[wall] >= 4.88).any()
    roof = kind == 1
    warm = inputs["ps"] > inputs["pt"]
    assert (flux[roof & warm] < 0).all() and (flux[roof & ~warm & (
        inputs["ps"] < inputs["pt"])] > 0).all()
    print("ORACLE", int(kind.size))


def _blocks():
    # A canyon building spanning y plus a short block: x and y facades,
    # roofs at two heights.
    return [(20.0, 30.0, 0.0, 4.0, 10.0), (6.0, 10.0, 4.0, 8.0, 5.0)]


def _state(cfg, blocks):
    from woof.static.buildings import CartesianGrid, aggregate, block_raster
    from woof.verify.cases.obstacle_canyon import build

    morph = aggregate([block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy, blocks)],
                      CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))
    return build(cfg, morph)


def _reference():
    """Child-process body: one heat launch against a float64 host reference
    with map factors (msft = 1.2), and the per-cell energy budget."""
    import cupy as cp

    from woof.core import constants as c
    from woof.core import obstacles
    from woof.core.dycore import update_diagnostics

    cfg = _les(**_HEAT, time_step_sound=40)
    state = _state(cfg, _blocks())
    ny, nx, nz = cfg.ny, cfg.nx, cfg.nz
    ones = np.ones((ny, nx))
    state.set_map_coriolis(msft=1.2 * ones, msfu=np.ones((ny, nx + 1)),
                           msfv=np.ones((ny + 1, nx)), f=0 * ones,
                           e=0 * ones)
    rng = np.random.default_rng(5)
    for name, spread in (("u", 8.0), ("v", 8.0)):
        field = getattr(state, name)
        field[...] = cp.asarray(rng.uniform(-spread, spread, field.shape),
                                dtype=cp.float32)
    state.thp[...] = cp.asarray(rng.uniform(-3.0, 3.0, state.thp.shape),
                                dtype=cp.float32)
    update_diagnostics(state, cfg.hypsometric_opt)
    cells = state._obstacle_heat
    assert cells is not None and cells.count > 0
    cells.flux_out = cp.zeros((cells.count, 5), cp.float32)
    state.rth_t[...] = 0
    obstacles.apply_heat(state, cfg)
    sf = cp.asnumpy(cells.flux_out).astype(np.float64)
    rth = cp.asnumpy(state.rth_t).astype(np.float64)
    flat = cells.cell.astype(np.int64)
    dz = cells.dz.astype(np.float64)
    k = flat // (ny * nx)
    dnw = np.abs(cp.asnumpy(state.dnw).astype(np.float64))[k]
    msft = 1.2
    surface = (sf[:, 0:2].sum(axis=1) * dz * cfg.dy
               + sf[:, 2:4].sum(axis=1) * dz * cfg.dx
               + sf[:, 4] * cfg.dx * cfg.dy)
    expect = -c.G / (c.CP * dnw * msft) * surface / (cfg.dx * cfg.dy)
    np.testing.assert_allclose(rth.ravel()[flat], expect, rtol=1e-5,
                               atol=1e-7 * np.abs(expect).max())
    others = np.ones(rth.size, bool)
    others[flat] = False
    assert not rth.ravel()[others].any()
    # The heat the surfaces give up (theta units, W) is the heat the cell's
    # dry mass m = mu |dnw| A_h / g gains: cp m dtheta/dt, with
    # dtheta/dt = rth_t msft / mu.
    air = c.CP * dnw * cfg.dx * cfg.dy * rth.ravel()[flat] * msft / c.G
    np.testing.assert_allclose(air, -surface, rtol=2e-5,
                               atol=1e-6 * np.abs(surface).max())
    assert abs(air.sum() + surface.sum()) <= 1e-5 * np.abs(surface).sum()
    # Each flux from a float64 host transcription of the BEP laws.
    theta = cp.asnumpy(state.prognostic_theta()).astype(np.float64).ravel()[flat]
    p = cp.asnumpy(state.p).astype(np.float64).ravel()[flat]
    rho = 1.0 / cp.asnumpy(state.alt).astype(np.float64).ravel()[flat]
    exner = (p / c.P0) ** c.RCP
    j = (flat // nx) % ny
    i = flat % nx
    u = cp.asnumpy(state.u).astype(np.float64)
    v = cp.asnumpy(state.v).astype(np.float64)
    ua = 0.5 * (u[k, j, i] + u[k, j, i + 1])
    va = 0.5 * (v[k, j, i] + v[k, j + 1, i])
    speed = np.hypot(ua, va)
    hc = np.where(speed < 4.88, 5.678 * (1.09 + 0.23 * speed / 0.3048),
                  5.678 * 0.53 * (speed / 0.3048) ** 0.78)
    hc = np.minimum(hc, rho * 1004.0 / cfg.dt)
    ts = cells.ts.astype(np.float64)
    for f in range(4):
        on = ts[:, f] > 0
        want = hc[on] * (theta[on] - ts[on, f] / exner[on])
        np.testing.assert_allclose(sf[on, f], want, rtol=2e-4, atol=1e-3)
    on = ts[:, 4] > 0
    zz = dz[on] / 2
    utot = np.maximum(speed[on], 0.01)
    ptg = ts[on, 4] / exner[on]
    pt = theta[on]
    ric = 2 * 9.81 * zz * (pt - ptg) / ((pt + ptg) * utot ** 2)
    aa = 0.4 / np.log(zz / cfg.obstacle_wall_z0)
    cc = 9.4 * 7.4 * aa * aa * np.sqrt(zz / cfg.obstacle_wall_z0)
    fh = np.where(ric > 0, 1 / (1 + 4.7 * ric) ** 2,
                  1 - 9.4 * ric / (1 + cc * 5.3 / 7.4 * np.sqrt(np.abs(ric))))
    want = aa * aa * utot * (pt - ptg) * fh / 0.74 * rho[on] * 1004.0
    np.testing.assert_allclose(sf[on, 4], want, rtol=2e-4, atol=1e-3)
    # Plausible magnitudes: hc of 6-60 W m-2 K-1, as BEP's facades.
    assert 6.0 < hc.min() and hc.max() < 60.0
    print("MATCHED", cells.count, float(np.abs(surface).sum()))


def _run(route, steps=12):
    """Child-process body: one canyon-like LES stepped under ``route``."""
    import cupy as cp

    from woof.core.dycore import run_steps

    heat = route in ("zeroed", "heat-empty")
    obstacles_on = route != "off"
    cfg = _les(obstacle_opt=int(obstacles_on),
               obstacle_file="unused.nc" if obstacles_on else "",
               time_step_sound=40, mix_isotropic=1, c_s=0.18,
               **(dict(obstacle_heat_opt=1, obstacle_wall_temperature=305.0,
                       obstacle_roof_temperature=315.0) if heat else {}))
    blocks = [] if route == "heat-empty" else _blocks()
    if route == "off":
        from woof.verify.cases.obstacle_canyon import build
        state = build(cfg)
    else:
        state = _state(cfg, blocks)
    if route == "heat-empty":
        assert state._obstacles is None and state._obstacle_heat is None
    if route == "obstacles":
        assert state._obstacle_heat is None
    if route == "zeroed":
        cells = state._obstacle_heat
        assert cells is not None and cells.count > 0
        cells.ts[...] = 0
        cells.upload()
    rng = np.random.default_rng(3)
    for name in ("u", "v", "w"):
        field = getattr(state, name)
        field += cp.asarray(0.5 * rng.standard_normal(field.shape),
                            dtype=cp.float32)
    run_steps(state, cfg, n=steps)
    return {name: cp.asnumpy(getattr(state, name)).view(np.uint32)
            for name in ("u", "v", "w", "thp", "php", "mup", "p")}


def _identity():
    for base, other in (("obstacles", "zeroed"), ("off", "heat-empty")):
        want = _run(base)
        got = _run(other)
        for name in want:
            assert np.array_equal(want[name], got[name]), (base, other, name)
        assert np.all(np.isfinite(want["u"].view(np.float32)))
    print("IDENTICAL")


def _heated_steps():
    """Child-process body: heat on, a few steps, finite and warming."""
    import cupy as cp

    from woof.core.dycore import run_steps

    cfg = _les(**_HEAT, time_step_sound=40,
               mix_isotropic=1, c_s=0.18)
    state = _state(cfg, _blocks())
    theta0 = float(cp.asnumpy(state.thp).astype(np.float64).sum())
    run_steps(state, cfg, n=12)
    thp = cp.asnumpy(state.thp).astype(np.float64)
    assert np.isfinite(thp).all()
    assert thp.sum() > theta0
    print("HEATED", thp.sum() - theta0)
