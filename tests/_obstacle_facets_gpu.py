"""Child-process bodies of tests/test_obstacle_facets.py (device).

Kept out of the test module so its host tests stay outside ``gpu``
(tests/conftest.py marks a whole module whose helpers import cupy).
"""
import dataclasses
from pathlib import Path

import numpy as np

from woof.config import RunConfig


def _les(**overrides):
    values = dict(nx=20, ny=4, nz=20, dx=2.0, dy=2.0, ztop=40.0, dt=0.1,
                  run_seconds=0.0, km_opt=3, bl_pbl_physics=0,
                  sf_sfclay_physics=0, moist=False, mp_physics=0, isfflx=0,
                  time_step_sound=40, mix_isotropic=1, c_s=0.18)
    values.update(overrides)
    return RunConfig(**values)


_FACETS = dict(obstacle_heat_opt=2, obstacle_wall_temperature=305.0,
               obstacle_roof_temperature=315.0,
               obstacle_indoor_temperature=295.0)


def _slab():
    """Conduction against the analytic slab, and the slab's own budget."""
    from woof.core.obstacle_facets import MATERIALS, slab_probe

    m = MATERIALS["concrete"]
    D, k, C, Q = m.thickness, m.conductivity, m.heat_capacity, 100.0
    alpha = k / C
    # The nodes hold the heat of the trapezoid rule, so each case compares
    # the profile about its trapezoid mean and that mean's warming apart.
    def mean(t):
        w = np.ones(t.shape[-1])
        w[0] = w[-1] = 0.5
        return (t * w).sum(axis=-1) / w.sum()

    def errors(got, want, t):
        shape = np.abs((got - mean(got)) - (want - mean(want))).max()
        warming = abs(mean(got) - (290.0 + Q * t / (C * D)))
        return shape, warming

    # (1) Four layers, constant flux in, insulated inside: long after the
    # transient (exp(-pi^2 alpha t / D^2) < 1e-10) the slab warms at
    # Q / (C D) with the profile (Q D / k)(1/3 - x/D + x^2 / (2 D^2)), a
    # quadratic in x, which the scheme's nodes hold exactly.
    dt, steps = 600.0, 600
    t = dt * steps
    out = slab_probe(nodes=5, steps=steps, dt=dt, t_start=290.0, thickness=D,
                     conductivity=k, heat_capacity=C, q_sw=Q)
    x = np.linspace(0.0, D, 5)
    want = Q * D / k * (1 / 3 - x / D + x * x / (2 * D * D))
    err, warm = errors(out["temperature"][0], want, t)
    assert err < 2e-3 and warm < 2e-3, (out["temperature"][0], err, warm)
    # (2) Forty layers in the transient, against the Fourier series of the
    # same problem.
    dt, steps = 5.0, 4000
    t = dt * steps
    out40 = slab_probe(nodes=41, steps=steps, dt=dt, t_start=290.0,
                       thickness=D, conductivity=k, heat_capacity=C, q_sw=Q)
    x = np.linspace(0.0, D, 41)
    n = np.arange(1, 400)[:, None]
    series = (2 * Q * D / (k * np.pi ** 2) * (np.exp(-(n * np.pi) ** 2 * alpha * t / D ** 2)
              / n ** 2 * np.cos(n * np.pi * x / D))).sum(axis=0)
    want = Q * D / k * (1 / 3 - x / D + x * x / (2 * D * D)) - series
    err40, warm40 = errors(out40["temperature"][0], want, t)
    assert err40 < 2e-2 and warm40 < 2e-3, (err40, warm40)
    # (3) Every term on (indoor exchange, linearised emission, an air-side
    # flux): the slab stores what its two surfaces take, step by step.
    rng = np.random.default_rng(3)
    nf = 64
    budget = slab_probe(
        nodes=5, steps=50, dt=0.5, t_start=rng.uniform(280.0, 320.0, (nf, 5)),
        thickness=D, conductivity=k, heat_capacity=C,
        q_sw=rng.uniform(0.0, 600.0, nf), h_in=7.7, t_in=295.0,
        hflux=rng.uniform(-80.0, 80.0, nf), emissivity=0.9,
        lw_in=rng.uniform(250.0, 420.0, nf), lw_on=True)
    taken = 0.5 * (budget["q_surf"] + budget["q_inside"])
    rel = np.abs(budget["storage"] - taken).max() / np.abs(taken).max()
    assert rel < 1e-4, rel
    print("SLAB", f"{err:.2e}", f"{warm:.2e}", f"{err40:.2e}", f"{warm40:.2e}",
          f"{rel:.2e}")


def _canyon():
    """The heated canyon: the air gains what the facets give up."""
    from woof.verify.cases import obstacle_canyon as oc

    m = oc.run_facets(minutes=1.0, heat="leeward", delta_t=10.0)
    print(m)
    assert not m["nan"]
    # The air's side closes as obstacle_heat_opt = 1's does (the porous
    # faces' advection and the start's adjustment hold the rest); the slabs'
    # own budget closes to rounding.
    assert abs(m["budget_closure"] - 1.0) < 2e-2, m
    assert abs(m["exchange_closure"] - 1.0) < 2e-2, m
    assert abs(m["facet_closure"] - 1.0) < 1e-4, m
    assert 20.0 < m["wall_flux_w_m2"] < 250.0, m
    assert m["skin_drop_k"] > 0.0, m
    print("CANYON", m["budget_closure"], m["facet_closure"],
          m["exchange_closure"], m["wall_flux_w_m2"], m["skin_drop_k"])


def _identity():
    """obstacle_heat_opt = 2 with no buildings steps the words of the run
    with the obstacles off."""
    import cupy as cp

    from woof.core.dycore import run_steps
    from woof.static.buildings import CartesianGrid, aggregate, block_raster
    from woof.verify.cases.obstacle_canyon import build

    off = _les()
    on = dataclasses.replace(off, obstacle_opt=1, obstacle_file="unused.nc",
                             **_FACETS)
    empty = aggregate([block_raster(on.nx, on.ny, on.dx, on.dy, [])],
                      CartesianGrid(on.nx, on.ny, on.dx, on.dy))
    words = []
    for cfg, morph in ((off, None), (on, empty)):
        state = build(cfg, morph)
        state.u += cp.float32(0.3)
        run_steps(state, cfg, n=5)
        words.append({n: cp.asnumpy(getattr(state, n)).view(np.uint32)
                      for n in ("u", "v", "w", "thp", "php", "mup")})
    for name in words[0]:
        assert np.array_equal(words[0][name], words[1][name]), name
    print("IDENTICAL")


def _restart(tmp):
    """A checkpoint of a facet run continues to the words of the unbroken
    run, its records keyed by face gather from a two-rank split to the same
    bytes, and records of other faces refuse."""
    import cupy as cp

    from woof.core import obstacle_facets, obstacles
    from woof.core.dycore import run_steps
    from woof.io import restart
    from woof.static.buildings import (CartesianGrid, aggregate,
                                       block_raster, write_product)
    from woof.verify.cases.obstacle_canyon import build

    tmp = Path(tmp)
    product = tmp / "buildings.nc"
    off = _les()
    cfg = dataclasses.replace(off, obstacle_opt=1, obstacle_file=str(product),
                              **_FACETS)
    write_product(product, aggregate(
        [block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy,
                      [(20.0, 30.0, 0.0, 4.0, 10.0), (6.0, 10.0, 4.0, 8.0, 5.0)])],
        CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy)))

    def fresh():
        state = build(off)
        rng = np.random.default_rng(5)
        for name in ("u", "v", "w"):
            field = getattr(state, name)
            field += cp.asarray(0.5 * rng.standard_normal(field.shape),
                                dtype=cp.float32)
        return state

    def words(state):
        out = {name: cp.asnumpy(getattr(state, name)).view(np.uint32)
               for name in ("u", "v", "w", "thp", "php", "mup", "p")}
        for name, value in state._obstacle_facets.records().items():
            out["facets/" + name] = value.view(np.uint8)
        return out

    whole = fresh()
    obstacles.attach(whole, cfg)
    assert whole._obstacle_facets.count
    run_steps(whole, cfg, n=6)
    path = restart.write_restart(tmp / "facets.npz", whole, cfg)
    records = whole._obstacle_facets.records()
    run_steps(whole, cfg, n=6)
    resumed = fresh()
    restart.restore_restart(path, resumed, cfg)
    run_steps(resumed, cfg, n=6)
    a, b = words(whole), words(resumed)
    for name in a:
        assert np.array_equal(a[name], b[name]), name
    # Rank independence: the records of two column windows (each holding a
    # halo column of the other) gather to the one-rank records' bytes.
    nx, ny = cfg.nx, cfg.ny
    i = (records["key"] // obstacle_facets.SLOTS) % nx
    halves = [i < nx // 2 + 1, i >= nx // 2 - 1]
    parts = [{name: value[m] for name, value in records.items()} for m in halves]
    gathered = obstacle_facets.gather(parts)
    for name in records:
        assert np.array_equal(gathered[name].view(np.uint8),
                              records[name].view(np.uint8)), name
    # Records of other faces refuse by name.
    moved = dict(records, key=records["key"] + obstacle_facets.SLOTS)
    try:
        resumed._obstacle_facets.install(moved)
    except RuntimeError as exc:
        assert "facets" in str(exc), exc
    else:
        raise AssertionError("records of other faces installed")
    print("RESTARTED", int(records["key"].size))
