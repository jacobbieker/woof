"""An idealised JU2003-style urban dispersion case on the anelastic leaf.

IDEALISED.  The Joint Urban 2003 campaign (Oklahoma City, July 2003;
Allwine et al. 2004) released SF6 at street level upwind of and inside the
central business district and sampled it across the downtown.  Its data are
distributed on request and this repository carries no field data, so this
case is NOT checked against JU2003's measurements.  It reproduces the
shape of the experiment only: a block array of downtown towers, a steady
southerly wind, a continuous street-level release upwind, samplers in
cross-wind arcs downwind.

Setup (defaults): 64 x 64 cells at 10 m, 40 levels to 400 m, neutral
(theta0 300 K), a 4 x 4 array of 60 m square blocks on 100 m centres with
heights drawn once from 30-150 m (seed 2003), the wind held at 5 m/s from
the south above 250 m by a uniform body-force drive, Smagorinsky-Lilly
with a constant-Cd ground (0.0013), a seeded 0.5 m/s random start (the
same in both cases), a tracer released at 1 unit/s in one
street-level cell 80 m south of the array, for 100 s after one minute
of spin-up (the plume does not reach the periodic edge).

:func:`run` returns, for the array and for the same case with no
buildings, the tracer's cross-wind centroid and spread and the near-ground
peak concentration in the arcs 100, 200 and 300 m downwind of the source,
the tracer's mass against the released mass, and the walls' worst flux
(exactly 0).  The buildings widen the plume and dilute it (the street
channelling and wake mixing of the JU2003 analyses); the gates ask for that
ordering and for the budgets, not for numbers from the field.
"""
from __future__ import annotations

import numpy as np

H_TOP = 400.0


def config(*, nx=64, ny=64, nz=40, dx=10.0, dt=0.25):
    from woof.core.anelastic.leaf import AnelasticConfig
    return AnelasticConfig(
        nx=nx, ny=ny, dx=dx, dy=dx, z_w=tuple(np.linspace(0.0, H_TOP, nz + 1)), dt=dt,
        theta0=tuple(np.full(nz, 300.0)), drag_coefficient=0.0013, tracers=1,
        tracer_sources=((0, 0, int(0.2 * ny) - 8, nx // 2, 1.0),))


def buildings(cfg, *, seed=2003, blocks=4, size=60.0, pitch=100.0, heights=(30.0, 150.0)):
    """The (nz, ny, nx) solid mask of the block array, centred in x, its
    southern edge 0.2 of the domain north of the south boundary."""
    rng = np.random.default_rng(seed)
    z_w = np.asarray(cfg.z_w)
    zm = 0.5 * (z_w[1:] + z_w[:-1])
    x = (np.arange(cfg.nx) + 0.5) * cfg.dx
    y = (np.arange(cfg.ny) + 0.5) * cfg.dy
    x0 = 0.5 * cfg.nx * cfg.dx - 0.5 * ((blocks - 1) * pitch + size)
    y0 = 0.2 * cfg.ny * cfg.dy
    solid = np.zeros((zm.size, cfg.ny, cfg.nx), bool)
    for bj in range(blocks):
        for bi in range(blocks):
            h = rng.uniform(*heights)
            xs = (x >= x0 + bi * pitch) & (x < x0 + bi * pitch + size)
            ys = (y >= y0 + bj * pitch) & (y < y0 + bj * pitch + size)
            solid[(zm < h)[:, None, None] & ys[None, :, None] & xs[None, None, :]] = True
    return solid


def _drive(leaf, s, target=5.0, above=250.0, tau=60.0):
    """Hold the domain-mean v above ``above`` at ``target`` (southerly)."""
    import cupy as cp
    z_w = np.asarray(leaf.cfg.z_w)
    zm = 0.5 * (z_w[1:] + z_w[:-1])
    upper = cp.asarray(np.flatnonzero(zm > above))
    mean = cp.mean(s.v[upper])
    gain = np.float32(1.0 - np.exp(-leaf.cfg.dt / tau))
    s.v += (np.float32(target) - mean) * gain
    if leaf.solid is not None:
        leaf.projection.mask(s.u, s.v, s.w)


def _one(cfg, solid, *, spinup_s, release_s, seed=7):
    import cupy as cp

    from woof.core.anelastic.leaf import AnelasticLeaf
    import dataclasses
    quiet = dataclasses.replace(cfg, tracer_sources=())
    leaf = AnelasticLeaf.build(quiet, solid=solid)
    s = leaf.zeros()
    s.v[...] = 5.0
    # A seeded 0.5 m/s random start (the same in both cases), so the open
    # case is turbulent too; the first projection removes its divergence.
    rng = np.random.default_rng(seed)
    for name in ("u", "v", "w"):
        field = getattr(s, name)
        field += cp.asarray((0.5 * rng.standard_normal(field.shape)).astype(np.float32))
    s.w[0] = 0.0
    s.w[-1] = 0.0
    if leaf.solid is not None:
        leaf.projection.mask(s.u, s.v, s.w)
    for _ in range(int(round(spinup_s / cfg.dt))):
        leaf.step(s)
        _drive(leaf, s)
    leaf = AnelasticLeaf.build(cfg, solid=solid)
    steps = int(round(release_s / cfg.dt))
    for _ in range(steps):
        leaf.step(s)
        _drive(leaf, s)
    q = s.tracer[0]
    vol = (leaf.rho * leaf.dz)[:, None, None] * cfg.dx * cfg.dy
    src = cfg.tracer_sources[0]
    released = float(src[4]) * float(vol[int(src[1]), 0, 0]) * release_s
    mass = float(cp.sum(q * vol))
    qn = cp.asnumpy(q).astype(np.float64)
    x = (np.arange(cfg.nx) + 0.5) * cfg.dx
    ys = (src[2] + 0.5) * cfg.dy
    arcs = {}
    for d in (100.0, 200.0, 300.0):
        j = int(round((ys + d) / cfg.dy - 0.5)) % cfg.ny
        row = qn[:3, j, :].mean(axis=0)
        total = row.sum()
        c = float((row * x).sum() / total) if total > 0 else float("nan")
        sig = float(np.sqrt((row * (x - c) ** 2).sum() / total)) if total > 0 else float("nan")
        arcs[int(d)] = dict(centroid_m=c - 0.5 * cfg.nx * cfg.dx, spread_m=sig,
                            peak=float(row.max()))
    walls = 0.0
    if leaf.solid is not None:
        m = leaf.projection
        walls = max(float(cp.abs(cp.where(o, 0.0, f)).max())
                    for f, o in ((s.u, m.open_u), (s.v, m.open_v), (s.w, m.open_w)))
        inside = float(cp.abs(cp.where(m.solid, q, 0.0)).max())
    else:
        inside = 0.0
    return dict(arcs=arcs, mass_ratio=mass / released, wall_flux_max=walls,
                tracer_in_buildings=inside,
                nan=not bool(cp.isfinite(s.v).all()))


def run(*, nx=64, ny=64, nz=40, dx=10.0, dt=0.25, spinup_s=60.0, release_s=100.0):
    """The array and the open case; see the module docstring."""
    cfg = config(nx=nx, ny=ny, nz=nz, dx=dx, dt=dt)
    city = _one(cfg, buildings(cfg), spinup_s=spinup_s, release_s=release_s)
    open_ = _one(cfg, None, spinup_s=spinup_s, release_s=release_s)
    return dict(idealised=True, field_data_checked=False, city=city, open=open_)


__all__ = ["buildings", "config", "run"]
