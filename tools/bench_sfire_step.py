"""Synthetic coupled-SFIRE step benchmark (no site data).

Builds one fire grid on a flat square domain with uniform fuel, a circular
ignition in the middle and a uniform wind, and times the fire driver step
(``FireState.advance``) and, with ``--coupled``, the atmosphere exchange
around it (wind interpolation to the fire mesh and the heat/moisture
tendency) the way :class:`woof.core.sfire_coupler.FireCoupler` calls them.

    python tools/bench_sfire_step.py --nx 138 --sr 5 --steps 200 [--coupled]

Each step runs in its own resident health scope, as in the forecast, so it
ends with the ledger's one status read when a check recorded into it (the
guard band, and with ``--coupled`` the exchange-input check).  Prints a JSON
line: wall ms per step (no other synchronisation until the end of the timed
window), the same with a synchronisation after every step, and
a digest of the final level set, ignition time and heat flux so two builds
can be compared word for word.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np


def build(args):
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.sfire import FireState
    from woof.core.sfire_coupler import fire_options, ignition_lines
    from woof.core.sfire_phys import FuelTable

    n = args.nx
    centre = n * args.dx / 2.0
    cfg = RunConfig(nx=n, ny=n, nz=args.nz, dx=args.dx, dy=args.dx, ztop=4000.0, dt=args.dt,
                    run_seconds=args.dt, ifire=2, sr_x=args.sr, sr_y=args.sr,
                    fire_fuel_read=0, fire_fuel_cat=args.fuel, fire_num_ignitions=1,
                    fire_ignition_start_x1=centre, fire_ignition_end_x1=centre,
                    fire_ignition_start_y1=centre, fire_ignition_end_y1=centre,
                    fire_ignition_radius1=args.radius, fire_ignition_start_time1=0.0,
                    fire_ignition_end_time1=0.0, fire_ignition_ros1=100.0)
    lines, _ = ignition_lines(cfg)
    fine = n * args.sr + 2
    dxf = np.float32(args.dx) / np.float32(args.sr)
    cat = cp.full((fine, fine), np.float32(args.fuel), cp.float32)
    # A gentle synthetic slope so the slope term is exercised.
    y = cp.arange(fine, dtype=cp.float32)[:, None] * dxf
    zsf = cp.ascontiguousarray(cp.broadcast_to(np.float32(0.05) * y, (fine, fine)))
    gx = cp.zeros_like(zsf)
    gy = cp.full_like(zsf, np.float32(0.05))
    grid = FireState.from_static(cat, zsf, gx, gy, dxf, dxf, halo=1, options=fire_options(cfg),
                                 table=FuelTable(), ignitions=lines, time_start=0.0)
    vx = cp.full((fine, fine), np.float32(args.u), cp.float32)
    vy = cp.full((fine, fine), np.float32(args.v), cp.float32)
    atmosphere = None
    if args.coupled:
        nz, m = args.nz, n
        z = cp.asarray(np.cumsum(np.full(nz + 1, 4000.0 / nz, np.float32)) - 4000.0 / nz, cp.float32)
        php = cp.zeros((nz + 1, m, m), cp.float32)
        phb = cp.ascontiguousarray(cp.broadcast_to((z * np.float32(9.81))[:, None, None], (nz + 1, m, m)))
        zw = cp.ascontiguousarray(cp.broadcast_to(z[:, None, None], (nz + 1, m, m)))
        atmosphere = dict(
            u=cp.full((nz, m, m + 1), np.float32(args.u), cp.float32),
            v=cp.full((nz, m + 1, m), np.float32(args.v), cp.float32),
            php=php, phb=phb, znt=cp.full((m, m), np.float32(0.05), cp.float32),
            ht=cp.zeros((m, m), cp.float32), fz0=cp.full((fine, fine), np.float32(0.05), cp.float32),
            z_interface=zw, dz=cp.ascontiguousarray(zw[1:] - zw[:-1]),
            rho=cp.full((nz, m, m), np.float32(1.1), cp.float32),
            mu=cp.full((m, m), np.float32(9.0e4), cp.float32),
            c1h=cp.ones(nz, cp.float32), c2h=cp.zeros(nz, cp.float32))
    return cfg, grid, vx, vy, atmosphere


def step(cfg, grid, vx, vy, atmosphere, args):
    # The forecast runs the fire inside dycore.step's resident health scope.
    from woof.core.health_ledger import resident_step
    with resident_step():
        _step(cfg, grid, vx, vy, atmosphere, args)


def _step(cfg, grid, vx, vy, atmosphere, args):
    from woof.core import sfire_atm, sfire_wind
    if atmosphere is not None:
        a = atmosphere
        wind = sfire_wind.interpolate_native_atm2fire(
            a["u"], a["v"], a["php"], a["phb"], a["znt"], a["ht"], a["fz0"], args.sr, args.sr,
            fine_domain=grid.domain, return_staggered_diagnostics=True,
            fire_wind_height=cfg.fire_wind_height, fire_lsm_zcoupling=cfg.fire_lsm_zcoupling,
            fire_lsm_zcoupling_ref=cfg.fire_lsm_zcoupling_ref)
        vx, vy = wind["uf"], wind["vf"]
    grid.advance(np.float32(args.dt), vx=vx, vy=vy)
    if atmosphere is not None:
        a, g, n = atmosphere, grid.data, args.nx
        sums = [sfire_atm.sum_fire_cells(g[name][grid.interior], args.sr, args.sr)
                for name in ("fgrnhfx", "fgrnqfx")]
        zero = sums[0] * np.float32(0.0)
        sfire_atm.fire_tendency(sums[0], sums[1], zero, zero, terrain=a["ht"],
            z_at_w=a["z_interface"], dz8w=a["dz"], mu=a["mu"], c1h=a["c1h"], c2h=a["c2h"],
            rho=a["rho"], fire_ext_grnd=cfg.fire_ext_grnd, fire_ext_crwn=cfg.fire_ext_crwn,
            crown_height=cfg.fire_crwn_hgt, fire_sfc_flx=cfg.fire_sfc_flx,
            fire_heat_peak=cfg.fire_heat_peak, fire_tg_ub=cfg.fire_tg_ub,
            domain=(1, n - 2, 1, n - 2))


def digest(grid):
    import cupy as cp
    h = hashlib.sha256()
    for name in ("lfn", "tign", "fuel_frac", "fgrnhfx", "fgrnqfx", "ros"):
        h.update(cp.asnumpy(grid.data[name]).tobytes())
    return h.hexdigest()[:16]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nx", type=int, default=138, help="atmospheric cells per side")
    p.add_argument("--nz", type=int, default=60)
    p.add_argument("--dx", type=float, default=100.0)
    p.add_argument("--sr", type=int, default=5)
    p.add_argument("--dt", type=float, default=0.4666667)
    p.add_argument("--fuel", type=int, default=3)
    p.add_argument("--radius", type=float, default=300.0)
    p.add_argument("--u", type=float, default=3.0)
    p.add_argument("--v", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--coupled", action="store_true")
    args = p.parse_args(argv)
    import os
    if os.environ.get("WOOF_BACKEND", "").strip().lower() in ("mlx", "cpu"):
        from woof import backend
        backend.install()  # the facade owns ``import cupy`` (Metal / CPU)
    import cupy as cp
    sync = cp.cuda.get_current_stream().synchronize
    cfg, grid, vx, vy, atmosphere = build(args)
    for _ in range(args.warmup):
        step(cfg, grid, vx, vy, atmosphere, args)
    sync()
    t = time.perf_counter()
    for _ in range(args.steps):
        step(cfg, grid, vx, vy, atmosphere, args)
    sync()
    wall = (time.perf_counter() - t) / args.steps
    t = time.perf_counter()
    for _ in range(args.steps):
        step(cfg, grid, vx, vy, atmosphere, args)
        sync()
    each = (time.perf_counter() - t) / args.steps
    burnt = int((grid.data["lfn"][grid.interior] < 0).sum())
    print(json.dumps(dict(fine=list(grid.shape), steps=args.steps, coupled=args.coupled,
                          ms_per_step=round(wall * 1e3, 3), ms_per_step_synced=round(each * 1e3, 3),
                          burnt_nodes=burnt, digest=digest(grid))))


if __name__ == "__main__":
    main()
